"""Smoke checks of the OpenSees pieces the joint model needs. Run: .tools/opensees-env/Scripts/python.exe prototypes/opensees/smoke.py"""
import math

import openseespy.opensees as ops

E, NU, FY = 210000.0, 0.3, 235.0
K, G = E / (3 * (1 - 2 * NU)), E / (2 * (1 + NU))


def weld_spring(direction):
    """One weld station: zero-length section with one J2 fiber on (normal, shear, shear); returns the stress reached
    at a relative displacement of 0.2 mm. Material strain = displacement, so moduli are divided by the throat."""
    a, length, fy = 3.0, 10.0, 360.0
    area = a * length
    ops.wipe()
    ops.model("basic", "-ndm", 3, "-ndf", 6)
    ops.node(1, 0, 0, 0)
    ops.node(2, 0, 0, 0)
    ops.fix(1, 1, 1, 1, 1, 1, 1)
    ops.fix(2, *[0 if i == direction else 1 for i in range(6)])
    ops.nDMaterial("J2BeamFiber", 1, E / a, NU, fy, 10.0 / a, 0.0)
    ops.section("NDFiber", 1)
    ops.fiber(0.0, 0.0, area, 1)
    ops.element("zeroLengthSection", 1, 1, 2, 1, "-orient", 1, 0, 0, 0, 1, 0)
    ops.timeSeries("Linear", 1)
    ops.pattern("Plain", 1, 1)
    ops.load(2, *[1.0 if i == direction else 0.0 for i in range(6)])
    ops.constraints("Transformation"); ops.numberer("RCM"); ops.system("UmfPack")
    ops.test("NormUnbalance", 1e-8, 30); ops.algorithm("Newton")
    ops.integrator("DisplacementControl", 2, direction + 1, 0.0005)
    ops.analysis("Static")
    for _ in range(400):
        if ops.analyze(1) != 0:
            return None
    return ops.getTime() / area


def strip_moment(integration):
    """Strip 200 x 40 x 20 bent about its width by end moments; returns the largest M / Mp."""
    L, b, t, n = 200.0, 40.0, 20.0, 10
    ops.wipe()
    ops.model("basic", "-ndm", 3, "-ndf", 6)
    for i in range(n + 1):
        ops.node(2 * i + 1, L * i / n, 0, 0)
        ops.node(2 * i + 2, L * i / n, b, 0)
    ops.nDMaterial("J2Plasticity", 1, K, G, FY, FY, 0.0, 0.0)
    ops.section("PlateFiber", 1, 1, t, *([integration] if integration else []))
    for i in range(n):
        ops.element("ShellMITC4", i + 1, 2 * i + 1, 2 * i + 3, 2 * i + 4, 2 * i + 2, 1)
    ops.fix(1, 1, 1, 1, 1, 1, 1)
    ops.fix(2, 1, 0, 1, 1, 1, 1)
    ops.timeSeries("Linear", 1)
    ops.pattern("Plain", 1, 1)
    ops.load(2 * n + 1, 0, 0, 0, 0, -0.5, 0)
    ops.load(2 * n + 2, 0, 0, 0, 0, -0.5, 0)
    ops.constraints("Transformation"); ops.numberer("RCM"); ops.system("UmfPack")
    ops.test("NormUnbalance", 1e-6, 50); ops.algorithm("Newton")
    ops.integrator("DisplacementControl", 2 * n + 1, 5, -0.002)
    ops.analysis("Static")
    peak = 0.0
    for _ in range(150):
        if ops.analyze(1) != 0:
            break
        peak = max(peak, ops.getTime())
    return peak / (FY * b * t ** 2 / 4)


if __name__ == "__main__":
    print("weld station, stress at 0.2 mm by direction (expect 360.7, 208.1, 208.1):",
          [None if v is None else round(v, 1) for v in (weld_spring(0), weld_spring(1), weld_spring(2))])
    print("strip, M / Mp with 5 Lobatto points (expect 0.913):", round(strip_moment(None), 4))

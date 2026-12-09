"""J2 plasticity with linear isotropic hardening for stress states whose elastic and yield matrices share one
diagonal basis ("modes").

Shell layer point, plane stress (sigma_zz = 0): modes m = T sigma with T orthonormal,
  m1 = (s11 + s22)/sqrt2, m2 = (s22 - s11)/sqrt2, m3 = s12;  c = (E/(1-nu), E/(1+nu), G),  p = (1/3, 1, 2).
Weld throat section: modes (sigma_perp, tau_perp, tau_par), c = (E, G, G), p = (2/3, 2, 2).
In both, 1/2 m^T diag(p) m = sigma_eq^2 / 3, sigma_eq being von Mises (shell) or sqrt(s_perp^2 + 3 tau^2) (weld).

Return mapping and consistent tangent: the plane-stress closest-point projection of Simo and Taylor (1986),
"A return mapping algorithm for plane stress elastoplasticity", IJNME 22, and Simo & Hughes, Computational
Inelasticity (1998), section 3.4. Because C and P are diagonal in the mode basis, Xi = (C^-1 + dgamma P)^-1 is
diagonal and the scalar consistency equation is solved by Newton for every point at once.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SQ2 = np.sqrt(0.5)
T_PLANE = np.array([[SQ2, SQ2, 0.0], [-SQ2, SQ2, 0.0], [0.0, 0.0, 1.0]])  # Voigt (e11, e22, g12) -> modes


@dataclass(frozen=True)
class ModalLaw:
    c: np.ndarray  # elastic stiffness per mode
    p: np.ndarray  # yield-matrix eigenvalue per mode
    fy: float
    h: float  # slope of yield stress against equivalent plastic strain

    @staticmethod
    def plane(E, nu, fy, h):
        G = E / (2 * (1 + nu))
        return ModalLaw(np.array([E / (1 - nu), E / (1 + nu), G]), np.array([1 / 3, 1.0, 2.0]), fy, h)

    @staticmethod
    def weld(E, nu, fy, h):
        G = E / (2 * (1 + nu))
        return ModalLaw(np.array([E, G, G]), np.array([2 / 3, 2.0, 2.0]), fy, h)


def return_map(law: ModalLaw, eps: np.ndarray, ep_n: np.ndarray, a_n: np.ndarray):
    """eps, ep_n: (..., m) total and committed plastic modal strains; a_n (...): committed equivalent plastic strain.

    Returns stress (..., m), tangent (..., m, m), new plastic strain (..., m), new equivalent plastic strain (...).
    """
    c, p, fy, h = law.c, law.p, law.fy, law.h
    s_tr = c * (eps - ep_n)
    q_tr = (p * s_tr ** 2).sum(-1)
    sy_n = fy + h * a_n
    f_tr = 0.5 * q_tr - sy_n ** 2 / 3
    plastic = f_tr > 1e-10 * fy ** 2
    sig = s_tr.copy()
    tan = np.broadcast_to(np.diag(c), eps.shape + (eps.shape[-1],)).copy()
    ep = ep_n.copy()
    a = a_n.copy()
    if not plastic.any():
        return sig, tan, ep, a
    st, an = s_tr[plastic], a_n[plastic]
    # Newton on F = sqrt(q/2) - sy/sqrt(3) (nearly linear-fractional in dgamma, unlike q/2 - sy^2/3)
    dg = np.zeros(len(st))
    r3 = np.sqrt(3.0)
    for _ in range(100):
        den = 1 + dg[:, None] * c * p
        s = st / den
        q = (p * s ** 2).sum(-1)
        r = np.sqrt(0.5 * q)
        g = np.sqrt(2 * q / 3)
        sy = fy + h * (an + dg * g)
        F = r - sy / r3
        if np.all(np.abs(F) <= 1e-11 * fy):
            break
        dq = (-2 * p ** 2 * c * s ** 2 / den).sum(-1)
        dF = dq / (4 * r) - h / r3 * (g + dg * dq / (3 * g))
        dg = np.maximum(dg - F / dF, 0.5 * dg)
    else:
        raise RuntimeError("пластический возврат не сошёлся")
    den = 1 + dg[:, None] * c * p
    s = st / den
    q = (p * s ** 2).sum(-1)
    g = np.sqrt(2 * q / 3)
    sy = fy + h * (an + dg * g)
    xi = c / den
    n = p * s
    N = xi * n
    beta = (4 / 9) * sy ** 2 * h / (1 - (2 / 3) * h * dg)
    tang = np.zeros((len(s), len(c), len(c)))
    tang[:, np.arange(len(c)), np.arange(len(c))] = xi
    tang -= N[:, :, None] * N[:, None, :] / ((n * N).sum(-1) + beta)[:, None, None]
    sig[plastic] = s
    tan[plastic] = tang
    ep[plastic] = ep_n[plastic] + dg[:, None] * p * s
    a[plastic] = an + dg * g
    return sig, tan, ep, a

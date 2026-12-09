"""Pixel measurements on the 300 combo_NNN.png graphs of the IDEA end-plate study.

Reads the PNGs straight from the study zip (nothing is extracted) and writes JSON with, per combination:
  front view: bolt gauge w and plate width b_p (mm), plate top/bottom (mm from cc);
  left plot:  the blue (reduced, F_tr,Rd) and grey (unreduced, F_r) hand-calc bar ends per row (kN),
              the orange IDEA diamond centre per row (kN), and whether each reading is unobstructed.
Scales: the front view is calibrated on the bolt centres against the row heights from the xlsx;
the left plot on its gridlines. The gridline step (50/100/200 kN) is not readable without OCR, so it
is chosen as the one whose bar moment sum(blue*h) is closest to the published "Resistance CM".

Usage: python -I tools/end_plate_png.py <End_plates_verification_S355.zip> <out.json>
Needs numpy and Pillow (Pillow ships with matplotlib in .venv).
"""
import io
import json
import sys
import zipfile

import numpy as np
from PIL import Image

sys.path.insert(0, __file__.rsplit('\\', 1)[0].rsplit('/', 1)[0])
import end_plate_cm as cm  # noqa: E402

PLATE_FILL = np.array([249, 225, 170])
BLUE = np.array([61, 124, 181])
GREY = np.array([207, 207, 207])
ORANGE = np.array([230, 126, 34])
DIAMOND_HALF_PX = 16
RED = np.array([214, 39, 40])
PX_PER_MM = 1.4  # front view and left plot height scale, checked per image below


def components(mask):
    lab = np.zeros(mask.shape, int)
    out = []
    for y0, x0 in zip(*np.nonzero(mask)):
        if lab[y0, x0]:
            continue
        lab[y0, x0] = len(out) + 1
        stack, pts = [(y0, x0)], []
        while stack:
            y, x = stack.pop()
            pts.append((y, x))
            for yy, xx in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                if 0 <= yy < mask.shape[0] and 0 <= xx < mask.shape[1] and mask[yy, xx] and not lab[yy, xx]:
                    lab[yy, xx] = len(out) + 1
                    stack.append((yy, xx))
        out.append(np.array(pts))
    return out


def front_view(a, h):
    """Bolt gauge, plate width and plate top/bottom from the FRONT panel."""
    x0, y0 = 1650, 230
    r = a[y0:1450, x0:2700]
    fill = np.abs(r - PLATE_FILL).sum(2) <= 6
    cx = np.nonzero(fill.sum(0) > 0.3 * fill.sum(0).max())[0]
    cy = np.nonzero(fill.sum(1) > 0.3 * fill.sum(1).max())[0]
    px0, px1, py0, py1 = cx[0], cx[-1], cy[0], cy[-1]
    sub = r[py0:py1 + 1, px0:px1 + 1]
    bolts = []  # bolt markers are white circles (one piece, or four quadrants split by the cross)
    for c in components(sub.min(2) >= 250):
        hh, ww = np.ptp(c[:, 0]) + 1, np.ptp(c[:, 1]) + 1
        if 10 <= len(c) <= 1200 and abs(hh - ww) <= 3 and hh <= 45:
            y, x = c[:, 0].mean(), c[:, 1].mean()
            for b in bolts:
                if abs(b[0] - y) < 30 and abs(b[1] - x) < 30:
                    b[2].append(c)
                    break
            else:
                bolts.append([y, x, [c]])
    cen = []
    for _, _, cs in bolts:
        if len(cs) in (1, 4):
            p = np.vstack(cs)
            cen.append(((p[:, 0].min() + p[:, 0].max()) / 2, (p[:, 1].min() + p[:, 1].max()) / 2))
    ys = sorted({q[0] for q in cen})
    xs = sorted({q[1] for q in cen})
    if len(cen) != 10 or len(ys) != 5 or len(xs) != 2:
        raise ValueError('bolt markers not found: %d' % len(cen))
    k, b0 = np.polyfit(h, ys, 1)
    s = -k
    border = 4 / PX_PER_MM  # plate outline (~2 px each side) is not part of the fill mask
    return dict(px_per_mm=s, row_fit_resid_mm=float(np.max(np.abs(np.polyval([k, b0], h) - ys)) / s),
                w=(xs[1] - xs[0]) / s, b_p=(px1 - px0 + 1) / s + border,
                plate_top=(b0 + 0.5) / s + border / 2, plate_bottom=(b0 - (py1 - py0) - 0.5) / s - border / 2)


def run_end(colmask, x0, gap):
    last, x = None, x0
    while x < len(colmask):
        if colmask[x]:
            last = x
        elif (last is None and x - x0 > gap) or (last is not None and x - last > gap):
            break
        x += 1
    return last


def left_plot(a, h):
    """Bar ends and diamond centres in pixels plus the x calibration (px per gridline step)."""
    ycc = int(np.argmax((np.abs(a[:, 200:1400] - RED).sum(2) <= 20).sum(1)))
    body = a[300:ycc - 20, 150:1450]
    cols = np.nonzero(((np.abs(body - 236) <= 2).all(2)).sum(0) > 0.3 * (ycc - 320))[0] + 150
    grid = []
    for x in cols:
        if grid and x - grid[-1][-1] <= 2:
            grid[-1].append(x)
        else:
            grid.append([x])
    g = np.array([np.mean(c) for c in grid])
    px_step, x0 = np.polyfit(np.arange(1, len(g) + 1), g, 1)
    rows = []
    for hr in h:
        y = int(round(ycc - PX_PER_MM * hr))
        band = a[y - 3:y + 4, :1450]
        isb = (np.abs(band - BLUE).sum(2) <= 12).sum(0) >= 4
        isg = (np.abs(band - GREY).sum(2) <= 6).sum(0) >= 4
        row = {}
        for key, m, gap in (('blue', isb, 70), ('grey', isb | isg, 40)):
            x = run_end(m, int(x0) + 2, gap)
            row[key] = None if x is None else x + 1.5
            row[key + '_clean'] = x is not None and bool((band[:, x + 3:x + 7].min(2) >= 228).all())
        dband = a[y - 16:y + 17, :1450]
        org = np.abs(dband - ORANGE).sum(2) <= 30
        xs = np.nonzero(org.any(0))[0]
        row['diamond'] = None
        if len(xs):  # leftmost orange blob in this row band
            split = np.nonzero(np.diff(xs) > 5)[0]
            blob = xs[:split[0] + 1] if len(split) else xs
            # A diamond near 0 kN is clipped at the y axis: its visible centre would read high.
            # Full diamonds are 32 px wide; near 0 kN the y axis clips the left half, so take the right tip.
            row['diamond'] = float(blob.max() - DIAMOND_HALF_PX)
        rows.append(row)
    return dict(ycc=ycc, x0=float(x0), px_step=float(px_step), n_grid=len(g), rows=rows)


def main(zip_path, out_path):
    z = zipfile.ZipFile(zip_path)
    cases = cm.read_cases(zip_path)
    out = {}
    for c in cases:
        name = 'End_plates_verification_S355/combo_%03d.png' % c['combo']
        a = np.asarray(Image.open(io.BytesIO(z.read(name))).convert('RGB')).astype(int)
        h = cm.row_heights(c)
        fv = front_view(a, h)
        lp = left_plot(a, h)
        best = None
        for step in (50.0, 100.0, 200.0):
            kn = lambda px: None if px is None else (px - lp['x0']) / lp['px_step'] * step
            blue = [kn(r['blue']) or 0.0 for r in lp['rows']]
            err = sum(f * hh for f, hh in zip(blue, h)) / 1e3 / c['M_cm'] - 1
            if best is None or abs(err) < abs(best[1]):
                best = (step, err)
        step = best[0]
        kn = lambda px: None if px is None else round((px - lp['x0']) / lp['px_step'] * step, 1)
        rows = []
        for r in lp['rows']:
            blue, grey = kn(r['blue']), kn(r['grey'])
            rows.append(dict(blue=blue, blue_clean=r['blue_clean'] and blue is not None,
                             grey=max(grey or 0.0, blue or 0.0), grey_clean=r['grey_clean'],
                             idea=kn(r['diamond'])))
        out[c['combo']] = dict(
            source='combo_%03d.png' % c['combo'],
            w=round(fv['w'], 1), b_p=round(fv['b_p'], 1),
            plate_top=round(fv['plate_top'], 1), plate_bottom=round(fv['plate_bottom'], 1),
            front_px_per_mm=round(fv['px_per_mm'], 4), front_row_fit_resid_mm=round(fv['row_fit_resid_mm'], 3),
            grid_step_kN=step, bar_moment_vs_M_cm=round(best[1], 4), rows=rows)
        print(c['combo'], end=' ', flush=True)
    json.dump(out, open(out_path, 'w'), indent=1)
    print('\nwritten', out_path)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])

"""Component-method (CM) reconstruction of the IDEA StatiCa end-plate study (300 cases).

Follows the structure of `Validation calculation.docx` in the study zip (EN 1993-1-8:2005 equivalent
T-stub per bolt row, end plate and column side, triangular limit of 6.2.7.2(9), moment about the
mid-thickness of the bottom beam flange) with the deviations that the 300 published results require.
Every choice is documented in references/end-plates.md, section "Реконструкция ручного расчёта".

Inputs: the xlsx inside the study zip (published) and references/data/end_plates_png.json
(bolt gauge w and plate width b_p measured on the published PNGs by tools/end_plate_png.py).

Usage:
  python -I tools/end_plate_cm.py <End_plates_verification_S355.zip>            # errors vs published CM
  python -I tools/end_plate_cm.py <zip> --fit                                    # discrete fit report
  python -I tools/end_plate_cm.py <zip> --json references/data/end_plates_cases.json
"""
import io
import itertools
import json
import math
import os
import sys
import zipfile
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
PNG_JSON = os.path.join(HERE, '..', 'references', 'data', 'end_plates_png.json')
XLSX = 'End_plates_verification_S355.xlsx'
COLS = ['t', 'd', 'outer', 'top_edge', 'inner', 'p', 'p5', 'mode3_row_cm', 'cbfem_mode',
        'M_cm', 'M_cbfem', 'bolts_ut', 'welds_ut', 'plates_ut', 'cm_cbfem']

# Published on every combo_NNN.png.
BEAM_H, BEAM_TW, BEAM_TF = 600.0, 12.0, 19.0
FY = 355.0               # S355, t <= 40 (EN 1993-1-1 Table 3.1)
GM0, GM2 = 1.0, 1.25
AS = {16: 157.0, 20: 245.0, 24: 353.0, 27: 459.0}   # tensile stress area, EN ISO 898-1
FUB = {'8.8': 800.0, '10.9': 1000.0}
SQ2 = math.sqrt(2.0)

# Best discrete fit (see --fit). Column side: equivalent T-stub (m, t_f) with n = min(e, 1.25 m).
BEST = dict(a_f=14.0, a_w=8.0, grade='8.8', trigger=1.9, ex='top_edge', alpha='zoetemeijer',
            col=(18.24, 19.23))


def read_cases(zip_path):
    x = zipfile.ZipFile(io.BytesIO(zipfile.ZipFile(zip_path).read(XLSX)))
    ns = {'m': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
    rows = ET.fromstring(x.read('xl/worksheets/sheet1.xml')).find('m:sheetData', ns).findall('m:row', ns)
    cases = []
    for i, r in enumerate(rows[1:], start=1):
        c = dict(zip(COLS, (float(v.find('m:v', ns).text) for v in r.findall('m:c', ns))))
        c['combo'] = i
        for k in ('d', 'mode3_row_cm', 'cbfem_mode'):
            c[k] = int(c[k])
        cases.append(c)
    return cases


def attach_png(cases, path=PNG_JSON):
    png = json.load(open(path))
    for c in cases:
        g = png[str(c['combo'])]
        c['w'], c['b_p'] = g['w'], g['b_p']
        c['png'] = g
    return cases


def row_heights(c):
    """Lever arms of rows 1..5 from the centre of compression (mid bottom flange), mm.
    Exact for all 300 PNGs (bolt centres fit with zero residual, tools/end_plate_png.py)."""
    top = BEAM_H - BEAM_TF / 2
    h2 = top - c['inner']
    return [top + c['outer'], h2, h2 - c['p'], h2 - c['p'] - c['p5'], h2 - 2 * c['p'] - c['p5']]


def tstub(m, n, leff1, leff2, t, ft2):
    """EN 1993-1-8 Table 6.2, no backing plates. Returns (F [N], mode)."""
    f = (leff1 * t * t * FY / GM0 / m,                                # 4 Mpl,1 / m
         (0.5 * leff2 * t * t * FY / GM0 + n * ft2) / (m + n),        # (2 Mpl,2 + n 2Ft) / (m + n)
         ft2)
    k = min(range(3), key=f.__getitem__)
    return f[k], k + 1


def alpha_zoetemeijer(l1, l2):
    """EN 1993-1-8 Fig. 6.11 through the closed form commonly attributed to Zoetemeijer:
    l1_lim = 1.25/(a - 2.75), l2_lim = a l1_lim / 2,
    l1 = l1_lim + (1 - l1_lim - 0.185 l1_lim^1.785) (1 - l2/l2_lim)^(0.185 a^1.785) for l2 < l2_lim."""
    def l1_curve(a):
        l1l = 1.25 / (a - 2.75)
        l2l = a * l1l / 2
        if l2 >= l2l:
            return l1l
        return l1l + (1 - l1l - 0.185 * l1l ** 1.785) * (1 - l2 / l2l) ** (0.185 * a ** 1.785)
    lo, hi = 4.45, 8.0
    if l1 >= l1_curve(lo):
        return lo
    if l1 <= l1_curve(hi):
        return hi
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if l1 >= l1_curve(mid) else (mid, hi)
    return (lo + hi) / 2


def row_next_to_flange(m1, m2, e, t, ft2, alpha):
    """EN Table 6.6 'first row below tension flange': leff,cp = 2 pi m, leff,nc = alpha m, m = m1.
    alpha='none' gives alpha m1 = 4 m1 + 1.25 e, the docx 'no alpha' length (the l2 -> large limit)."""
    a = 2.75 + 1.25 * (m1 + e) / m1 if alpha == 'none' else alpha_zoetemeijer(m1 / (m1 + e), m2 / (m1 + e))
    nc = a * m1
    return tstub(m1, min(1.25 * m1, e), min(2 * math.pi * m1, nc), nc, t, ft2)


def row_web(m, e, t, ft2):
    """Docx 'rows next to the web': leff,cp = 2 pi m, leff,nc = 4m + 1.25e."""
    nc = 4 * m + 1.25 * e
    return tstub(m, min(1.25 * m, e), min(2 * math.pi * m, nc), nc, t, ft2)


def cm(c, prm=BEST):
    t, w, bp = c['t'], c['w'], c['b_p']
    e = (bp - w) / 2
    ft = 0.9 * FUB[prm['grade']] * AS[c['d']] / GM2
    ft2 = 2 * ft
    h = row_heights(c)
    af, aw = prm['a_f'], prm['a_w']
    m1 = (w - BEAM_TW) / 2 - 0.8 * SQ2 * aw
    # Row 1, extended part (docx lengths; n uses the side edge e, not e_x: see end-plates.md).
    mx = c['outer'] - 0.8 * SQ2 * af
    ex = c['top_edge'] if prm['ex'] == 'top_edge' else prm['ex']
    cp = min(2 * math.pi * mx, math.pi * mx + w, math.pi * mx + 2 * ex)
    nc = min(4 * mx + 1.25 * ex, ex + 2 * mx + 0.625 * ex, 0.5 * bp, 0.5 * w + 2 * mx + 0.625 * ex)
    plate = [tstub(mx, min(1.25 * mx, e), min(cp, nc), nc, t, ft2)]
    plate.append(row_next_to_flange(m1, c['inner'] - BEAM_TF - 0.8 * SQ2 * af, e, t, ft2, prm['alpha']))
    plate += [row_web(m1, e, t, ft2)] * 2
    plate.append(row_next_to_flange(m1, h[4] - BEAM_TF / 2 - 0.8 * SQ2 * af, e, t, ft2, prm['alpha']))
    col = None
    if prm['col']:
        mc, tc = prm['col']
        lc = 4 * mc + 1.25 * e
        col = tstub(mc, min(1.25 * mc, e), min(2 * math.pi * mc, lc), lc, tc, ft2)[0]
    raw = [min(p[0], col) if col else p[0] for p in plate]
    gov = ['column' if col and col < p[0] else 'plate mode %d' % p[1] for p in plate]
    red, piv = [], None
    for i, f in enumerate(raw):
        if piv is not None:
            f = min(f, raw[piv] * h[i] / h[piv])
        elif f >= prm['trigger'] * ft - 1e-6:
            piv = i
        red.append(f)
    M = sum(f * hh for f, hh in zip(red, h) if hh > 0) / 1e6
    return dict(h=h, e=e, ft=ft / 1e3, raw=[f / 1e3 for f in raw], red=[f / 1e3 for f in red], gov=gov,
                pivot_row=0 if piv is None else piv + 1, M=M)


def errors(cases, prm):
    e = [cm(c, prm)['M'] / c['M_cm'] - 1 for c in cases]
    return max(map(abs, e)), sum(map(abs, e)) / len(e)


def bar_residuals(cases, prm):
    """Per row: model unreduced row force minus the unobstructed grey/blue bar reading (kN)."""
    out = {i: [] for i in range(5)}
    for c in cases:
        r = cm(c, prm)
        for i, b in enumerate(c['png']['rows']):
            v = b['grey'] if b['grey_clean'] else (b['blue'] if b['blue_clean'] and b['grey'] <= b['blue'] + 0.5 else None)
            if v is not None:
                out[i].append(r['raw'][i] - v)
    return out


def fit(cases):
    grid = dict(a_f=[10.0, 12.0, 13.0, 14.0, 15.0, 16.0], a_w=[6.0, 7.0, 8.0, 9.0, 10.0], grade=['8.8', '10.9'],
                trigger=[1.9, 2.0], ex=['top_edge', 60.0], alpha=['zoetemeijer', 'none'],
                col=[None, (18.24, 19.23)])
    res = []
    for vals in itertools.product(*grid.values()):
        prm = dict(zip(grid, vals))
        mx, mean = errors(cases, prm)
        res.append((mean, mx, prm))
    res.sort(key=lambda r: r[0])
    best = res[0][2]
    print('best: mean |err| %.2f %%, max %.2f %%  %s' % (100 * res[0][0], 100 * res[0][1], best))
    for key, opts in grid.items():
        for o in opts:
            prm = dict(best, **{key: o})
            mx, mean = errors(cases, prm)
            print('  %-8s = %-14s mean %.2f %%  max %.2f %%' % (key, o, 100 * mean, 100 * mx))
    br = bar_residuals(cases, best)
    for i in range(5):
        v = br[i]
        print('  row %d vs PNG bars: n=%d, |d|<1 kN: %d, max |d| %.1f kN' % (
            i + 1, len(v), sum(abs(x) < 1 for x in v), max(map(abs, v))))


def main(argv):
    cases = attach_png(read_cases(argv[1]))
    if '--fit' in argv:
        fit(cases)
        return
    res = [cm(c) for c in cases]
    err = [r['M'] / c['M_cm'] - 1 for r, c in zip(res, cases)]
    print('cases: %d, parameters: %s' % (len(cases), BEST))
    print('max |CM error| = %.2f %%, mean |CM error| = %.2f %%' % (
        100 * max(map(abs, err)), 100 * sum(map(abs, err)) / len(err)))
    miss = [c['combo'] for r, c in zip(res, cases) if r['pivot_row'] != c['mode3_row_cm']]
    print('pivot row differs from xlsx "First mode-3 row CM": %d %s' % (len(miss), miss))
    within = sum(abs(e) < 0.02 for e in err)
    print('within 2 %%: %d of %d' % (within, len(err)))
    assert within >= 299 and sum(map(abs, err)) / len(err) < 0.003, 'regression against the recorded fit'
    worst = sorted(zip(err, cases, res), key=lambda x: -abs(x[0]))[:8]
    for e, c, r in worst:
        print('  combo %3d  err %+.2f %%  M %.1f vs %.0f  rows %s' % (
            c['combo'], 100 * e, r['M'], c['M_cm'], [round(f) for f in r['red']]))
    if '--json' in argv:
        write_json(cases, res, argv[argv.index('--json') + 1])


def write_json(cases, res, path):
    out = []
    for c, r in zip(cases, res):
        g = c['png']
        out.append(dict(
            combo=c['combo'], source='combo_%03d.png' % c['combo'],
            xlsx={k: c[k] for k in COLS},
            png_measured=dict(w=g['w'], b_p=g['b_p'], plate_top=g['plate_top'], plate_bottom=g['plate_bottom'],
                              h_p=round(g['plate_top'] - g['plate_bottom'], 1), grid_step_kN=g['grid_step_kN'],
                              rows=g['rows']),
            derived=dict(row_heights=r['h'], e=r['e'], Ft_Rd=round(r['ft'], 2)),
            recomputed=dict(raw=[round(f, 1) for f in r['raw']], reduced=[round(f, 1) for f in r['red']],
                            governing=r['gov'], pivot_row=r['pivot_row'], M_cm=round(r['M'], 2),
                            err_vs_published=round(r['M'] / c['M_cm'] - 1, 4))))
    meta = dict(
        note='Combination number = xlsx row number = combo_NNN.png. Units: mm, kN, kNm.',
        provenance=dict(
            xlsx='published: End_plates_verification_S355.xlsx in the zip from '
                 'https://www.ideastatica.com/support-center/verification-examples/bolted-end-plate-connections-verification-ec '
                 '(M_cm, M_cbfem are moments in kNm although the header says kN)',
            png_measured='measured by pixels on the published PNGs (tools/end_plate_png.py): w, b_p, plate edges exact '
                         'to the 1.4 px/mm drawing scale; bar readings about +-0.5 kN when *_clean is true, otherwise '
                         'the bar end is hidden by a marker and the value is a lower or upper bound only; '
                         '"idea" is the orange diamond centre, about +-1 kN',
            derived='computed exactly from xlsx + png_measured (row rule in end-plates.md)',
            recomputed='tools/end_plate_cm.py with the fitted parameters below'),
        parameters=BEST, cases=out)
    json.dump(meta, open(path, 'w'), indent=1)
    print('written', path)


if __name__ == '__main__':
    main(sys.argv)

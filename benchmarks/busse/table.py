"""Markdown tables of the Busse et al. (1994) runs in results/busse1994 (benchmarks/busse/run_busse.sh).

The last DeepEarth column is the Richardson extrapolation of the two finest
meshes, v_h + (v_h - v_2h') / (r^2 - 1) with r the ratio of their cell sizes
(second order, as observed: the Nu error falls by 5.2x from 8 to 16 cells and
by 2.3x from 16 to 24)."""
import glob
import json
import os
import sys

here = os.path.dirname(os.path.abspath(__file__))
d = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith('--') else os.path.join(here, '..', '..', 'results', 'busse1994')
runs = {}
for f in glob.glob(os.path.join(d, 'busse_*_diagnostics.json')):
    g = json.load(open(f))['diagnostics']
    case = os.path.basename(f).split('_')[1]
    runs.setdefault(case, []).append(g)
for case in (sorted(runs) if '--latex' not in sys.argv else []):
    rs = sorted(runs[case], key=lambda g: g['unknowns_stokes'])
    keys = list(rs[0]['reference'])
    rich = len(rs) >= 2
    if rich:
        r2 = (rs[-1]['cells'][2] / rs[-2]['cells'][2]) ** 2
    print(f'\nCase {case}\n')
    print('| | ' + ' | '.join(' x '.join(map(str, g['cells'])) for g in rs)
          + (' | extrapolated |' if rich else ' |') + ' Busse et al. (1994) |')
    print('|---' * (len(rs) + 2 + rich) + '|')
    pad = ' | |' if rich else ' |'
    print('| Stokes unknowns | ' + ' | '.join(f"{g['unknowns_stokes']:,}" for g in rs) + pad + ' |')
    print('| Picard iterations | ' + ' | '.join(str(g['picard_iterations']) for g in rs) + pad + ' |')
    print('| wall time (s, 1 core) | ' + ' | '.join(f"{g['wall_time_s']:.0f}" for g in rs) + pad + ' |')
    for k in keys:
        ref = rs[0]['reference'][k]
        cells = []
        for g in rs:
            r = g['reference'][k]
            inside = abs(r['value'] - r['published']) <= r['uncertainty']
            cells.append(f"{r['value']:.5g} ({100 * r['relative_difference']:.2f} %){' *' if inside else ''}")
        if rich:
            vh, v2 = rs[-1]['reference'][k]['value'], rs[-2]['reference'][k]['value']
            ex = vh + (vh - v2) / (r2 - 1)
            inside = abs(ex - ref['published']) <= ref['uncertainty']
            cells.append(f"{ex:.6g} ({100 * abs(ex - ref['published']) / abs(ref['published']):.2f} %)"
                         f"{' *' if inside else ''}")
        print(f'| {k} | ' + ' | '.join(cells) + f" | {ref['published']:g} ± {ref['uncertainty']:g} |")


def latex(runs):
    """LaTeX rows for the paper: relative difference (%) of each diagnostic per resolution and extrapolated."""
    lines = []
    for case in sorted(runs):
        rs = sorted(runs[case], key=lambda g: g['unknowns_stokes'])
        r2 = (rs[-1]['cells'][2] / rs[-2]['cells'][2]) ** 2
        for k in rs[0]['reference']:
            ref = rs[0]['reference'][k]
            vals = [g['reference'][k]['value'] for g in rs]
            ex = vals[-1] + (vals[-1] - vals[-2]) / (r2 - 1)
            diffs = [100 * abs(v - ref['published']) / abs(ref['published']) for v in vals + [ex]]
            name = k.replace('Vrms', r'$V_{\mathrm{rms}}$').replace('(0,0,0.5)', '$(0,0,\\frac12)$') \
                .replace('(0,b,0.5)', '$(0,b,\\frac12)$').replace('(a,b,0.5)', '$(a,b,\\frac12)$')
            lines.append(f"{case} & {name} & {ref['published']:g} & " + ' & '.join(f'{d:.2f}' for d in diffs) + r' \\')
        lines.append(r'\midrule')
    return '\n'.join(lines[:-1])


if '--latex' in sys.argv:
    print(latex(runs))

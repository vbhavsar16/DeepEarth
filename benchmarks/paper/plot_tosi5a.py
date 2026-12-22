"""Tosi et al. (2015) case 5a: DeepEarth time series over the last cycles
against the range of the ten published codes (one journal column, 89 mm).

usage: python plot_tosi5a.py results/tosi2015/case5a_p2p1_n32_timeseries.csv out.(pdf|png)

Each panel shows one diagnostic over the four cycles used for the period and
extremes; the grey bands are the spread of the published minima and maxima
(Tosi et al. 2015, Table 2, stored in deepearth.benchmarks.tosi2015)."""
import csv
import sys

import numpy as np

import figstyle as fs
from figstyle import plt
from deepearth.benchmarks.tosi2015 import PUBLISHED, periodic_summary

BAND = '#c9c9c9'
PANELS = [('Nu', 'Nu_top', 'Nusselt number\n(top)', [2, 4, 6, 8]),
          ('Vrms', 'Vrms', 'RMS velocity\n$V_\\mathrm{rms}$', [50, 75, 100]),
          ('Tmean', 'Tmean', 'Mean\ntemperature', [0.65, 0.66, 0.67]),
          ('Phi_over_Ra', 'Phi', 'Dissipation\n$\\Phi$/Ra', [0, 5, 10])]


def load(path):
    rows = list(csv.DictReader(open(path)))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def make_figure(path):
    d = load(path)
    s = periodic_summary(d['time'], d, cycles=4)
    w = (d['time'] >= s['from_time']) & (d['time'] <= s['to_time'])
    t = d['time'][w]
    fs.apply()
    fig, axes = plt.subplots(len(PANELS), 1, figsize=(89 * fs.MM, 122 * fs.MM), sharex=True)
    fig.subplots_adjust(left=0.19, right=0.965, top=0.92, bottom=0.08, hspace=0.36)
    for ax, letter, (col, pub, label, ticks) in zip(axes, 'abcd', PANELS):
        for ext in ('min', 'max'):
            a = PUBLISHED['5a'][f'{pub}_{ext}']
            # the thin edge keeps bands narrower than a pixel visible
            ax.axhspan(min(a), max(a), fc=BAND, ec=BAND, lw=0.5, zorder=0, label='Range of ten published codes')
        ax.plot(t, d[col][w], color=fs.BLUE, lw=1.2, label='DeepEarth')
        ax.set_ylabel(label, linespacing=1.3)
        ax.margins(x=0, y=0.12)
        ax.set_yticks(ticks)
        fs.panel(ax, letter, None, dx=-38)
        ax.grid(False)
    axes[-1].set_xlabel('Time (dimensionless)')
    fig.align_ylabels(axes)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend([h[2], h[0]], [lab[2], lab[0]], loc='upper center', ncol=2, bbox_to_anchor=(0.56, 1.0))
    return fig


if __name__ == '__main__':
    fs.save(make_figure(sys.argv[1]), sys.argv[2:])

"""Tosi et al. (2015) case 5a: DeepEarth time series over the last cycles
against the range of the ten published codes (one journal column, 89 mm).

usage: python plot_tosi5a.py results/tosi2015/case5a_p2p1_n32_timeseries.csv out.(pdf|png)

Each panel shows one diagnostic over the four cycles used for the period and
extremes; the grey bands are the spread of the published minima and maxima
(Tosi et al. 2015, Table 2, stored in deepearth.benchmarks.tosi2015)."""
import csv, sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from deepearth.benchmarks.tosi2015 import PUBLISHED, periodic_summary

DEEPEARTH, BAND, INK2 = '#257de0', '#d9d9d9', '#5c5c5c'
PANELS = [('Nu', 'Nu_top', 'Nusselt number\n(top)'), ('Vrms', 'Vrms', '$V_\\mathrm{rms}$'),
          ('Tmean', 'Tmean', 'mean\ntemperature'), ('Phi_over_Ra', 'Phi', 'dissipation\n$\\Phi$/Ra')]


def load(path):
    rows = list(csv.DictReader(open(path)))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def make_figure(path, style=True):
    d = load(path)
    s = periodic_summary(d['time'], d, cycles=4)
    w = (d['time'] >= s['from_time']) & (d['time'] <= s['to_time'])
    t = d['time'][w]
    if style:
        plt.rcParams.update({'font.size': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
                             'axes.spines.top': False, 'axes.spines.right': False,
                             'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.dpi': 400, 'savefig.bbox': 'tight'})
    fig, axes = plt.subplots(len(PANELS), 1, figsize=(3.5, 4.2), sharex=True)
    for ax, (col, pub, label) in zip(axes, PANELS):
        for ext in ('min', 'max'):
            a = PUBLISHED['5a'][f'{pub}_{ext}']
            ax.axhspan(min(a), max(a), color=BAND, lw=0, zorder=0)
        ax.plot(t, d[col][w], color=DEEPEARTH, lw=1.0)
        ax.set_ylabel(label)
        ax.margins(x=0, y=0.08)
    axes[-1].set_xlabel('time')
    fig.align_ylabels(axes)
    return fig


if __name__ == '__main__':
    fig = make_figure(sys.argv[1])
    for out in sys.argv[2:]:
        fig.savefig(out)

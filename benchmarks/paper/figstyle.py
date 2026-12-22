"""Shared look of the paper's figures: one typeface, one size ladder, one palette.

Full-width figures are drawn at 183 mm (journal double column) and single-column
ones at 89 mm.  Text is 7-7.5 pt with 9 pt bold panel letters, so it stays above
6 pt when a 183 mm figure is set in a 160 mm text block.  Fonts are embedded as
TrueType (type 42), as journals ask."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, NullLocator

MM = 1 / 25.4
INK, INK2, GRID, AXIS = '#191919', '#5c5c5c', '#ececec', '#8a8a8a'
# DeepEarth is always blue; other codes and variants keep their colour in every figure
BLUE, NAVY, SKY = '#257de0', '#0e3d7e', '#7db4f0'
ORANGE, GREEN, PURPLE = '#e8641f', '#00a383', '#8a5cc7'
BASE, SMALL, LETTER = 7.5, 7, 9
IDEAL = dict(color=AXIS, lw=0.8, ls=(0, (1.5, 1.5)), zorder=1)


def apply():
    sans = ['Arial', 'Helvetica', 'Liberation Sans', 'DejaVu Sans']
    have = {f.name for f in matplotlib.font_manager.fontManager.ttflist}
    face = next((f for f in sans if f in have), 'DejaVu Sans')
    plt.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': sans,
        'mathtext.fontset': 'custom', 'mathtext.rm': face, 'mathtext.it': f'{face}:italic',
        'mathtext.bf': f'{face}:bold', 'mathtext.cal': face,
        'font.size': BASE, 'axes.labelsize': BASE, 'axes.titlesize': BASE,
        'xtick.labelsize': SMALL, 'ytick.labelsize': SMALL, 'legend.fontsize': SMALL,
        'legend.frameon': False, 'legend.handlelength': 2.4,
        'axes.linewidth': 0.6, 'axes.edgecolor': AXIS, 'axes.labelcolor': INK, 'text.color': INK,
        'xtick.color': AXIS, 'ytick.color': AXIS, 'xtick.labelcolor': INK, 'ytick.labelcolor': INK,
        'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
        'lines.solid_capstyle': 'round', 'savefig.bbox': 'standard'})


def panel(ax, letter, title, dx=-26):
    """Bold letter outside the top-left corner, bold title above the axes, light grid."""
    ax.set_title(title, loc='left', fontsize=BASE, fontweight='bold', pad=5)
    ax.annotate(letter, xy=(0, 1), xycoords='axes fraction', xytext=(dx, 4), textcoords='offset points',
                fontsize=LETTER, fontweight='bold', va='bottom', ha='left')
    ax.grid(True, which='major', color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)


def line(ax, x, y, color, marker, label, ls='-', filled=True, **kw):
    ax.plot(x, y, color=color, ls=ls, lw=1.3, marker=marker, ms=4.2, mew=0.7,
            mfc=color if filled else 'white', mec='white' if filled else color, label=label, **kw)


def plain_ticks(axis, ticks, suffix=''):
    """Fixed ticks written as plain numbers on a log axis, no minor ticks."""
    axis.set_major_locator(FixedLocator(ticks))
    axis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}{suffix}'))
    axis.set_minor_locator(NullLocator())
    axis.set_minor_formatter(NullFormatter())


def save(fig, outs):
    for o in outs:
        fig.savefig(o, dpi=450 if str(o).endswith('.png') else None)
        print('wrote', o)

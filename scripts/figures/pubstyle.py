"""House style after figures4papers (scientific-figure-making skill: api.md, design-theory.md, common-patterns.md).
Figures are drawn on a canvas twice the printed width with the compact-plot settings of the skill (font 16, axes
line width 2) and scaled to the column in LaTeX, so text prints at about 8 pt. Sans-serif fonts, top/right spines off,
frameless legends, no grid, semantic palette, dedicated legend panels, tight_layout and PDF + 300 dpi PNG export."""
from dataclasses import dataclass
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

PALETTE = {
    'blue_main': '#0F4D92', 'blue_secondary': '#3775BA',
    'green_1': '#DDF3DE', 'green_2': '#AADCA9', 'green_3': '#8BCF8B',
    'red_1': '#F6CFCB', 'red_2': '#E9A6A1', 'red_strong': '#B64342',
    'neutral': '#CFCECE', 'highlight': '#FFD700', 'teal': '#42949E', 'violet': '#9A4D8E',
    'grey_mid': '#767676', 'grey_dark': '#4D4D4D', 'grey_black': '#272727',
}
SCALE = 2.0   # design canvas / printed width

@dataclass(frozen=True)
class FigureStyle:
    font_size: int = 16
    axes_linewidth: float = 2.0
    use_tex: bool = False
    font_family: tuple = ('Arial', 'Helvetica', 'Liberation Sans', 'DejaVu Sans', 'sans-serif')

def apply_publication_style(style=None):
    s = style or FigureStyle()
    plt.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': list(s.font_family), 'font.size': s.font_size,
        'axes.labelsize': s.font_size, 'axes.titlesize': s.font_size, 'xtick.labelsize': s.font_size - 1,
        'ytick.labelsize': s.font_size - 1, 'legend.fontsize': s.font_size - 2,
        'axes.linewidth': s.axes_linewidth, 'axes.spines.right': False, 'axes.spines.top': False,
        'xtick.major.width': s.axes_linewidth, 'ytick.major.width': s.axes_linewidth,
        'xtick.major.size': 6, 'ytick.major.size': 6, 'lines.linewidth': 2.5, 'lines.markersize': 8,
        'legend.frameon': False, 'axes.grid': False, 'text.usetex': s.use_tex, 'mathtext.fontset': 'dejavusans',
        'svg.fonttype': 'none', 'pdf.fonttype': 42, 'savefig.facecolor': 'white'})

def legend_panel(ax, handles, labels, ncol, **kw):
    """Dedicated legend panel (common-patterns.md): an axis that only holds the legend."""
    ax.set_axis_off()
    return ax.legend(handles, labels, loc='center', ncol=ncol, frameon=False, **kw)

def finalize_figure(fig, out_path, formats=('pdf', 'png'), dpi=300, pad=1.0):
    fig.tight_layout(pad=pad)
    p = Path(out_path); p.parent.mkdir(parents=True, exist_ok=True); saved = []
    for f in formats:
        q = p.with_suffix('.' + f); fig.savefig(q, dpi=dpi); saved.append(q)
    plt.close(fig)
    return saved

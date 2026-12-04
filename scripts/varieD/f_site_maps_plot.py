"""Figure 6 (paper, Section 6), step 2: Lanaken and Herk-de-Stad side by side from the f_sitemap_*.npz files
(inferred drivable area, ring, crosswalk centres). Same 90 m x 80 m window and scale in both panels; no trajectories.
Style: figures4papers house style (scripts/figures/pubstyle.py); writes <out>.pdf and a 300 dpi <out>.png.
Usage: f_site_maps_plot.py <dir with npz> <out pdf>"""
import sys, os
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'figures'))
from pubstyle import PALETTE as P, SCALE, apply_publication_style
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
src, outpdf = sys.argv[1], sys.argv[2]
apply_publication_style()
def load(tag): z = np.load(os.path.join(src, f'f_sitemap_{tag}.npz')); return {k: z[k] for k in z.files}
panels = [('(a) Lanaken ($R$ = 12.5 m)', [load('lanaken_dm'), load('lanaken_nm')]), ('(b) Herk-de-Stad ($R$ = 10.7 m)', [load('herk')])]
HW, HH = 45, 40
cmap = ListedColormap(['white', P['neutral']])
fig, axs = plt.subplots(1, 2, figsize=(4.3 * SCALE, 2.15 * SCALE))
for ax, (title, zs) in zip(axs, panels):
    base = zs[0]; c = base['centre']; x0, y0 = base['origin']; r = float(base['res']); drv = base['drv'].astype(bool)
    W, H = drv.shape
    ax.imshow(drv.T.astype(int), origin='lower', cmap=cmap, vmin=0, vmax=1, extent=[x0 - c[0], x0 - c[0] + W * r, y0 - c[1], y0 - c[1] + H * r], interpolation='nearest')
    R = float(base['R'])
    ax.add_patch(plt.Circle((0, 0), R, fill=False, color=P['blue_main'], lw=2.2))
    ax.add_patch(plt.Circle((0, 0), R + 20, fill=False, color=P['blue_secondary'], lw=1.8, ls='--'))
    pts = np.vstack([z['crosswalks'] for z in zs]) - c
    for p in pts:
        ax.add_patch(plt.Circle(p, 7, fill=False, color=P['red_strong'], lw=1.6, ls=':'))
        ax.plot(*p, 'o', ms=7, color=P['red_strong'])
    ax.plot(0, 0, '+', color=P['blue_main'], ms=10, mew=2)
    ax.plot([HW - 25, HW - 5], [-HH + 5, -HH + 5], color=P['grey_black'], lw=3); ax.text(HW - 15, -HH + 7, '20 m', ha='center', fontsize=15)
    ax.set_xlim(-HW, HW); ax.set_ylim(-HH, HH); ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_visible(False)   # map panel: no axes, title kept inside the layout
    ax.set_title(title, loc='left')
# equal-aspect map panels: fixed margins instead of tight_layout so the panel titles are not cut
fig.subplots_adjust(left=0.005, right=0.995, bottom=0.005, top=0.9, wspace=0.03)
for ext in ('pdf', 'png'): fig.savefig(os.path.splitext(outpdf)[0] + '.' + ext, dpi=300)
print('crosswalks per panel', [len(np.vstack([z['crosswalks'] for z in zs])) for _, zs in panels])

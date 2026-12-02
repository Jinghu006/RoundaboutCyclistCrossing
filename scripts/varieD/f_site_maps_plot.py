"""Figure 4 (paper, Section 6), step 2: Lanaken and Herk-de-Stad side by side from the f_sitemap_*.npz files
(inferred drivable area, ring, crosswalk centres). Same 90 m x 80 m window and scale in both panels; no trajectories.
Usage: f_site_maps_plot.py <dir with npz> <out pdf>"""
import sys, os
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
src, outpdf = sys.argv[1], sys.argv[2]
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'], 'font.size': 8, 'pdf.fonttype': 42})
def load(tag): z = np.load(os.path.join(src, f'f_sitemap_{tag}.npz')); return {k: z[k] for k in z.files}
panels = [('(a) Lanaken ($R$ = 12.5 m)', [load('lanaken_dm'), load('lanaken_nm')]), ('(b) Herk-de-Stad ($R$ = 10.7 m)', [load('herk')])]
HW, HH = 45, 40
fig, axs = plt.subplots(1, 2, figsize=(6.0, 2.75))
for ax, (title, zs) in zip(axs, panels):
    base = zs[0]; c = base['centre']; x0, y0 = base['origin']; r = float(base['res']); drv = base['drv'].astype(bool)
    W, H = drv.shape
    ax.imshow(np.where(drv.T, 0.72, 1.0), origin='lower', cmap='gray', vmin=0, vmax=1, extent=[x0 - c[0], x0 - c[0] + W * r, y0 - c[1], y0 - c[1] + H * r], interpolation='nearest')
    R = float(base['R'])
    ax.add_patch(plt.Circle((0, 0), R, fill=False, color='#1f5fa8', lw=1.0))
    ax.add_patch(plt.Circle((0, 0), R + 20, fill=False, color='#1f5fa8', lw=0.7, ls='--'))
    pts = np.vstack([z['crosswalks'] for z in zs]) - c
    for p in pts:
        ax.add_patch(plt.Circle(p, 7, fill=False, color='#c0392b', lw=0.7, ls=':'))
        ax.plot(*p, 'o', ms=3.5, color='#c0392b')
    ax.plot(0, 0, '+', color='#1f5fa8', ms=5)
    ax.plot([HW - 25, HW - 5], [-HH + 5, -HH + 5], color='k', lw=1.5); ax.text(HW - 15, -HH + 6.5, '20 m', ha='center', fontsize=8)
    ax.set_xlim(-HW, HW); ax.set_ylim(-HH, HH); ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(title, fontsize=9)
    for s in ax.spines.values(): s.set_linewidth(0.5)
fig.tight_layout()
fig.savefig(outpdf, bbox_inches='tight')
print('crosswalks per panel', [len(np.vstack([z['crosswalks'] for z in zs])) for _, zs in panels])

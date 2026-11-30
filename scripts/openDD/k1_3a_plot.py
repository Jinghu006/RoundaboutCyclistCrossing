"""Plot crossing centres and approach events (CROSS green, NO_CROSS magenta) for one roundabout."""
import json, sys, os, glob
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__))
from k1_1_geometry import world_file, to_px
root, outdir, rdb = sys.argv[1:4]
ev = np.load(os.path.join(outdir, f'k1_3a_events_{rdb}.npy'), allow_pickle=True)
S = json.load(open(os.path.join(outdir, 'k1_3a_events_summary_rdball.json')))[rdb]
imgd = os.path.join(root, rdb, f'geo-referenced_images_{rdb}')
wf = glob.glob(os.path.join(imgd, '*.pgw')) + glob.glob(os.path.join(imgd, '*.tfw')); M, o = world_file(wf[0])
fig, ax = plt.subplots(figsize=(11, 11)); ax.imshow(plt.imread(os.path.join(imgd, f'{rdb}.png')), alpha=0.8)
for e in ev[:400]:
    p = to_px(np.c_[e['x'], e['y']], M, o)
    ax.plot(p[:, 0], p[:, 1], color='lime' if e['cross'] else 'magenta', lw=0.7, alpha=0.6)
    ax.plot(p[-1, 0], p[-1, 1], '.', color='lime' if e['cross'] else 'magenta', ms=3)
for k, c in S['centres'].items():
    p = to_px(np.array([c]), M, o)[0]; ax.plot(*p, 'y*', ms=18); ax.text(p[0]+8, p[1], f'X{k} r={S["centre_info"][k]["r"]:.0f}', color='yellow', fontsize=12)
ax.set_title(f'{rdb}: approach events (first 400) CROSS green / NO_CROSS magenta; end points dotted'); ax.axis('off')
fig.savefig(os.path.join(outdir, f'k1_3a_events_{rdb}.png'), dpi=75, bbox_inches='tight')

"""Overlay all bicycle tracks per roundabout, coloured by K1-2 class (RING red, PARTIAL orange, OUTSIDE blue)."""
import sqlite3, json, sys, os, glob, csv
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__))
from k1_1_geometry import world_file, to_px
root, outdir, rdb = sys.argv[1], sys.argv[2], sys.argv[3]
cls = {(r['table'], int(r['objid'])): r['cls'] for r in csv.DictReader(open(os.path.join(outdir, 'k1_2_cyclists_rdball.csv'))) if r['rdb'] == rdb}
rdir = os.path.join(root, rdb); imgd = os.path.join(rdir, f'geo-referenced_images_{rdb}')
wf = glob.glob(os.path.join(imgd, '*.pgw')) + glob.glob(os.path.join(imgd, '*.tfw')); M, o = world_file(wf[0])
img = plt.imread(os.path.join(imgd, f'{rdb}.png'))
fig, ax = plt.subplots(figsize=(11, 11)); ax.imshow(img, alpha=0.8)
db = sqlite3.connect(f'file:{rdir}/trajectories_{rdb}_v3.sqlite?mode=ro', uri=True)
col = {'RING': 'red', 'PARTIAL': 'orange', 'OUTSIDE': 'deepskyblue'}
for t in [r[0] for r in db.execute("select name from sqlite_master where type='table'")]:
    a = np.array(db.execute(f"select OBJID,UTM_X,UTM_Y from '{t}' where CLASS='Bicycle' order by OBJID,TIMESTAMP").fetchall(), float)
    if not len(a): continue
    for oid in np.unique(a[:, 0]):
        c = cls.get((t, int(oid)), 'OUTSIDE'); p = to_px(a[a[:, 0] == oid, 1:3], M, o)
        ax.plot(p[:, 0], p[:, 1], color=col[c], lw=0.6 if c == 'OUTSIDE' else 1.8, alpha=0.5 if c == 'OUTSIDE' else 1)
ax.set_title(f'{rdb}: bicycle tracks  RING red / PARTIAL orange / OUTSIDE blue'); ax.axis('off')
fig.savefig(os.path.join(outdir, f'k1_2_tracks_{rdb}.png'), dpi=75, bbox_inches='tight')

"""K1-2b: for OUTSIDE bicycle tracks, count arm-crossing events = contiguous runs of points
inside the COMPLETE drivable area (outside the ring band) lasting >= 0.5 s.
Assign each event to the nearest arm (by angle of entry lanes). Quantifies the data available
for the alternative conflict type (vehicle entering/exiting vs cyclist on a crossing)."""
import sqlite3, json, sys, os, glob
import numpy as np
from shapely import wkt, contains_xy
from shapely.ops import unary_union
root, outdir = sys.argv[1], sys.argv[2]
G = json.load(open(os.path.join(outdir, 'k1_1_geometry.json')))
import csv
cls = {(r['rdb'], r['table'], int(r['objid'])): r['cls'] for r in csv.DictReader(open(os.path.join(outdir, 'k1_2_cyclists_rdball.csv')))}
res = {}
for rdir in sorted(glob.glob(os.path.join(root, 'rdb*'))):
    rdb = os.path.basename(rdir); g = G[rdb]; ctr = np.array(g['center']); R = g['ring_radius_median']
    arm_ang = np.radians(sorted(g['entries'].values()))
    m = sqlite3.connect(f'file:{rdir}/map_{rdb}/map_{rdb}.sqlite?mode=ro', uri=True)
    drv = unary_union([wkt.loads(x) for (x,) in m.execute(f'select geometry from "{rdb}" where type="area" and areaType="COMPLETE"')])
    db = sqlite3.connect(f'file:{rdir}/trajectories_{rdb}_v3.sqlite?mode=ro', uri=True)
    ev_per_arm = np.zeros(len(arm_ang), int); n_tracks = 0; per_track = []
    for t in [r[0] for r in db.execute("select name from sqlite_master where type='table'")]:
        a = np.array(db.execute(f"select OBJID,TIMESTAMP,UTM_X,UTM_Y from '{t}' where CLASS='Bicycle' order by OBJID,TIMESTAMP").fetchall(), float)
        if not len(a): continue
        for oid in np.unique(a[:, 0]):
            if cls.get((rdb, t, int(oid))) != 'OUTSIDE': continue
            s = a[a[:, 0] == oid]; xy = s[:, 2:4]; d = xy - ctr; r = np.hypot(*d.T)
            ins = contains_xy(drv, xy[:, 0], xy[:, 1]) & (r > R + 4)
            n_tracks += 1; k = 0
            edges = np.flatnonzero(np.diff(np.r_[0, ins.astype(int), 0]))
            for st, en in zip(edges[::2], edges[1::2]):
                if s[en-1, 1] - s[st, 1] < 0.5: continue
                th = np.arctan2(*d[st:en].mean(0)[::-1])
                arm = int(np.argmin(np.abs(np.angle(np.exp(1j*(arm_ang - th))))))
                ev_per_arm[arm] += 1; k += 1
            per_track.append(k)
    pt = np.array(per_track)
    res[rdb] = dict(outside_tracks=n_tracks, crossing_events=int(ev_per_arm.sum()), per_arm=ev_per_arm.tolist(),
                    tracks_by_n_crossings={int(i): int((pt == i).sum()) for i in np.unique(pt)})
    print(rdb, res[rdb], flush=True)
tot = sum(v['crossing_events'] for v in res.values())
print('TOTAL crossing events', tot)
json.dump(res, open(os.path.join(outdir, 'k1_2b_crossings.json'), 'w'), indent=1)

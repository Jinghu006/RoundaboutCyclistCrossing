"""K1-3A step 1: crossing centres per arm and cyclist approach events.
Crossing centre c_k = median midpoint of all crossing segments assigned to arm k (K1-2b definition).
Approach event (track, arm k): track comes from >= D_FAR m of c_k down to <= D_NEAR m.
Outcome: CROSS if a crossing segment at arm k (midpoint within 10 m of c_k) starts after the approach began.
Per event we keep the time series of (t, x, y, v, a_tan, dist to c_k) from first D_FAR crossing to
carriageway entry (CROSS) or to the closest point (NO_CROSS). Saved as compressed npz (local only, ND licence)."""
import sqlite3, json, sys, os, glob, csv
import numpy as np
from shapely import wkt, contains_xy
from shapely.ops import unary_union
D_FAR, D_NEAR = 30.0, 12.0
root, outdir = sys.argv[1], sys.argv[2]
pat = sys.argv[3] if len(sys.argv) > 3 else 'rdb*'
G = json.load(open(os.path.join(outdir, 'k1_1_geometry.json')))
cls = {(r['rdb'], r['table'], int(r['objid'])): r['cls'] for r in csv.DictReader(open(os.path.join(outdir, 'k1_2_cyclists_rdball.csv')))}
summary = {}
for rdir in sorted(glob.glob(os.path.join(root, pat))):
    rdb = os.path.basename(rdir); g = G[rdb]; ctr = np.array(g['center']); R = g['ring_radius_median']
    arm_ang = np.radians(sorted(g['entries'].values()))
    m = sqlite3.connect(f'file:{rdir}/map_{rdb}/map_{rdb}.sqlite?mode=ro', uri=True)
    lanes = {i: wkt.loads(gm) for i, gm in m.execute(f'select id, geometry from "{rdb}" where type="trafficLane"')}
    drv = unary_union([wkt.loads(x) for (x,) in m.execute(f'select geometry from "{rdb}" where type="area" and areaType="COMPLETE"')])
    db = sqlite3.connect(f'file:{rdir}/trajectories_{rdb}_v3.sqlite?mode=ro', uri=True)
    tracks = []
    for t in [r[0] for r in db.execute("select name from sqlite_master where type='table'")]:
        a = np.array(db.execute(f"select OBJID,TIMESTAMP,UTM_X,UTM_Y,V,ACC_TAN from '{t}' where CLASS='Bicycle' order by OBJID,TIMESTAMP").fetchall(), float)
        if not len(a): continue
        for oid in np.unique(a[:, 0]):
            if cls.get((rdb, t, int(oid))) != 'OUTSIDE': continue
            s = a[a[:, 0] == oid]; xy = s[:, 2:4]; d = xy - ctr; r = np.hypot(*d.T)
            ins = contains_xy(drv, xy[:, 0], xy[:, 1]) & (r > R + 4)
            segs = []
            edges = np.flatnonzero(np.diff(np.r_[0, ins.astype(int), 0]))
            for st, en in zip(edges[::2], edges[1::2]):
                if s[en-1, 1] - s[st, 1] < 0.5: continue
                th = np.arctan2(*d[st:en].mean(0)[::-1])
                arm = int(np.argmin(np.abs(np.angle(np.exp(1j*(arm_ang - th))))))
                segs.append((arm, st, en, xy[st:en].mean(0)))
            tracks.append((t, int(oid), s, segs))
    # crossing locations: greedy density clustering of crossing-segment midpoints (radius 7 m, >= 10 events)
    mids = np.array([sg[3] for tr in tracks for sg in tr[3]])
    alive = np.ones(len(mids), bool); centres = {}; info = {}
    while alive.any():
        P = mids[alive]; idx = np.flatnonzero(alive)
        D = np.hypot(*(P[:, None, :] - P[None, :, :]).transpose(2, 0, 1))
        cnt = (D <= 7).sum(1); j = int(np.argmax(cnt))
        if cnt[j] < 10: break
        memb = idx[D[j] <= 7]; ck = np.median(mids[memb], 0)
        k = len(centres); centres[k] = ck; alive[memb] = False
        from shapely.geometry import Point
        lane_d = {i: lanes[i].distance(Point(*ck)) for i in lanes}
        li = min(lane_d, key=lane_d.get)
        typ = 'entry' if str(li) in [str(x) for x in g['entries']] else ('exit' if str(li) in [str(x) for x in g['exits']] else ('ring' if li in g['ring_lanes'] else 'other'))
        info[k] = dict(n=int(len(memb)), r=float(np.hypot(*(ck - ctr))), nearest_lane=li, lane_type=typ, lane_dist=round(lane_d[li], 1),
                       angle=float(np.degrees(np.arctan2(*(ck - ctr)[::-1]))))
    events = []
    for t, oid, s, segs in tracks:
        xy = s[:, 2:4]
        for k, ck in centres.items():
            dist = np.hypot(*(xy - ck).T)
            far = np.flatnonzero(dist >= D_FAR); near = np.flatnonzero(dist <= D_NEAR)
            if not len(near) or not len(far) or far[0] > near[0]: continue
            i0 = far[far < near[0]][-1]                    # last time >= D_FAR before first near point
            cross = [sg for sg in segs if sg[1] > i0 and np.hypot(*(sg[3] - ck)) <= 7]
            if cross: i1 = cross[0][1]; out = 1
            else:
                j = near[0]; i1 = j + int(np.argmin(dist[j:]))  # closest approach
                out = 0
            if i1 - i0 < 10: continue
            seg = s[i0:i1+1]
            events.append(dict(rdb=rdb, table=t, objid=oid, arm=k, cross=out,
                               t=seg[:, 1] - seg[0, 1], x=seg[:, 2], y=seg[:, 3], v=seg[:, 4], a=seg[:, 5],
                               d=dist[i0:i1+1], r=np.hypot(*(seg[:, 2:4] - ctr).T)))
    n1 = sum(e['cross'] for e in events)
    summary[rdb] = dict(centres={str(k): v.tolist() for k, v in centres.items()}, centre_info={str(k): v for k, v in info.items()}, events=len(events), cross=n1, no_cross=len(events) - n1,
                        per_arm={str(k): [sum(1 for e in events if e['arm'] == k and e['cross']), sum(1 for e in events if e['arm'] == k and not e['cross'])] for k in centres})
    print(rdb, {k: summary[rdb][k] for k in ['events', 'cross', 'no_cross', 'per_arm']}, flush=True)
    np.save(os.path.join(outdir, f'k1_3a_events_{rdb}.npy'), np.array(events, dtype=object), allow_pickle=True)
json.dump(summary, open(os.path.join(outdir, f'k1_3a_events_summary_{pat.replace("*","all")}.json'), 'w'), indent=1)

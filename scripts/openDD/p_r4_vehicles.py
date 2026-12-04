"""Post-hoc (review round 4, 2026-12-03): exiting-vehicle speeds per crosswalk, same selection as v1_budget.py in
'dev' mode (all crosswalks within R + 20 m; pass within 6 m of the centre; moving away from the ring centre;
speed at the last sample >= 15 m before the pass). Writes per-vehicle speeds per crosswalk to a LOCAL work folder
only (openDD per-object data are not published). Usage: p_r4_vehicles.py <root> <ana> <rdb,...> <workdir>"""
import json, os, sys, sqlite3
import numpy as np
root, ana, rdbs, work = sys.argv[1], sys.argv[2], sys.argv[3].split(','), sys.argv[4]
PASS = 6.0; CL = ('Car', 'Medium Vehicle', 'Heavy Vehicle', 'Bus')
src = os.path.join(ana, 'out')
S = json.load(open(os.path.join(src, 'k1_3a_events_summary_rdball.json'))); G = json.load(open(os.path.join(src, 'k1_1_geometry.json')))
for rdb in rdbs:
    s = S[rdb]; ctr = np.array(G[rdb]['center']); R = G[rdb]['ring_radius_median']
    exits = {int(k): np.array(s['centres'][k]) for k, v in s['centre_info'].items() if v['r'] <= R + 20}
    db = sqlite3.connect(f'file:{root}/{rdb}/trajectories_{rdb}_v3.sqlite?mode=ro', uri=True)
    tabs = [r[0] for r in db.execute("select name from sqlite_master where type='table'")]
    V = {k: [] for k in exits}
    for t in tabs:
        for k, ck in exits.items():
            q = (f"select OBJID,TIMESTAMP,UTM_X,UTM_Y,V from '{t}' where CLASS in {CL} and UTM_X between {ck[0]-20} and {ck[0]+20} "
                 f"and UTM_Y between {ck[1]-20} and {ck[1]+20} order by OBJID,TIMESTAMP")
            a = np.array(db.execute(q).fetchall(), float)
            if not len(a): continue
            cut = np.flatnonzero(np.diff(a[:, 0])) + 1
            for g in np.split(a, cut):
                xy = g[:, 2:4]; dist = np.hypot(*(xy - ck).T); j = int(np.argmin(dist))
                if dist[j] > PASS or j == 0: continue
                rr = np.hypot(*(xy - ctr).T)
                if rr[min(j + 3, len(rr) - 1)] - rr[max(j - 3, 0)] <= 0: continue
                up = np.flatnonzero(dist[:j] >= 15)
                if not len(up): continue
                V[k].append(float(g[up[-1], 4]))
    json.dump({str(k): v for k, v in V.items()}, open(os.path.join(work, f'veh_cw_{rdb}.json'), 'w'))
    print(rdb, {k: len(v) for k, v in V.items()}, flush=True)

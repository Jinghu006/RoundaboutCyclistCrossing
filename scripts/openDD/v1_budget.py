"""VEHITS 2027 analysis plan v1, section 7 (RQ3): time budget of vehicles leaving the ring at exit-side crosswalks.
Vehicle: Car, Medium Vehicle, Heavy Vehicle, Bus passing <= 2.5 m from the crosswalk centre while moving away from the ring centre.
v = speed at the last sample >= 15 m (Euclidean) before the pass. T_req = t_r + v/(2b). Cyclist side: T_avail(d) of crossers.
Independent pairing: share of (T_avail, T_req) pairs with T_avail < T_req. Aggregates only."""
import json, os, sys, sqlite3
import numpy as np
root, ana = sys.argv[1], sys.argv[2]; rdbs = sys.argv[3].split(','); MODE = sys.argv[4] if len(sys.argv) > 4 else 'plan'
PASS, ALLCW = (2.5, False) if MODE == 'plan' else (6.0, True)   # 'dev': deviation 1 (6 m) + deviation 2 (all near crosswalks)
src = os.path.join(ana, 'out'); out = os.path.join(ana, 'out_vehits')
S = json.load(open(os.path.join(src, 'k1_3a_events_summary_rdball.json'))); G = json.load(open(os.path.join(src, 'k1_1_geometry.json')))
CL = ('Car', 'Medium Vehicle', 'Heavy Vehicle', 'Bus'); TR = [0.5, 1.0]; BB = [2.0, 3.0]; DS = [20, 15, 12]
res = {}
for rdb in rdbs:
    s = S[rdb]; ctr = np.array(G[rdb]['center']); R = G[rdb]['ring_radius_median']
    exits = {int(k): np.array(s['centres'][k]) for k, v in s['centre_info'].items() if v['r'] <= R + 20 and (ALLCW or v['lane_type'] == 'exit')}
    db = sqlite3.connect(f'file:{root}/{rdb}/trajectories_{rdb}_v3.sqlite?mode=ro', uri=True)
    tabs = [r[0] for r in db.execute("select name from sqlite_master where type='table'")]
    V = {k: [] for k in exits}; Vpass = {k: [] for k in exits}
    for t in tabs:
        for k, ck in exits.items():
            q = (f"select OBJID,TIMESTAMP,UTM_X,UTM_Y,V from '{t}' where CLASS in {CL} and UTM_X between {ck[0]-20} and {ck[0]+20} "
                 f"and UTM_Y between {ck[1]-20} and {ck[1]+20} order by OBJID,TIMESTAMP")
            a = np.array(db.execute(q).fetchall(), float)
            if not len(a): continue
            for oid in np.unique(a[:, 0]):
                g = a[a[:, 0] == oid]; xy = g[:, 2:4]; dist = np.hypot(*(xy - ck).T); j = int(np.argmin(dist))
                if dist[j] > PASS or j == 0: continue
                rr = np.hypot(*(xy - ctr).T)
                if rr[min(j + 3, len(rr) - 1)] - rr[max(j - 3, 0)] <= 0: continue        # moving towards the ring: entering vehicle
                up = np.flatnonzero(dist[:j] >= 15)
                if not len(up): continue
                V[k].append(g[up[-1], 4]); Vpass[k].append(g[j, 4])
    # cyclist side
    ev = np.load(os.path.join(src, f'k1_3a_events_{rdb}.npy'), allow_pickle=True)
    Ta = {d: [] for d in DS}
    for e in ev:
        if e['arm'] not in exits or not e['cross']: continue
        for d in DS:
            hit = np.flatnonzero(e['d'] <= d)
            if not len(hit) or hit[0] >= len(e['t']) - 1: continue
            Ta[d].append(float(e['t'][-1] - e['t'][hit[0]]))
    v = np.concatenate([V[k] for k in exits]) if exits else np.array([]); vp = np.concatenate([Vpass[k] for k in exits]) if exits else np.array([])
    o = dict(exit_crosswalks=len(exits), vehicles=int(len(v)), per_crosswalk_vehicles={str(k): len(V[k]) for k in exits})
    if len(v):
        o['v15_q05_50_95'] = [round(float(x), 2) for x in np.quantile(v, [0.05, 0.5, 0.95])]
        o['v_pass_q05_50_95'] = [round(float(x), 2) for x in np.quantile(vp, [0.05, 0.5, 0.95])]
        o['T_req'] = {}; o['T_avail'] = {}; o['share_pairs_short'] = {}
        for tr in TR:
            for b in BB:
                Tr = tr + v / (2 * b); key = f't_r={tr},b={b}'
                o['T_req'][key] = [round(float(x), 2) for x in np.quantile(Tr, [0.05, 0.5, 0.95])]
                Trs = np.sort(Tr)
                for d in DS:
                    ta = np.array(Ta[d])
                    if len(ta): o['share_pairs_short'][f'{key}|d={d}'] = round(float(1 - np.mean(np.searchsorted(Trs, ta, side='right') / len(Trs))), 3)   # P(T_avail < T_req)
        for d in DS:
            if Ta[d]: o['T_avail'][str(d)] = dict(n=len(Ta[d]), q05_50_95=[round(float(x), 2) for x in np.quantile(Ta[d], [0.05, 0.5, 0.95])])
    res[rdb] = dict(o, _v=v.tolist(), _ta={str(d): Ta[d] for d in DS})
    print(rdb, json.dumps(o), flush=True)
json.dump(res, open(os.path.join(out, f'v1_budget_{MODE}_{"_".join(rdbs)}.json'), 'w'))

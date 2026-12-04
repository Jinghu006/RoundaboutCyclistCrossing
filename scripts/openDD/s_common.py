"""Shared feature construction for the VEHITS 2027 supplementary analyses S2 and S3
(VEHITS2027_analysis_plan_v1_supplement_2026-11-30.md). Copies the event, frame and feature
logic of v1_predict.py unchanged; adds optional recomputation of speed and acceleration from
positions, position noise and latency (S3). Per-event data stay on the analysis machine."""
import json, os, pickle, sqlite3
import numpy as np
from shapely import wkt, contains_xy
from shapely.geometry import Point
from shapely.ops import unary_union
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

def gbm():
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, random_state=0)

def load(root, ana, cache):
    """Events, crosswalk frames and drivable areas (as in v1_predict.py); cached locally."""
    if os.path.exists(cache):
        return pickle.load(open(cache, 'rb'))
    src = os.path.join(ana, 'out')
    S = json.load(open(os.path.join(src, 'k1_3a_events_summary_rdball.json'))); G = json.load(open(os.path.join(src, 'k1_1_geometry.json')))
    data, dev = {}, []
    for rdb, s in S.items():
        fn = os.path.join(src, f'k1_3a_events_{rdb}.npy')
        if not os.path.exists(fn) or not s['events']: continue
        ev = np.load(fn, allow_pickle=True); ctr = np.array(G[rdb]['center']); R = G[rdb]['ring_radius_median']
        m = sqlite3.connect(f'file:{root}/{rdb}/map_{rdb}/map_{rdb}.sqlite?mode=ro', uri=True)
        lanes = [wkt.loads(g) for (g,) in m.execute(f'select geometry from "{rdb}" where type="trafficLane"')]
        drv = unary_union([wkt.loads(x) for (x,) in m.execute(f'select geometry from "{rdb}" where type="area" and areaType="COMPLETE"')])
        bnd = drv.boundary; frame = {}
        for k, inf in s['centre_info'].items():
            if inf['r'] > R + 20: continue
            ck = np.array(s['centres'][k]); P = Point(*ck)
            ln = min(lanes, key=lambda L: L.distance(P))
            if ln.distance(P) > 10: dev.append(f'{rdb} centre {k}: nearest lane > 10 m'); continue
            sp = ln.project(P); a = np.array(ln.interpolate(max(sp - 1, 0)).coords[0]); b = np.array(ln.interpolate(min(sp + 1, ln.length)).coords[0])
            th = (b - a) / np.linalg.norm(b - a)
            if (ctr - ck) @ th < 0: th = -th
            frame[int(k)] = (ck, th, np.array([-th[1], th[0]]), float(bnd.distance(P)))
        data[rdb] = dict(ev=list(ev), ctr=ctr, frame=frame, drv=drv, bnd=bnd)
    pickle.dump((data, dev), open(cache, 'wb'))
    return data, dev

def _speed(t, x, y, i):
    j0 = max(0, int(np.searchsorted(t, t[i] - 0.5)))
    if j0 >= i: return 0.0, j0
    return float(np.hypot(x[i] - x[j0], y[i] - y[j0]) / (t[i] - t[j0])), j0

def kin(t, x, y, v, a, i, ck):
    """As v1_predict.kin, with speed v and acceleration a passed in."""
    j0 = max(0, int(np.searchsorted(t, t[i] - 0.5))); jm = max(0, int(np.searchsorted(t, t[i] - 1.0)))
    hv = np.array([x[i] - x[j0], y[i] - y[j0]]); hv /= (np.linalg.norm(hv) + 1e-9)
    hp = np.array([x[jm+1] - x[jm], y[jm+1] - y[jm]]) if i > jm else hv
    to_c = np.array([ck[0] - x[i], ck[1] - y[i]]); dist = np.linalg.norm(to_c); to_cn = to_c / (dist + 1e-9)
    hrate = float(np.arctan2(hp[0]*hv[1] - hp[1]*hv[0], hp @ hv) / max(t[i] - t[jm], 0.1))
    return hv, [v, a, float(hv @ to_cn), float(abs(hv[0]*to_c[1] - hv[1]*to_c[0])), hrate]

def rows(data, dists, mode='orig', sigma=0.0, delta=0.0, seed=0):
    """mode 'orig': speed and acceleration from the dataset (= v1).
    mode 'recomp': both recomputed causally from positions (0.5 s windows).
    sigma: i.i.d. Gaussian noise (m) on x and y per frame; delta: latency (s).
    The trigger index (first sample with true distance <= d), labels and T are unchanged."""
    out = []; rng = np.random.default_rng(seed)
    for rdb, D in data.items():
        ctr, frame, drv, bnd = D['ctr'], D['frame'], D['drv'], D['bnd']
        for e in D['ev']:
            if e['arm'] not in frame: continue
            ck, th, nh, hw = frame[e['arm']]
            t = e['t']; x = e['x'].copy(); y = e['y'].copy()
            if sigma > 0:
                x = x + rng.normal(0, sigma, len(x)); y = y + rng.normal(0, sigma, len(y))
            for d in dists:
                hit = np.flatnonzero(e['d'] <= d)
                if not len(hit): continue
                i0 = int(hit[0])
                if e['cross'] and i0 >= len(t) - 1: continue
                i = i0 if delta <= 0 else max(0, int(np.searchsorted(t, t[i0] - delta, side='right')) - 1)
                if mode == 'orig':
                    vv, aa = float(e['v'][i]), float(e['a'][i])
                else:
                    vv, j0 = _speed(t, x, y, i); vp, _ = _speed(t, x, y, j0)
                    aa = (vv - vp) / max(t[i] - t[j0], 0.1)
                hv, K = kin(t, x, y, vv, aa, i, ck); pos = np.array([x[i], y[i]]); p = pos - ctr; rr = np.linalg.norm(p); pn = p / rr; vel = hv * vv
                Rf = [float(vel @ pn), float((pn[0]*vel[1] - pn[1]*vel[0]) / rr), rr]
                q = pos - ck; u = float(q @ th); w = float(q @ nh); sgn = 1.0 if w >= 0 else -1.0
                sd = float(bnd.distance(Point(*pos))) * (1 if contains_xy(drv, pos[0], pos[1]) else -1)
                M = [u, abs(w), float(hv @ (-sgn * nh)), float(hv @ th), sd, hw]
                out.append(dict(rdb=rdb, cw=f'{rdb}_{e["arm"]}', grp=f'{rdb}_{e["table"]}', cyc=f'{rdb}_{e["table"]}_{e["objid"]}',
                                d=d, y=int(e['cross']), K=K, R=Rf, M=M, T=float(t[-1] - t[i0])))
    return out

FS = {'K': lambda r: r['K'], 'KR': lambda r: r['K'] + r['R'], 'KM': lambda r: r['K'] + r['M']}

def fs_posthoc(ana):
    """Post-hoc feature sets (2026-12-01 diagnostics): KRp = K+R with r - R; KMnh = K+M without h_w."""
    G = json.load(open(os.path.join(ana, 'out', 'k1_1_geometry.json'))); RO = {k: v['ring_radius_median'] for k, v in G.items()}
    return {'KRp': lambda r: r['K'] + r['R'][:2] + [r['R'][2] - RO[r['rdb']]], 'KMnh': lambda r: r['K'] + r['M'][:5]}

def wauc(s, y, w):
    o = np.argsort(s, kind='mergesort'); s, y, w = s[o], y[o], w[o]
    _, idx, inv = np.unique(s, return_index=True, return_inverse=True)
    wn = np.bincount(inv, w * (1 - y)); wp = np.bincount(inv, w * y)
    cn = np.cumsum(wn) - wn
    return float(((cn + 0.5 * wn) * wp).sum() / (wp.sum() * wn.sum()))

def arrays(R_):
    y = np.array([r['y'] for r in R_]); site = np.array([r['rdb'] for r in R_]); grp = np.array([r['grp'] for r in R_]); cyc = np.array([r['cyc'] for r in R_])
    tests = [s_ for s_ in np.unique(site) if (site == s_).sum() >= 30 and min((y[site == s_] == 1).sum(), (y[site == s_] == 0).sum()) >= 10]
    return y, site, grp, cyc, tests

def splits(y, site, grp, tests):
    return {'within': [(tr, te) for tr, te in GroupKFold(5).split(y, y, grp)],
            'loro': [(np.flatnonzero(site != t), np.flatnonzero(site == t)) for t in tests]}

def conf_metrics(p, y):
    conf = (p >= 0.9) | (p <= 0.1)
    return float(conf.mean()), (float(((p[conf] > 0.5) == y[conf]).mean()) if conf.any() else None)

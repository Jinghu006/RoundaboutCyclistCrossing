"""VEHITS 2027 analysis plan v1 (claude/VEHITS2027_analysis_plan_v1_2026-11-28.md), sections 1-6.
Events: K1-3A (k1_3a_events_*.npy, crossing centres within R+20 m). Feature sets K, K+R (= K1-3A), K+M (crosswalk frame).
Schemes: within (GroupKFold 5 by recording), LORO, LORO without rdb1, rdb1->others, others->rdb1.
Cluster bootstrap over cyclists (2,000, predictions fixed). Aggregates only (openDD CC BY-ND)."""
import json, os, sys, sqlite3
import numpy as np
from shapely import wkt, contains_xy
from shapely.geometry import Point
from shapely.ops import unary_union
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold
root, ana = sys.argv[1], sys.argv[2]; out = os.path.join(ana, 'out_vehits'); src = os.path.join(ana, 'out')
S = json.load(open(os.path.join(src, 'k1_3a_events_summary_rdball.json'))); G = json.load(open(os.path.join(src, 'k1_1_geometry.json')))
DS = [int(a) for a in sys.argv[3].split(',')] if len(sys.argv) > 3 else [25, 20, 15, 12, 10]; NB = 2000; rng = np.random.default_rng(20261128)
def kin(e, i, ck):
    t, x, y = e['t'], e['x'], e['y']
    j0 = max(0, int(np.searchsorted(t, t[i] - 0.5))); jm = max(0, int(np.searchsorted(t, t[i] - 1.0)))
    hv = np.array([x[i] - x[j0], y[i] - y[j0]]); hv /= (np.linalg.norm(hv) + 1e-9)
    hp = np.array([x[jm+1] - x[jm], y[jm+1] - y[jm]]) if i > jm else hv
    to_c = np.array([ck[0] - x[i], ck[1] - y[i]]); dist = np.linalg.norm(to_c); to_cn = to_c / (dist + 1e-9)
    hrate = float(np.arctan2(hp[0]*hv[1] - hp[1]*hv[0], hp @ hv) / max(t[i] - t[jm], 0.1))
    return hv, [e['v'][i], e['a'][i], float(hv @ to_cn), float(abs(hv[0]*to_c[1] - hv[1]*to_c[0])), hrate]
rows, dev = [], []
for rdb, s in S.items():
    fn = os.path.join(src, f'k1_3a_events_{rdb}.npy')
    if not os.path.exists(fn) or not s['events']: continue
    ev = np.load(fn, allow_pickle=True); ctr = np.array(G[rdb]['center']); R = G[rdb]['ring_radius_median']
    m = sqlite3.connect(f'file:{root}/{rdb}/map_{rdb}/map_{rdb}.sqlite?mode=ro', uri=True)
    lanes = [wkt.loads(g) for (g,) in m.execute(f'select geometry from "{rdb}" where type="trafficLane"')]
    drv = unary_union([wkt.loads(x) for (x,) in m.execute(f'select geometry from "{rdb}" where type="area" and areaType="COMPLETE"')]); bnd = drv.boundary
    frame = {}
    for k, inf in s['centre_info'].items():
        if inf['r'] > R + 20: continue
        ck = np.array(s['centres'][k]); P = Point(*ck)
        ln = min(lanes, key=lambda L: L.distance(P))
        if ln.distance(P) > 10: dev.append(f'{rdb} centre {k}: nearest lane {ln.distance(P):.1f} m > 10 m, events excluded from K+M'); continue
        sp = ln.project(P); a = np.array(ln.interpolate(max(sp - 1, 0)).coords[0]); b = np.array(ln.interpolate(min(sp + 1, ln.length)).coords[0])
        th = (b - a) / np.linalg.norm(b - a)
        if (ctr - ck) @ th < 0: th = -th
        frame[int(k)] = (ck, th, np.array([-th[1], th[0]]), float(bnd.distance(P)), inf['lane_type'])
    for e in ev:
        if e['arm'] not in frame: continue
        ck, th, nh, hw, ltype = frame[e['arm']]
        for d in DS:
            hit = np.flatnonzero(e['d'] <= d)
            if not len(hit): continue
            i = int(hit[0])
            if e['cross'] and i >= len(e['t']) - 1: continue
            hv, K = kin(e, i, ck); pos = np.array([e['x'][i], e['y'][i]]); p = pos - ctr; rr = np.linalg.norm(p); pn = p / rr; vel = hv * e['v'][i]
            Rf = [float(vel @ pn), float((pn[0]*vel[1] - pn[1]*vel[0]) / rr), rr]
            q = pos - ck; u = float(q @ th); w = float(q @ nh); sgn = 1.0 if w >= 0 else -1.0
            sd = float(bnd.distance(Point(*pos))) * (1 if contains_xy(drv, pos[0], pos[1]) else -1)
            M = [u, abs(w), float(hv @ (-sgn * nh)), float(hv @ th), sd, hw]
            rows.append(dict(rdb=rdb, cw=f'{rdb}_{e["arm"]}', grp=f'{rdb}_{e["table"]}', cyc=f'{rdb}_{e["table"]}_{e["objid"]}', d=d, y=int(e['cross']),
                             K=K, R=Rf, M=M, T=float(e['t'][-1] - e['t'][i]), ltype=ltype))
FS = {'K': lambda r: r['K'], 'KR': lambda r: r['K'] + r['R'], 'KM': lambda r: r['K'] + r['M']}
MD = {'gbm': lambda: HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, random_state=0),
      'logit': lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=4000))}
def wauc(s, y, w):
    o = np.argsort(s, kind='mergesort'); s, y, w = s[o], y[o], w[o]
    _, idx, inv = np.unique(s, return_index=True, return_inverse=True)
    wn = np.bincount(inv, w * (1 - y)); wp = np.bincount(inv, w * y)
    cn = np.cumsum(wn) - wn
    return float(((cn + 0.5 * wn) * wp).sum() / (wp.sum() * wn.sum()))
res = dict(deviations=dev, per_d={})
for d in DS:
    R_ = [r for r in rows if r['d'] == d]; y = np.array([r['y'] for r in R_]); site = np.array([r['rdb'] for r in R_])
    grp = np.array([r['grp'] for r in R_]); cw = np.array([r['cw'] for r in R_]); cyc = np.array([r['cyc'] for r in R_])
    tests = [s_ for s_ in np.unique(site) if (site == s_).sum() >= 30 and min((y[site == s_] == 1).sum(), (y[site == s_] == 0).sum()) >= 10]
    tmask = np.isin(site, tests); nr1 = [t for t in tests if t != 'rdb1']
    schemes = {'within': [(tr, te) for tr, te in GroupKFold(5).split(y, y, grp)],
               'loro': [(np.flatnonzero(site != t), np.flatnonzero(site == t)) for t in tests],
               'loro_no_rdb1': [(np.flatnonzero((site != t) & (site != 'rdb1')), np.flatnonzero(site == t)) for t in nr1],
               'rdb1_to_others': [(np.flatnonzero(site == 'rdb1'), np.flatnonzero(np.isin(site, nr1)))],
               'others_to_rdb1': [(np.flatnonzero(site != 'rdb1'), np.flatnonzero(site == 'rdb1'))]}
    P = {}
    for fs, f in FS.items():
        X = np.array([f(r) for r in R_])
        for mn, mk in MD.items():
            for sc, splits in schemes.items():
                p = np.full(len(y), np.nan)
                for tr, te in splits: p[te] = mk().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
                P[(fs, mn, sc)] = p
    pr = np.full(len(y), np.nan)
    for tr, te in schemes['within']:
        rate = {c: y[tr][cw[tr] == c].mean() for c in np.unique(cw[tr])}; g = y[tr].mean()
        pr[te] = [rate.get(c, g) for c in cw[te]]
    P[('prior', '-', 'within')] = pr
    ev_mask = {'within': tmask, 'loro': tmask, 'loro_no_rdb1': np.isin(site, nr1), 'rdb1_to_others': np.isin(site, nr1), 'others_to_rdb1': site == 'rdb1'}
    ucyc, cinv = np.unique(cyc, return_inverse=True)
    BW = np.stack([np.bincount(cinv, minlength=0)[cinv] * 0 + np.bincount(rng.integers(0, len(ucyc), len(ucyc)), minlength=len(ucyc))[cinv] for _ in range(NB)])
    def stat(key, mask, boot=True):
        p = P[key]; m = mask & ~np.isnan(p); yy = y[m]; pp = p[m]
        a = wauc(pp, yy, np.ones(m.sum())); bs = np.array([wauc(pp, yy, BW[b][m].astype(float)) for b in range(NB)]) if boot else np.array([a, a])
        conf = (pp >= 0.9) | (pp <= 0.1)
        return dict(n=int(m.sum()), auc=round(a, 3), ci=[round(float(q), 3) for q in np.quantile(bs, [0.025, 0.975])],
                    brier=round(float(np.mean((pp - yy) ** 2)), 3), conf_share=round(float(conf.mean()), 3),
                    conf_acc=round(float(((pp[conf] > 0.5) == yy[conf]).mean()), 3) if conf.any() else None), bs
    out_d = dict(n=len(y), n_cross=int(y.sum()), test_sites=tests, per_site_n={t: [int((y[site == t] == 1).sum()), int((y[site == t] == 0).sum())] for t in np.unique(site)}, metrics={}, contrasts={}, per_site_loro={})
    BS = {}
    for key in P:
        sc = key[2]; st, bs = stat(key, ev_mask[sc]); out_d['metrics']['|'.join(key)] = st; BS[key] = bs
    for t in tests:
        for fs in FS: out_d['per_site_loro'][f'{fs}|gbm|{t}'] = stat((fs, 'gbm', 'loro'), site == t, False)[0]['auc']
    def diff(k1, k2, name):
        dd = BS[k1] - BS[k2]; pt = out_d['metrics']['|'.join(k1)]['auc'] - out_d['metrics']['|'.join(k2)]['auc']
        out_d['contrasts'][name] = dict(diff=round(pt, 3), ci=[round(float(q), 3) for q in np.quantile(dd, [0.025, 0.975])])
    for mn in MD:
        diff(('KR', mn, 'within'), ('KR', mn, 'loro'), f'C1_{mn}_KR_within_minus_loro')
        diff(('KM', mn, 'loro'), ('KR', mn, 'loro'), f'C2_{mn}_KM_minus_KR_loro')
        diff(('KM', mn, 'loro'), ('K', mn, 'loro'), f'{mn}_KM_minus_K_loro')
        diff(('KR', mn, 'within'), ('KR', mn, 'loro_no_rdb1'), f'C3a_{mn}_KR_within_minus_loro_no_rdb1')
        diff(('KM', mn, 'loro_no_rdb1'), ('KR', mn, 'loro_no_rdb1'), f'C3b_{mn}_KM_minus_KR_loro_no_rdb1')
    Tc = np.array([r['T'] for r in R_ if r['y'] == 1]); out_d['T_avail_cross_q'] = [round(float(q), 2) for q in np.quantile(Tc, [0.05, 0.25, 0.5, 0.75, 0.95])]
    res['per_d'][d] = out_d
    print(d, json.dumps({k: out_d[k] for k in ['n', 'n_cross', 'test_sites', 'contrasts']}), flush=True)
json.dump(res, open(os.path.join(out, 'v1_predict_d' + '_'.join(map(str, DS)) + '.json'), 'w'), indent=1)

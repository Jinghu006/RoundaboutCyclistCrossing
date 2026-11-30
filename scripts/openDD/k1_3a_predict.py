"""K1-3A step 2: how early can we tell whether an approaching cyclist will cross arm k?
and how well can we predict when the cyclist reaches the carriageway?
Events from k1_3a_events (crossing clusters within R_ring + 20 m only).
At distance d from the crossing centre (first sample with dist <= d) compute kinematic features
(no site identity): v, a_tan, cos(heading, direction to centre), lateral miss distance,
heading rate (last 1 s), radial velocity w.r.t. ring centre, angular velocity around ring centre,
distance to ring centre. Classifiers: logistic regression and gradient boosting.
Validation: leave-one-roundabout-out (transfer) and 5-fold grouped by recording (within-site).
Arrival time (CROSS only): T_hat = (d - d_entry_med)/v vs actual time to carriageway entry."""
import json, os, sys, glob
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.model_selection import GroupKFold
outdir = sys.argv[1]
S = json.load(open(os.path.join(outdir, 'k1_3a_events_summary_rdball.json')))
G = json.load(open(os.path.join(outdir, 'k1_1_geometry.json')))
DS = [25, 20, 15, 12, 10, 8, 6]
def feats(e, i, ck, ctr):
    t, x, y = e['t'], e['x'], e['y']
    j0 = max(0, int(np.searchsorted(t, t[i] - 0.5)))
    jm = max(0, int(np.searchsorted(t, t[i] - 1.0)))
    hv = np.array([x[i] - x[j0], y[i] - y[j0]]); hv /= (np.linalg.norm(hv) + 1e-9)
    hp = np.array([x[jm+1] - x[jm], y[jm+1] - y[jm]]) if i > jm else hv
    to_c = np.array([ck[0] - x[i], ck[1] - y[i]]); dist = np.linalg.norm(to_c); to_cn = to_c / (dist + 1e-9)
    cosh = float(hv @ to_cn); miss = float(abs(hv[0]*to_c[1] - hv[1]*to_c[0]))
    hrate = float(np.arctan2(hp[0]*hv[1] - hp[1]*hv[0], hp @ hv) / max(t[i] - t[jm], 0.1))
    p = np.array([x[i], y[i]]) - ctr; rr = np.linalg.norm(p); pn = p / rr
    vel = hv * e['v'][i]
    return [e['v'][i], e['a'][i], cosh, miss, hrate, float(vel @ pn), float((pn[0]*vel[1] - pn[1]*vel[0]) / rr), rr]
FN = ['v', 'a_tan', 'cos_heading_to_crossing', 'lateral_miss', 'heading_rate', 'radial_vel', 'angular_vel', 'r_ring']
rows = []
for rdb, s in S.items():
    fn = os.path.join(outdir, f'k1_3a_events_{rdb}.npy')
    if not os.path.exists(fn): continue
    ev = np.load(fn, allow_pickle=True); ctr = np.array(G[rdb]['center']); R = G[rdb]['ring_radius_median']
    near = {int(k) for k, v in s['centre_info'].items() if v['r'] <= R + 20}
    for e in ev:
        if e['arm'] not in near: continue
        ck = np.array(s['centres'][str(e['arm'])])
        d_end = float(e['d'][-1])
        for d in DS:
            hit = np.flatnonzero(e['d'] <= d)
            if not len(hit): continue
            i = int(hit[0])
            if e['cross'] and i >= len(e['t']) - 1: continue      # already at carriageway
            rows.append(dict(rdb=rdb, cl=f"{rdb}_{e['arm']}", grp=f"{rdb}_{e['table']}", d=d, y=e['cross'],
                             X=feats(e, i, ck, ctr), T=float(e['t'][-1] - e['t'][i]), d_end=d_end, v=float(e['v'][i])))
print('events per d:', {d: sum(1 for r in rows if r['d'] == d) for d in DS})
res = {}
for d in DS:
    R_ = [r for r in rows if r['d'] == d]
    X = np.array([r['X'] for r in R_]); y = np.array([r['y'] for r in R_])
    site = np.array([r['rdb'] for r in R_]); grp = np.array([r['grp'] for r in R_]); cl = np.array([r['cl'] for r in R_])
    out = dict(n=len(y), n_cross=int(y.sum()))
    # prior baseline: per-crossing cross rate (uses site identity; upper bound for a purely map-based prior)
    for name, mk in [('logit', lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))),
                     ('gbm', lambda: HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15))]:
        for cvname, splits in [('loro', [(site != s_, site == s_) for s_ in np.unique(site) if (site == s_).sum() >= 30]),
                               ('within', [(np.isin(np.arange(len(y)), tr), np.isin(np.arange(len(y)), te)) for tr, te in GroupKFold(5).split(X, y, grp)])]:
            p = np.full(len(y), np.nan)
            for tr, te in splits:
                if len(np.unique(y[tr])) < 2: continue
                mdl = mk().fit(X[tr], y[tr]); p[te] = mdl.predict_proba(X[te])[:, 1]
            m = ~np.isnan(p)
            out[f'{name}_{cvname}_auc'] = round(float(roc_auc_score(y[m], p[m])), 3)
            out[f'{name}_{cvname}_acc'] = round(float(accuracy_score(y[m], p[m] > 0.5)), 3)
            out[f'{name}_{cvname}_acc_conf90'] = round(float(np.mean(((p[m] > 0.9) | (p[m] < 0.1)))), 3)   # share decided with >=90% confidence
    prior = np.array([y[cl == c].mean() for c in cl])
    out['prior_crossing_rate_acc'] = round(float(accuracy_score(y, prior > 0.5)), 3)
    # arrival time for CROSS events
    Rc = [r for r in R_ if r['y'] == 1]
    dend = {c: np.median([r['d_end'] for r in Rc if r['cl'] == c]) for c in set(r['cl'] for r in Rc)}
    err = np.array([(max(d - dend[r['cl']], 0) / max(r['v'], 0.5)) - r['T'] for r in Rc])
    Tact = np.array([r['T'] for r in Rc])
    out['v_median'] = round(float(np.median([r['v'] for r in R_])), 2)
    out['arrival_T_actual_median_s'] = round(float(np.median(Tact)), 2)
    out['arrival_err_q05_q50_q95_s'] = [round(float(q), 2) for q in np.quantile(err, [0.05, 0.5, 0.95])]
    res[d] = out
    print(d, out, flush=True)
json.dump(dict(features=FN, results=res), open(os.path.join(outdir, 'k1_3a_predict.json'), 'w'), indent=1)

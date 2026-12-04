"""Post-hoc (review round 2, 2026-12-03): directional errors behind rule D. For the two settings where D is met
(GBM K+R' within sites at 12 m; GRU under LORO at 10 m, ensemble of three seeds from p_seq.py) and, for comparison,
GBM K+R' within at 15/10 m and LORO at 10 m: confident crossing (p >= 0.9), uncertain, confident non-crossing (p <= 0.1),
share of crossings confidently dismissed, crossing rate among confident dismissals, coverage relative to the 20 m
test cohort (1,932 events). Cyclist-clustered bootstrap (2,000). Aggregates only.
Usage: p_ruleD.py <s_common dir> <root> <ana> <cache> <seq workdir>"""
import sys, os, json
import numpy as np
sys.path.insert(0, sys.argv[1]); import s_common as C
root, ana, cache, work = sys.argv[2:6]
data, _ = C.load(root, ana, cache); FSP = C.fs_posthoc(ana); rng = np.random.default_rng(20261203); NB = 2000
n20 = None; res = {}
def summarise(p, y, cyc, site, n_ref):
    pos, neg = p >= 0.9, p <= 0.1; u, inv = np.unique(cyc, return_inverse=True)
    W = np.stack([np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))[inv] for _ in range(NB)]).astype(float)
    def ci(num, den): b = (W * num).sum(1) / np.maximum((W * den).sum(1), 1e-9); return [round(float(q), 3) for q in np.quantile(b, [.025, .975])]
    o = dict(n=int(len(y)), n_cross=int(y.sum()), conf_pos=int(pos.sum()), conf_neg=int(neg.sum()), uncertain=int((~pos & ~neg).sum()),
             coverage=round(float((pos | neg).mean()), 3), coverage_vs_20m_cohort=round(float((pos | neg).sum() / n_ref), 3),
             acc_conf=round(float(((p[pos | neg] > 0.5) == y[pos | neg]).mean()), 3),
             crossings_conf_dismissed=round(float((neg & (y == 1)).sum() / y.sum()), 3), crossings_conf_dismissed_ci=ci((neg & (y == 1)).astype(float), (y == 1).astype(float)),
             cross_rate_among_dismissed=round(float(y[neg].mean()), 3) if neg.any() else None, cross_rate_among_dismissed_ci=ci((neg & (y == 1)).astype(float), neg.astype(float)),
             noncross_among_conf_pos=round(float(1 - y[pos].mean()), 3) if pos.any() else None,
             crossings_conf_detected=round(float((pos & (y == 1)).sum() / y.sum()), 3))
    o['per_site_cross_rate_among_dismissed'] = {s_: (round(float(y[neg & (site == s_)].mean()), 3) if (neg & (site == s_)).any() else None, int((neg & (site == s_)).sum())) for s_ in np.unique(site)}
    return o
for d in [20, 15, 12, 10]:
    R_ = C.rows(data, [d], 'orig'); y, site, grp, cyc, tests = C.arrays(R_); tm = np.isin(site, tests)
    if d == 20: n20 = int(tm.sum())
    if d == 20: continue
    X = np.array([FSP['KRp'](r) for r in R_]); sp = C.splits(y, site, grp, tests)
    for sc in ['within', 'loro']:
        p = np.full(len(y), np.nan)
        for tr, te in sp[sc]: p[te] = C.gbm().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        res[f'GBM_KRp|{sc}|{d}'] = summarise(p[tm], y[tm], cyc[tm], site[tm], n20)
    if d == 10:
        pg = np.mean([np.load(os.path.join(work, f'seq_d10_loro_s{s}.npy')) for s in range(3)], 0)
        res['GRU|loro|10'] = summarise(pg[tm], y[tm], cyc[tm], site[tm], n20)
json.dump(dict(n_test_20m=n20, results=res), open(os.path.join(ana, 'out_vehits', 'p_ruleD.json'), 'w'), indent=1)
for k, v in res.items(): print(k, json.dumps({a: b for a, b in v.items() if a != 'per_site_cross_rate_among_dismissed'}), json.dumps(v['per_site_cross_rate_among_dismissed']))

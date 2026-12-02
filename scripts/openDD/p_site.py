"""Per-site heterogeneity (post-hoc, descriptive; paper Figure 5 / Section 5.2): AUC per test roundabout with a
cyclist-clustered bootstrap (2,000 replicates), gradient boosting, K+R (pre-specified) and K+R' (r - R).
openDD: within-site (GroupKFold by recording, as v1) and LORO predictions, evaluated per test site.
varieD: models trained on all openDD events, evaluated per site (all events).
Same settings as v1_predict.py / p_diag_*.py; aggregates only.
Usage: p_site.py <s_common dir> <openDD root> <openDD ana> <openDD cache> <varieD cache dir> <out dir> <d>"""
import sys, os, json, glob, pickle
import numpy as np
sys.path.insert(0, sys.argv[1]); import s_common as C
odd_root, odd_ana, odd_cache, vcache, outdir, d = sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6], int(sys.argv[7])
G = json.load(open(os.path.join(odd_ana, 'out', 'k1_1_geometry.json'))); RO = {k: v['ring_radius_median'] for k, v in G.items()}
RV = {'20220524_VM_Lanaken_DM': 12.5, '20220524_NM_Lanaken_DJIairPolice': 12.5, 'HED Stevoortweg': 10.7, 'Dilsen-Stokkem_NM': 23.5, 'Dilsen-Stokkem_VM_DMcombined_part1': 22.0}
def rv(fn): return [v for k, v in RV.items() if fn.startswith(k)][0]
FSO = {'KR': lambda r: r['K'] + r['R'], 'KRp': lambda r: r['K'] + r['R'][:2] + [r['R'][2] - RO[r['rdb']]]}
FSV = {'KR': lambda r: r['K'] + r['R'], 'KRp': lambda r: r['K'] + r['R'][:2] + [r['R'][2] - rv(r['file'])]}
NB = 2000; rng = np.random.default_rng(20261202 + d)
data, _ = C.load(odd_root, odd_ana, odd_cache)
O = C.rows(data, [d], 'orig'); y, site, grp, cyc, tests = C.arrays(O); sp = C.splits(y, site, grp, tests)
V = [r for f in sorted(glob.glob(os.path.join(vcache, 's1_*.pkl'))) for r in pickle.load(open(f, 'rb'))['rows'] if r['d'] == d]
yv = np.array([r['y'] for r in V]); sv = np.array([r['rdb'] for r in V]); cv = np.array([r['cyc'] for r in V])
def boot(p, yy, cc):
    u, inv = np.unique(cc, return_inverse=True)
    bs = [C.wauc(p, yy, np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))[inv].astype(float)) for _ in range(NB)]
    return [round(float(q), 3) for q in np.quantile(bs, [.025, .975])]
res = dict(d=d, openDD={}, varieD={}, n={})
for fs in FSO:
    X = np.array([FSO[fs](r) for r in O])
    for sc in ['within', 'loro']:
        p = np.full(len(y), np.nan)
        for tr, te in sp[sc]: p[te] = C.gbm().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        tm = np.isin(site, tests)
        res['openDD'][f'{fs}|{sc}|pooled'] = dict(auc=round(C.wauc(p[tm], y[tm], np.ones(tm.sum())), 3))
        for s_ in tests:
            m = (site == s_) & ~np.isnan(p)
            res['openDD'][f'{fs}|{sc}|{s_}'] = dict(n=int(m.sum()), n_cross=int(y[m].sum()), auc=round(C.wauc(p[m], y[m], np.ones(m.sum())), 3), ci=boot(p[m], y[m], cyc[m]))
    pv = C.gbm().fit(X, y).predict_proba(np.array([FSV[fs](r) for r in V]))[:, 1]
    res['varieD'][f'{fs}|pooled'] = dict(n=len(V), auc=round(C.wauc(pv, yv, np.ones(len(yv))), 3))
    for s_ in ['Lanaken', 'HerkDeStad']:
        m = sv == s_
        res['varieD'][f'{fs}|{s_}'] = dict(n=int(m.sum()), n_cross=int(yv[m].sum()), auc=round(C.wauc(pv[m], yv[m], np.ones(m.sum())), 3), ci=boot(pv[m], yv[m], cv[m]))
json.dump(res, open(os.path.join(outdir, f'p_site_d{d}.json'), 'w'), indent=1)
print(json.dumps({k: v['auc'] for k, v in res['openDD'].items()}), json.dumps({k: v['auc'] for k, v in res['varieD'].items()}))

"""Post-hoc (review round 4, 2026-12-03): varieD pooled AUC without Dilsen-Stokkem (47 crossing / 2 non-crossing events),
gradient boosting trained on all openDD events, K+R and K+R'. Aggregates only.
Usage: p_r4_varied.py <s_common dir> <odd root> <odd ana> <odd cache> <varieD s1 cache> <out json>"""
import sys, os, json, glob, pickle
import numpy as np
sys.path.insert(0, sys.argv[1]); import s_common as C
odd_root, odd_ana, odd_cache, vcache, outj = sys.argv[2:7]
G = json.load(open(os.path.join(odd_ana, 'out', 'k1_1_geometry.json'))); RO = {k: v['ring_radius_median'] for k, v in G.items()}
RV = {'20220524_VM_Lanaken_DM': 12.5, '20220524_NM_Lanaken_DJIairPolice': 12.5, 'HED Stevoortweg': 10.7, 'Dilsen-Stokkem_NM': 23.5, 'Dilsen-Stokkem_VM_DMcombined_part1': 22.0}
def rv(fn): return [v for k, v in RV.items() if fn.startswith(k)][0]
data, _ = C.load(odd_root, odd_ana, odd_cache)
vrows = [r for f in sorted(glob.glob(os.path.join(vcache, 's1_*.pkl'))) for r in pickle.load(open(f, 'rb'))['rows']]
FSO = {'KR': lambda r: r['K'] + r['R'], 'KRp': lambda r: r['K'] + r['R'][:2] + [r['R'][2] - RO[r['rdb']]]}
FSV = {'KR': lambda r: r['K'] + r['R'], 'KRp': lambda r: r['K'] + r['R'][:2] + [r['R'][2] - rv(r['file'])]}
rng = np.random.default_rng(20261204); res = {}
for d in [25, 20, 15]:
    O = C.rows(data, [d], 'orig'); yo = np.array([r['y'] for r in O])
    Vd = [r for r in vrows if r['d'] == d]; yv = np.array([r['y'] for r in Vd]); sv = np.array([r['rdb'] for r in Vd]); cv = np.array([r['cyc'] for r in Vd])
    m = sv != 'DilsenStokkem' if 'DilsenStokkem' in set(sv) else np.array(['ilsen' not in s for s in sv])
    u, inv = np.unique(cv[m], return_inverse=True); W = np.stack([np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))[inv] for _ in range(2000)]).astype(float)
    o = dict(sites=sorted(set(sv)), n_all=len(yv), n_without_DS=int(m.sum()))
    for fs in FSO:
        p = C.gbm().fit(np.array([FSO[fs](r) for r in O]), yo).predict_proba(np.array([FSV[fs](r) for r in Vd]))[:, 1]
        a_all = C.wauc(p, yv, np.ones(len(yv))); a = C.wauc(p[m], yv[m], np.ones(m.sum()))
        bs = [C.wauc(p[m], yv[m], w) for w in W]
        o[fs] = dict(auc_all=round(a_all, 3), auc_without_DS=round(a, 3), ci=[round(float(q), 3) for q in np.quantile(bs, [.025, .975])])
    res[str(d)] = o
json.dump(res, open(outj, 'w'), indent=1); print(json.dumps(res))

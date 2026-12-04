"""Post-hoc (2026-12-02 review M2): S2 recall-99 % operating point on varieD with the corrected feature sets
K+R' (r - R) and K+M without h_w. Same procedure as the S2 block of p_diag_varied.py: threshold from grouped 5-fold
out-of-fold predictions on all openDD events, model trained on all openDD events, applied to varieD. Aggregates only.
Usage: s2_varied_posthoc.py <s_common dir> <openDD root> <openDD ana> <openDD cache> <varieD cache dir> <out dir>"""
import sys, os, json, glob, pickle
import numpy as np
from sklearn.model_selection import GroupKFold
sys.path.insert(0, sys.argv[1]); import s_common as C
odd_root, odd_ana, odd_cache, vcache, outdir = sys.argv[2:7]
G = json.load(open(os.path.join(odd_ana, 'out', 'k1_1_geometry.json'))); RO = {k: v['ring_radius_median'] for k, v in G.items()}
RV = {'20220524_VM_Lanaken_DM': 12.5, '20220524_NM_Lanaken_DJIairPolice': 12.5, 'HED Stevoortweg': 10.7, 'Dilsen-Stokkem_NM': 23.5, 'Dilsen-Stokkem_VM_DMcombined_part1': 22.0}
def rv(fn): return [v for k, v in RV.items() if fn.startswith(k)][0]
FSO = {'KRp': lambda r: r['K'] + r['R'][:2] + [r['R'][2] - RO[r['rdb']]], 'KMnh': lambda r: r['K'] + r['M'][:5]}
FSV = {'KRp': lambda r: r['K'] + r['R'][:2] + [r['R'][2] - rv(r['file'])], 'KMnh': lambda r: r['K'] + r['M'][:5]}
data, _ = C.load(odd_root, odd_ana, odd_cache)
vrows = [r for f in sorted(glob.glob(os.path.join(vcache, 's1_*.pkl'))) for r in pickle.load(open(f, 'rb'))['rows']]
rng = np.random.default_rng(20261202); NB = 2000; res = {}
for d in [25, 20, 15]:
    O = C.rows(data, [d], 'orig'); yo, so, go, co, tests = C.arrays(O)
    Vd = [r for r in vrows if r['d'] == d]; yv = np.array([r['y'] for r in Vd]); sv = np.array([r['rdb'] for r in Vd]); cv = np.array([r['cyc'] for r in Vd])
    res[d] = {}
    for fs in FSO:
        idx = np.array([i for i, r in enumerate(Vd) if fs != 'KMnh' or r['M'] is not None])
        Xo = np.array([FSO[fs](r) for r in O]); oof = np.full(len(yo), np.nan)
        for tr, te in GroupKFold(5).split(Xo, yo, go): oof[te] = C.gbm().fit(Xo[tr], yo[tr]).predict_proba(Xo[te])[:, 1]
        pc = np.sort(oof[yo == 1]); th = float(pc[int(np.floor(0.01 * len(pc)))])
        p = C.gbm().fit(Xo, yo).predict_proba(np.array([FSV[fs](Vd[i]) for i in idx]))[:, 1]
        f = (p >= th).astype(float); yy = yv[idx]; cc = cv[idx]; ss = sv[idx]
        u, inv = np.unique(cc, return_inverse=True); W = np.stack([np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))[inv] for _ in range(NB)]).astype(float)
        brec = (W * (f * yy)).sum(1) / (W * yy).sum(1); bfpr = (W * (f * (1 - yy))).sum(1) / (W * (1 - yy)).sum(1)
        res[d][fs] = dict(threshold=round(th, 4), n=int(len(idx)), recall=round(float(f[yy == 1].mean()), 3), recall_ci=[round(float(q), 3) for q in np.quantile(brec, [.025, .975])],
                          fpr=round(float(f[yy == 0].mean()), 3), fpr_ci=[round(float(q), 3) for q in np.quantile(bfpr, [.025, .975])],
                          per_site={s_: dict(recall=round(float(f[(ss == s_) & (yy == 1)].mean()), 3), fpr=round(float(f[(ss == s_) & (yy == 0)].mean()), 3)) for s_ in ['Lanaken', 'HerkDeStad']})
    print(d, json.dumps(res[d]))
json.dump(res, open(os.path.join(outdir, 's2_varied_posthoc.json'), 'w'), indent=1)

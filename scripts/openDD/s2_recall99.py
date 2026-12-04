"""S2 (supplement 2026-11-30): operating point with crossing recall >= 0.99, openDD.
Threshold chosen inside each training fold from grouped 5-fold out-of-fold predictions on the
training set (largest threshold with training recall >= 0.99); then the model is refit on the
whole training fold and applied to the test fold. Reports test recall, false-positive rate (share
of non-crossers flagged) and share flagged, with a cyclist-clustered bootstrap (2,000). Aggregates only."""
import sys, os, json
import numpy as np
from sklearn.model_selection import GroupKFold
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s_common as C
root, ana, cache = sys.argv[1], sys.argv[2], sys.argv[3]
DS = [int(a) for a in sys.argv[4].split(',')] if len(sys.argv) > 4 else [25, 20, 15]
FSETS = sys.argv[5].split(',') if len(sys.argv) > 5 else ['KR', 'KM']   # post-hoc rerun (2026-12-02 review): KRp,KMnh
out = os.path.join(ana, 'out_vehits'); os.makedirs(out, exist_ok=True)
ALLFS = {**C.FS, **C.fs_posthoc(ana)}
data, dev = C.load(root, ana, cache); rng = np.random.default_rng(20261130); NB = 2000
def thr99(p, y):
    pc = np.sort(p[y == 1]); k = int(np.floor(0.01 * len(pc)))
    return float(pc[k])           # flag p >= thr keeps >= 99 % of training crossers
res = dict(deviations=dev, per_d={})
for d in DS:
    R_ = C.rows(data, [d], 'orig'); y, site, grp, cyc, tests = C.arrays(R_); tmask = np.isin(site, tests); SP = C.splits(y, site, grp, tests)
    ucyc, cinv = np.unique(cyc, return_inverse=True)
    BW = np.stack([np.bincount(rng.integers(0, len(ucyc), len(ucyc)), minlength=len(ucyc))[cinv] for _ in range(NB)]).astype(float)
    od = {}
    for fs in FSETS:
        X = np.array([ALLFS[fs](r) for r in R_])
        for sc, sp in SP.items():
            flag = np.full(len(y), np.nan); thr_list = []
            for tr, te in sp:
                oof = np.full(len(tr), np.nan)
                for itr, ite in GroupKFold(5).split(tr, y[tr], grp[tr]):
                    oof[ite] = C.gbm().fit(X[tr][itr], y[tr][itr]).predict_proba(X[tr][ite])[:, 1]
                th = thr99(oof, y[tr]); thr_list.append(round(th, 4))
                flag[te] = (C.gbm().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1] >= th).astype(float)
            m = tmask & ~np.isnan(flag); f = flag[m]; yy = y[m]; W = BW[:, m]
            rec = float(f[yy == 1].mean()); fpr = float(f[yy == 0].mean()); share = float(f.mean())
            brec = (W * (f * yy)).sum(1) / (W * yy).sum(1); bfpr = (W * (f * (1 - yy))).sum(1) / (W * (1 - yy)).sum(1)
            persite = {t: dict(recall=round(float(flag[(site == t) & (y == 1)].mean()), 3), fpr=round(float(flag[(site == t) & (y == 0)].mean()), 3)) for t in tests}
            od[f'{fs}|gbm|{sc}'] = dict(n=int(m.sum()), recall=round(rec, 3), recall_ci=[round(float(q), 3) for q in np.quantile(brec, [.025, .975])],
                                        fpr=round(fpr, 3), fpr_ci=[round(float(q), 3) for q in np.quantile(bfpr, [.025, .975])],
                                        share_flagged=round(share, 3), thresholds=thr_list, per_site=persite)
            print(d, fs, sc, json.dumps({k: od[f'{fs}|gbm|{sc}'][k] for k in ['n', 'recall', 'recall_ci', 'fpr', 'fpr_ci', 'share_flagged']}), flush=True)
    res['per_d'][d] = od
json.dump(res, open(os.path.join(out, 's2_recall99_' + ('' if FSETS == ['KR', 'KM'] else '_'.join(FSETS) + '_') + 'd' + '_'.join(map(str, DS)) + '.json'), 'w'), indent=1)

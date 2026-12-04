"""Post-hoc (review round 4, 2026-12-03): held-out predictions per event and distance, saved to a LOCAL work folder
only. GBM (s_common.gbm) with K, K+R' (KRp), K+M-h_w (KMnh) and the union K+R'+M-h_w (KRpM), within-site GroupKFold(5)
by recording and LORO, same folds and test sites as v1; GRU = mean of the three seeds from p_seq.py.
Usage: p_r4_pred.py <s_common dir> <root> <ana> <cache> <seq workdir> <out workdir>"""
import sys, os, json
import numpy as np
sys.path.insert(0, sys.argv[1]); import s_common as C
root, ana, cache, seqw, work = sys.argv[2:7]
data, _ = C.load(root, ana, cache); FSP = C.fs_posthoc(ana)
FS = {'K': lambda r: r['K'], 'KRp': FSP['KRp'], 'KMnh': FSP['KMnh'], 'KRpM': lambda r: FSP['KRp'](r) + r['M'][:5]}
for d in [25, 20, 15, 12, 10]:
    R_ = C.rows(data, [d], 'orig'); y, site, grp, cyc, tests = C.arrays(R_); sp = C.splits(y, site, grp, tests)
    cw = np.array([r['cw'] for r in R_]); T = np.array([r['T'] for r in R_]); key = np.array([f"{r['cyc']}|{r['cw']}" for r in R_])
    assert len(np.unique(key)) == len(key), 'event key not unique'
    out = dict(y=y, site=site, grp=grp, cyc=cyc, cw=cw, T=T, key=key, tests=np.array(tests))
    for nm, f in FS.items():
        X = np.array([f(r) for r in R_])
        for sc in ['within', 'loro']:
            p = np.full(len(y), np.nan)
            for tr, te in sp[sc]: p[te] = C.gbm().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
            out[f'GBM_{nm}|{sc}'] = p
    for sc in ['within', 'loro']:
        out[f'GRU|{sc}'] = np.mean([np.load(os.path.join(seqw, f'seq_d{d}_{sc}_s{s}.npy')) for s in range(3)], 0)
    # crosswalk crossing-rate baseline (within-site folds): training crossing rate of the event's crosswalk
    p = np.full(len(y), np.nan)
    for tr, te in sp['within']:
        rate = {c: y[tr][cw[tr] == c].mean() for c in np.unique(cw[tr])}
        p[te] = [rate.get(c, y[tr].mean()) for c in cw[te]]
    out['CWrate|within'] = p
    np.savez(os.path.join(work, f'pred_d{d}.npz'), **out)
    tm = np.isin(site, tests)
    print(d, len(y), int(tm.sum()), {k: round(C.wauc(v[tm], y[tm], np.ones(tm.sum())), 3) for k, v in out.items() if '|' in k}, flush=True)

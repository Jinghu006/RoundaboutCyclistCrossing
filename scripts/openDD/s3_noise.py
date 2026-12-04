"""S3 (supplement 2026-11-30): sensitivity to position noise and latency, openDD.
Kinematics recomputed causally from positions ('recomp' baseline). Noise sigma (m) on x, y per
frame, in training and test data; latency delta (s): features taken delta before the trigger.
Gradient-boosted trees, K+R and K+M, within-site (GroupKFold 5) and leave-one-roundabout-out.
Usage: s3_noise.py root ana cache tag sigma delta seeds dists. Aggregates only."""
import sys, os, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s_common as C
root, ana, cache, tag = sys.argv[1:5]; sigma = float(sys.argv[5]); delta = float(sys.argv[6])
seeds = [int(s) for s in sys.argv[7].split(',')]; DS = [int(a) for a in sys.argv[8].split(',')]
FSETS = sys.argv[9].split(',') if len(sys.argv) > 9 else ['KR', 'KM']   # post-hoc rerun (2026-12-02 review): KRp,KMnh
out = os.path.join(ana, 'out_vehits'); data, dev = C.load(root, ana, cache); ALLFS = {**C.FS, **C.fs_posthoc(ana)}
res = dict(tag=tag, sigma=sigma, delta=delta, seeds=seeds, per_seed={})
for sd in seeds:
    R_all = C.rows(data, DS, 'recomp', sigma, delta, seed=1000 + sd); rs = {}
    for d in DS:
        R_ = [r for r in R_all if r['d'] == d]; y, site, grp, cyc, tests = C.arrays(R_); tmask = np.isin(site, tests); SP = C.splits(y, site, grp, tests)
        for fs in FSETS:
            X = np.array([ALLFS[fs](r) for r in R_])
            for sc, sp in SP.items():
                p = np.full(len(y), np.nan)
                for tr, te in sp: p[te] = C.gbm().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
                m = tmask & ~np.isnan(p); cs, ca = C.conf_metrics(p[m], y[m])
                rs[f'{d}|{fs}|{sc}'] = dict(n=int(m.sum()), auc=round(C.wauc(p[m], y[m], np.ones(m.sum())), 3), conf_share=round(cs, 3), conf_acc=None if ca is None else round(ca, 3))
    res['per_seed'][sd] = rs
    print(tag, sd, json.dumps({k: v['auc'] for k, v in rs.items()}), flush=True)
json.dump(res, open(os.path.join(out, f's3_noise_{tag}.json'), 'w'), indent=1)

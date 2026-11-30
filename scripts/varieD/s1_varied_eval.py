"""S1 (supplement 2026-11-30), step 2: train on all openDD events (v1 features, provider speed and acceleration),
test on varieD events from s1_varied_events.py. Criteria E1-E3 and the time budget as fixed in the supplement.
Bootstrap: 2,000 cyclist-clustered resamples; openDD and varieD resampled independently for E1. Aggregates only."""
import sys, os, json, glob, pickle
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
sys.path.insert(0, sys.argv[1]); import s_common as C
odd_root, odd_ana, odd_cache, vcache, outdir = sys.argv[2:7]
data, _ = C.load(odd_root, odd_ana, odd_cache)
V = [pickle.load(open(f, 'rb')) for f in sorted(glob.glob(os.path.join(vcache, 's1_*.pkl')))]
vrows = [r for v in V for r in v['rows']]; v15 = np.array([s for v in V for s in v['v15']])
MD = {'gbm': C.gbm, 'logit': lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=4000))}
NB = 2000; rng = np.random.default_rng(20261201)
def bw(cyc):
    u, inv = np.unique(cyc, return_inverse=True)
    return np.stack([np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))[inv] for _ in range(NB)]).astype(float)
def summ(p, y, W):
    a = C.wauc(p, y, np.ones(len(y))); bs = np.array([C.wauc(p, y, W[b]) for b in range(NB)]); cs, ca = C.conf_metrics(p, y)
    return dict(n=int(len(y)), n_cross=int(y.sum()), auc=round(a, 3), ci=[round(float(q), 3) for q in np.quantile(bs, [.025, .975])],
                brier=round(float(np.mean((p - y) ** 2)), 3), conf_share=round(cs, 3), conf_acc=None if ca is None else round(ca, 3)), bs
res = dict(n_events_rows=len(vrows), per_d={}, budget={})
for d in [25, 20, 15, 12, 10]:
    O = C.rows(data, [d], 'orig'); yo, site_o, grp_o, cyc_o, tests = C.arrays(O); tm = np.isin(site_o, tests)
    Vd = [r for r in vrows if r['d'] == d]; yv = np.array([r['y'] for r in Vd]); sv = np.array([r['rdb'] for r in Vd]); cv = np.array([r['cyc'] for r in Vd])
    kmm = np.array([r['M'] is not None for r in Vd]); Wv = bw(cv); Wo = bw(cyc_o[tm])
    od = dict(n=len(Vd), n_cross=int(yv.sum()), per_site_n={s: [int(((sv == s) & (yv == 1)).sum()), int(((sv == s) & (yv == 0)).sum())] for s in np.unique(sv)},
              km_available=int(kmm.sum()), metrics={}, contrasts={})
    BS = {}; _kr_sub = {}
    for fs in ['K', 'KR', 'KM']:
        Xo = np.array([C.FS[fs](r) for r in O])
        mask = kmm if fs == 'KM' else np.ones(len(Vd), bool)
        Xv = np.array([C.FS[fs](r) for r, m in zip(Vd, mask) if m])
        for mn, mk in MD.items():
            p = mk().fit(Xo, yo).predict_proba(Xv)[:, 1]; pf = np.full(len(Vd), np.nan); pf[mask] = p
            for scope, sm in [('pooled', mask), ('Lanaken', mask & (sv == 'Lanaken')), ('HerkDeStad', mask & (sv == 'HerkDeStad'))]:
                st, bs = summ(pf[sm], yv[sm], Wv[:, sm]); od['metrics'][f'{fs}|{mn}|{scope}'] = st; BS[(fs, mn, scope)] = bs
            if fs == 'KR':   # same events as K+M for the paired E2 contrast
                st, bs = summ(pf[kmm], yv[kmm], Wv[:, kmm]); od['metrics'][f'KR|{mn}|pooled_KMsubset'] = st; BS[('KR', mn, 'pooled_KMsubset')] = bs
                for scope in ['Lanaken', 'HerkDeStad']:
                    sm = kmm & (sv == scope); st, bs = summ(pf[sm], yv[sm], Wv[:, sm]); BS[('KR', mn, scope + '_KMsubset')] = bs; _kr_sub[(mn, scope)] = (pf[sm], yv[sm], np.ones(sm.sum()))
        if fs == 'KR':   # openDD within-site reference (v1 scheme), resampled independently
            for mn, mk in MD.items():
                p = np.full(len(yo), np.nan)
                for tr, te in C.splits(yo, site_o, grp_o, tests)['within']: p[te] = mk().fit(Xo[tr], yo[tr]).predict_proba(Xo[te])[:, 1]
                st, bs = summ(p[tm], yo[tm], Wo); od['metrics'][f'KR|{mn}|openDD_within'] = st; BS[('KR', mn, 'openDD_within')] = bs
    for mn in MD:
        for scope in ['pooled', 'Lanaken', 'HerkDeStad']:
            dd = BS[('KR', mn, 'openDD_within')] - BS[('KR', mn, scope)]
            od['contrasts'][f'E1_{mn}_openDDwithin_minus_{scope}'] = dict(diff=round(od['metrics'][f'KR|{mn}|openDD_within']['auc'] - od['metrics'][f'KR|{mn}|{scope}']['auc'], 3),
                                                                        ci=[round(float(q), 3) for q in np.quantile(dd, [.025, .975])])
        for scope, ref in [('pooled', 'pooled_KMsubset'), ('Lanaken', 'Lanaken_KMsubset'), ('HerkDeStad', 'HerkDeStad_KMsubset')]:
            dd = BS[('KM', mn, scope)] - BS[('KR', mn, ref)]
            pt = od['metrics'][f'KM|{mn}|{scope}']['auc'] - (od['metrics'][f'KR|{mn}|pooled_KMsubset']['auc'] if scope == 'pooled' else float(C.wauc(*_kr_sub[(mn, scope)])))
            od['contrasts'][f'E2_{mn}_KM_minus_KR_{scope}'] = dict(diff=round(pt, 3), ci=[round(float(q), 3) for q in np.quantile(dd, [.025, .975])])
    res['per_d'][d] = od
    print(d, json.dumps({k: v['auc'] for k, v in od['metrics'].items() if '|gbm|' in k}), json.dumps({k: v for k, v in od['contrasts'].items() if 'gbm' in k}), flush=True)
# time budget (S1.5)
TR, BB = [0.5, 1.0], [2.0, 3.0]
b = dict(vehicles=int(len(v15)), v15_q05_50_95=[round(float(x), 2) for x in np.quantile(v15, [.05, .5, .95])], T_req={}, T_avail={}, share_pairs_short={})
for d in [20, 15, 12]:
    ta = np.array([r['T'] for r in vrows if r['d'] == d and r['y'] == 1]); b['T_avail'][str(d)] = dict(n=int(len(ta)), q05_50_95=[round(float(x), 2) for x in np.quantile(ta, [.05, .5, .95])])
for tr in TR:
    for bb in BB:
        Tr = np.sort(tr + v15 / (2 * bb)); key = f't_r={tr},b={bb}'; b['T_req'][key] = [round(float(x), 2) for x in np.quantile(Tr, [.05, .5, .95])]
        for d in [20, 15, 12]:
            ta = np.array([r['T'] for r in vrows if r['d'] == d and r['y'] == 1])
            b['share_pairs_short'][f'{key}|d={d}'] = round(float(1 - np.mean(np.searchsorted(Tr, ta, side='right') / len(Tr))), 3)
res['budget'] = b; print(json.dumps(b))
json.dump(res, open(os.path.join(outdir, 's1_varied_eval.json'), 'w'), indent=1)

"""varieD part of VEHITS2027_posthoc_diagnostics_2026-12-01.md: P6 (E1/E2 with K+R using r - R and K+M without hw; post-hoc),
plus the two supplement items that had not been run: S2 recall-99 % operating point on varieD and the per-site time budget (S1.5).
Ring radii per file as found by s1_varied_events.py / the census (Lanaken 12.5 m, Herk-de-Stad 10.7 m, Dilsen-Stokkem 23.5 / 22.0 m).
Aggregates only."""
import sys, os, json, glob, pickle
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold
sys.path.insert(0, sys.argv[1]); import s_common as C
odd_root, odd_ana, odd_cache, vcache, outdir = sys.argv[2:7]
G = json.load(open(os.path.join(odd_ana, 'out', 'k1_1_geometry.json'))); RO = {k: v['ring_radius_median'] for k, v in G.items()}
RV = {'20220524_VM_Lanaken_DM': 12.5, '20220524_NM_Lanaken_DJIairPolice': 12.5, 'HED Stevoortweg': 10.7, 'Dilsen-Stokkem_NM': 23.5, 'Dilsen-Stokkem_VM_DMcombined_part1': 22.0}
def rv(fn): return [v for k, v in RV.items() if fn.startswith(k)][0]
data, _ = C.load(odd_root, odd_ana, odd_cache)
V = [pickle.load(open(f, 'rb')) for f in sorted(glob.glob(os.path.join(vcache, 's1_*.pkl')))]
vrows = [r for v in V for r in v['rows']]
FSO = {'KR': lambda r: r['K'] + r['R'], 'KRp': lambda r: r['K'] + r['R'][:2] + [r['R'][2] - RO[r['rdb']]], 'KM': lambda r: r['K'] + r['M'], 'KMnh': lambda r: r['K'] + r['M'][:5]}
FSV = {'KR': lambda r: r['K'] + r['R'], 'KRp': lambda r: r['K'] + r['R'][:2] + [r['R'][2] - rv(r['file'])], 'KM': lambda r: r['K'] + r['M'], 'KMnh': lambda r: r['K'] + r['M'][:5]}
MD = {'gbm': C.gbm, 'logit': lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=4000))}
NB = 2000; rng = np.random.default_rng(20261202); res = dict(per_d={}, s2={}, budget_per_site={})
for d in [25, 20, 15, 12, 10]:
    O = C.rows(data, [d], 'orig'); yo, so, go, co, tests = C.arrays(O); tm = np.isin(so, tests)
    Vd = [r for r in vrows if r['d'] == d]; yv = np.array([r['y'] for r in Vd]); sv = np.array([r['rdb'] for r in Vd]); cv = np.array([r['cyc'] for r in Vd])
    kmm = np.array([r['M'] is not None for r in Vd])
    u, inv = np.unique(cv, return_inverse=True); W = np.stack([np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))[inv] for _ in range(NB)]).astype(float)
    uo, invo = np.unique(co[tm], return_inverse=True); Wo = np.stack([np.bincount(rng.integers(0, len(uo), len(uo)), minlength=len(uo))[invo] for _ in range(NB)]).astype(float)
    P, st, BS, con = {}, {}, {}, {}
    for fs in FSO:
        Xo = np.array([FSO[fs](r) for r in O]); need_m = fs in ('KM', 'KMnh')
        for mn, mk in MD.items():
            p = np.full(len(Vd), np.nan); idx = np.flatnonzero(kmm) if need_m else np.arange(len(Vd))
            p[idx] = mk().fit(Xo, yo).predict_proba(np.array([FSV[fs](Vd[i]) for i in idx]))[:, 1]; P[(fs, mn)] = p
            for scope, sm in [('pooled_KMsubset', kmm), ('Lanaken_KMsubset', kmm & (sv == 'Lanaken')), ('HerkDeStad_KMsubset', kmm & (sv == 'HerkDeStad')), ('pooled_all', ~np.isnan(p))]:
                m = sm & ~np.isnan(p)
                if m.sum() == 0: continue
                a = C.wauc(p[m], yv[m], np.ones(m.sum())); bs = np.array([C.wauc(p[m], yv[m], W[b][m]) for b in range(NB)]); cs, ca = C.conf_metrics(p[m], yv[m])
                k = f'{fs}|{mn}|{scope}'; BS[k] = bs
                st[k] = dict(n=int(m.sum()), auc=round(a, 3), ci=[round(float(q), 3) for q in np.quantile(bs, [.025, .975])], conf_share=round(cs, 3), conf_acc=None if ca is None else round(ca, 3),
                             decision_usable=bool(cs >= 0.5 and ca is not None and ca >= 0.95))
            if fs in ('KR', 'KRp'):   # openDD within-site reference for E1
                pw = np.full(len(yo), np.nan)
                for tr, te in C.splits(yo, so, go, tests)['within']: pw[te] = mk().fit(Xo[tr], yo[tr]).predict_proba(Xo[te])[:, 1]
                a = C.wauc(pw[tm], yo[tm], np.ones(tm.sum())); bs = np.array([C.wauc(pw[tm], yo[tm], Wo[b]) for b in range(NB)])
                k = f'{fs}|{mn}|openDD_within'; BS[k] = bs; st[k] = dict(n=int(tm.sum()), auc=round(a, 3), ci=[round(float(q), 3) for q in np.quantile(bs, [.025, .975])])
    def diff(a, b, name):
        dd = BS[a] - BS[b]; con[name] = dict(diff=round(st[a]['auc'] - st[b]['auc'], 3), ci=[round(float(q), 3) for q in np.quantile(dd, [.025, .975])])
    for mn in MD:
        diff(f'KRp|{mn}|openDD_within', f'KRp|{mn}|pooled_all', f'E1_KRp_{mn}_openDDwithin_minus_varieD_pooled')
        for sc in ['pooled_KMsubset', 'Lanaken_KMsubset', 'HerkDeStad_KMsubset']:
            diff(f'KM|{mn}|{sc}', f'KR|{mn}|{sc}', f'E2_orig_KM_minus_KR_{mn}_{sc}')
            diff(f'KM|{mn}|{sc}', f'KRp|{mn}|{sc}', f'P6_KM_minus_KRp_{mn}_{sc}')
            diff(f'KMnh|{mn}|{sc}', f'KRp|{mn}|{sc}', f'P6_KMnh_minus_KRp_{mn}_{sc}')
    # S2 on varieD (supplement): threshold from openDD training data only
    s2 = {}
    if d in (25, 20, 15):
        for fs in ['KR', 'KM']:
            Xo = np.array([FSO[fs](r) for r in O]); oof = np.full(len(yo), np.nan)
            for tr, te in GroupKFold(5).split(Xo, yo, go): oof[te] = C.gbm().fit(Xo[tr], yo[tr]).predict_proba(Xo[te])[:, 1]
            pc = np.sort(oof[yo == 1]); th = float(pc[int(np.floor(0.01 * len(pc)))])
            p = P[(fs, 'gbm')]; m = ~np.isnan(p); f = (p[m] >= th).astype(float); yy = yv[m]; Wm = W[:, m]
            brec = (Wm * (f * yy)).sum(1) / (Wm * yy).sum(1); bfpr = (Wm * (f * (1 - yy))).sum(1) / (Wm * (1 - yy)).sum(1)
            persite = {s_: dict(recall=round(float(f[(sv[m] == s_) & (yy == 1)].mean()), 3), fpr=round(float(f[(sv[m] == s_) & (yy == 0)].mean()), 3)) for s_ in ['Lanaken', 'HerkDeStad']}
            s2[fs] = dict(threshold=round(th, 4), n=int(m.sum()), recall=round(float(f[yy == 1].mean()), 3), recall_ci=[round(float(q), 3) for q in np.quantile(brec, [.025, .975])],
                          fpr=round(float(f[yy == 0].mean()), 3), fpr_ci=[round(float(q), 3) for q in np.quantile(bfpr, [.025, .975])], per_site=persite)
        res['s2'][d] = s2
    res['per_d'][d] = dict(metrics=st, contrasts=con)
    print(d, json.dumps({k: v for k, v in con.items() if 'gbm' in k and ('pooled' in k)}), json.dumps(s2), flush=True)
# S1.5 per-site time budget
for site in ['Lanaken', 'HerkDeStad', 'Dilsen']:
    v15 = np.array([s for v in V if v['rows'] and v['rows'][0]['rdb'] == site for s in v['v15']] +
                   [s for v in V if not v['rows'] and False for s in v['v15']])
    o = dict(vehicles=int(len(v15)), share_pairs_short={}, T_avail={})
    if len(v15):
        o['v15_q05_50_95'] = [round(float(x), 2) for x in np.quantile(v15, [.05, .5, .95])]
        for d in [20, 15, 12]:
            ta = np.array([r['T'] for r in vrows if r['d'] == d and r['y'] == 1 and r['rdb'] == site]); o['T_avail'][str(d)] = dict(n=int(len(ta)), median=round(float(np.median(ta)), 2) if len(ta) else None)
            for tr in [0.5, 1.0]:
                for b in [2.0, 3.0]:
                    Tr = np.sort(tr + v15 / (2 * b))
                    if len(ta): o['share_pairs_short'][f't_r={tr},b={b}|d={d}'] = round(float(1 - np.mean(np.searchsorted(Tr, ta, side='right') / len(Tr))), 3)
    res['budget_per_site'][site] = o; print(site, json.dumps(o))
json.dump(res, open(os.path.join(outdir, 'p_diag_varied.json'), 'w'), indent=1)

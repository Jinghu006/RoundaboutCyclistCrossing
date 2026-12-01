"""Post-hoc diagnostics P1-P5 (VEHITS2027_posthoc_diagnostics_2026-12-01.md), openDD. Descriptive only, no new thresholds.
P1 K+M without hw (constant per crosswalk); P2 K+R with r - R; P3 C3a on the same test pool (rdb3-6); P4 decision-usable
distance within site (provider and recomputed kinematics); P5 time budget without crosswalks that have no exiting vehicles.
Usage: p_diag_opendd.py root ana cache pred <d> | budget. Aggregates only (openDD CC BY-ND)."""
import sys, os, json, glob
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import s_common as C
root, ana, cache, what = sys.argv[1:5]; out = os.path.join(ana, 'out_vehits')
G = json.load(open(os.path.join(ana, 'out', 'k1_1_geometry.json')))
if what == 'pred':
    d = int(sys.argv[5]); data, _ = C.load(root, ana, cache); rng = np.random.default_rng(20261201 + d); NB = 2000
    Rr = {k: v['ring_radius_median'] for k, v in G.items()}
    FS = {'KR': lambda r: r['K'] + r['R'], 'KRp': lambda r: r['K'] + r['R'][:2] + [r['R'][2] - Rr[r['rdb']]],
          'KM': lambda r: r['K'] + r['M'], 'KMnh': lambda r: r['K'] + r['M'][:5]}
    MD = {'gbm': C.gbm, 'logit': lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=4000))}
    res = {}
    for mode in ['orig', 'recomp']:
        R_ = C.rows(data, [d], mode); y, site, grp, cyc, tests = C.arrays(R_); tm = np.isin(site, tests); nr1 = [t for t in tests if t != 'rdb1']; m4 = np.isin(site, nr1)
        sp = C.splits(y, site, grp, tests)
        sp['loro_no_rdb1'] = [(np.flatnonzero((site != t) & (site != 'rdb1')), np.flatnonzero(site == t)) for t in nr1]
        i4 = np.flatnonzero(site != 'rdb1'); sp['within_no_rdb1'] = [(i4[a], i4[b]) for a, b in GroupKFold(5).split(i4, y[i4], grp[i4])]
        evm = {'within': tm, 'loro': tm, 'within@rdb3-6': m4, 'loro_no_rdb1': m4, 'within_no_rdb1': m4 & np.isin(site, nr1)}
        u, inv = np.unique(cyc, return_inverse=True)
        BW = np.stack([np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))[inv] for _ in range(NB)]).astype(float) if mode == 'orig' else None
        st, BS = {}, {}
        for fs, f in FS.items():
            X = np.array([f(r) for r in R_])
            for mn, mk in MD.items():
                if mode == 'recomp' and mn == 'logit': continue
                P = {}
                for sc, s_ in sp.items():
                    p = np.full(len(y), np.nan)
                    for tr, te in s_: p[te] = mk().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
                    P[sc] = p
                for ev, mask in evm.items():
                    p = P['within'] if ev == 'within@rdb3-6' else P[ev]; m = mask & ~np.isnan(p); cs, ca = C.conf_metrics(p[m], y[m])
                    a = C.wauc(p[m], y[m], np.ones(m.sum())); k = f'{fs}|{mn}|{ev}'
                    o = dict(n=int(m.sum()), auc=round(a, 3), conf_share=round(cs, 3), conf_acc=None if ca is None else round(ca, 3),
                             decision_usable=bool(cs >= 0.5 and ca is not None and ca >= 0.95))
                    if BW is not None:
                        bs = np.array([C.wauc(p[m], y[m], BW[b][m]) for b in range(NB)]); BS[k] = bs; o['ci'] = [round(float(q), 3) for q in np.quantile(bs, [.025, .975])]
                    st[k] = o
        con = {}
        if mode == 'orig':
            def diff(a, b, name):
                dd = BS[a] - BS[b]; con[name] = dict(diff=round(st[a]['auc'] - st[b]['auc'], 3), ci=[round(float(q), 3) for q in np.quantile(dd, [.025, .975])])
            for mn in MD:
                for fs in ['KR', 'KRp']: diff(f'{fs}|{mn}|within', f'{fs}|{mn}|loro', f'C1_{fs}_{mn}_within_minus_loro')
                diff(f'KM|{mn}|loro', f'KR|{mn}|loro', f'C2_{mn}_KM_minus_KR_loro'); diff(f'KMnh|{mn}|loro', f'KR|{mn}|loro', f'{mn}_KMnh_minus_KR_loro')
                diff(f'KMnh|{mn}|loro', f'KRp|{mn}|loro', f'{mn}_KMnh_minus_KRp_loro'); diff(f'KM|{mn}|loro', f'KRp|{mn}|loro', f'{mn}_KM_minus_KRp_loro')
                diff(f'KMnh|{mn}|within', f'KRp|{mn}|within', f'{mn}_KMnh_minus_KRp_within')
                for fs in ['KR', 'KRp']:
                    diff(f'{fs}|{mn}|within@rdb3-6', f'{fs}|{mn}|loro_no_rdb1', f'C3a_same_pool_{fs}_{mn}_within_train_all')
                    diff(f'{fs}|{mn}|within_no_rdb1', f'{fs}|{mn}|loro_no_rdb1', f'C3a_same_pool_{fs}_{mn}_within_train_no_rdb1')
        res[mode] = dict(n=int(len(y)), metrics=st, contrasts=con)
        print(d, mode, json.dumps({k: (v['auc'], v['decision_usable']) for k, v in st.items() if '|gbm|' in k and v['n'] > 0}), flush=True)
        if con: print(d, 'contrasts', json.dumps(con), flush=True)
    json.dump(res, open(os.path.join(out, f'p_diag_opendd_d{d}.json'), 'w'), indent=1)
else:   # P5 budget
    src = os.path.join(ana, 'out'); S = json.load(open(os.path.join(src, 'k1_3a_events_summary_rdball.json')))
    R = {}
    for f in glob.glob(os.path.join(out, 'v1_budget_dev_*.json')): R.update(json.load(open(f)))
    res = {}
    for label, drop_sites in [('all_sites', []), ('without_rdb6', ['rdb6'])]:
        allv, allta, dropped = [], {d: [] for d in [20, 15, 12]}, {}
        for rdb, o in sorted(R.items()):
            if rdb in drop_sites or not o['_v']: continue
            allv += o['_v']; zero = {int(k) for k, n in o['per_crosswalk_vehicles'].items() if n == 0}
            Rg = G[rdb]['ring_radius_median']; near = {int(k) for k, v in S[rdb]['centre_info'].items() if v['r'] <= Rg + 20}
            ev = np.load(os.path.join(src, f'k1_3a_events_{rdb}.npy'), allow_pickle=True); nd = 0
            for e in ev:
                if e['arm'] not in near or not e['cross']: continue
                if e['arm'] in zero: nd += 1; continue
                for d in allta:
                    hit = np.flatnonzero(e['d'] <= d)
                    if not len(hit) or hit[0] >= len(e['t']) - 1: continue
                    allta[d].append(float(e['t'][-1] - e['t'][hit[0]]))
            if zero: dropped[rdb] = dict(arms=sorted(zero), crossers_dropped=nd)
        v = np.array(allv); o = dict(dropped=dropped, vehicles=int(len(v)), T_avail={}, share_pairs_short={})
        for d in allta: o['T_avail'][str(d)] = dict(n=len(allta[d]), q05_50_95=[round(float(x), 2) for x in np.quantile(allta[d], [.05, .5, .95])])
        for tr in [0.5, 1.0]:
            for b in [2.0, 3.0]:
                Tr = np.sort(tr + v / (2 * b))
                for d in allta: o['share_pairs_short'][f't_r={tr},b={b}|d={d}'] = round(float(1 - np.mean(np.searchsorted(Tr, np.array(allta[d]), side='right') / len(Tr))), 3)
        res[label] = o; print(label, json.dumps(o))
    json.dump(res, open(os.path.join(out, 'p_diag_opendd_budget.json'), 'w'), indent=1)

"""Post-hoc sequence-model comparison (VEHITS2027_posthoc_sequence_model_2026-12-02.md; written before running).
GRU on the last 1.0 s (10 steps at 10 Hz) in the crosswalk frame: u, w~, du/dt, dw~/dt, speed, r - R. No h_w, no site id.
Same prediction points, labels, folds and test sites as v1; GBM K+R' recomputed as the paired reference.
Usage:
  p_seq.py <s_common dir> <root> <ana> <cache> <workdir> fit <d> <within|loro> <seed>   -> per-event predictions in <workdir> (local only)
  p_seq.py <s_common dir> <root> <ana> <cache> <workdir> eval <d>                       -> aggregates in <ana>/out_vehits/p_seq_d<d>.json"""
import sys, os, json
os.environ.setdefault('KERAS_BACKEND', 'jax')
import numpy as np
sys.path.insert(0, sys.argv[1]); import s_common as C
root, ana, cache, work, mode, d = sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6], int(sys.argv[7])
os.makedirs(work, exist_ok=True)
G = json.load(open(os.path.join(ana, 'out', 'k1_1_geometry.json'))); RO = {k: v['ring_radius_median'] for k, v in G.items()}
data, _ = C.load(root, ana, cache)
R_ = C.rows(data, [d], 'orig'); y, site, grp, cyc, tests = C.arrays(R_); sp = C.splits(y, site, grp, tests)

def sequences():
    S, lab = [], []
    for rdb, D in data.items():
        ctr, frame = D['ctr'], D['frame']; Rg = RO[rdb]
        for e in D['ev']:
            if e['arm'] not in frame: continue
            ck, th, nh, hw = frame[e['arm']]; t = e['t']
            hit = np.flatnonzero(e['d'] <= d)
            if not len(hit): continue
            i = int(hit[0])
            if e['cross'] and i >= len(t) - 1: continue
            tq = np.clip(t[i] - 0.1 * np.arange(9, -1, -1), t[0], t[i])
            x = np.interp(tq, t[:i + 1], e['x'][:i + 1]); yy = np.interp(tq, t[:i + 1], e['y'][:i + 1]); v = np.interp(tq, t[:i + 1], e['v'][:i + 1])
            q = np.stack([x - ck[0], yy - ck[1]], 1); u = q @ th; w = q @ nh; w = w * (1.0 if w[-1] >= 0 else -1.0)
            du = np.diff(u) / 0.1; dw = np.diff(w) / 0.1; du = np.r_[du[0], du]; dw = np.r_[dw[0], dw]
            rr = np.hypot(x - ctr[0], yy - ctr[1]) - Rg
            S.append(np.stack([u, w, du, dw, v, rr], 1)); lab.append(int(e['cross']))
    return np.array(S, dtype='float32'), np.array(lab)
X, ys = sequences()
assert len(ys) == len(y) and (ys == y).all(), 'sequence rows do not match v1 rows'

if mode == 'fit':
    scheme, seed = sys.argv[8], int(sys.argv[9])
    import keras
    p = np.full(len(y), np.nan)
    for k, (tr, te) in enumerate(sp[scheme]):
        keras.utils.set_random_seed(seed * 100 + k)
        norm = keras.layers.Normalization(axis=-1); norm.adapt(X[tr].reshape(-1, X.shape[2]))
        m = keras.Sequential([keras.Input((X.shape[1], X.shape[2])), norm, keras.layers.GRU(32), keras.layers.Dropout(0.2), keras.layers.Dense(1, activation='sigmoid')])
        m.compile(optimizer=keras.optimizers.Adam(1e-3), loss='binary_crossentropy')
        m.fit(X[tr], y[tr].astype('float32'), epochs=30, batch_size=64, verbose=0)
        p[te] = m.predict(X[te], verbose=0).ravel()
    np.save(os.path.join(work, f'seq_d{d}_{scheme}_s{seed}.npy'), p)
    tm = np.isin(site, tests); print(d, scheme, seed, 'AUC', round(C.wauc(p[tm], y[tm], np.ones(tm.sum())), 3), flush=True)
else:
    rng = np.random.default_rng(20261202 + d); NB = 2000; tm = np.isin(site, tests)
    u_, inv = np.unique(cyc[tm], return_inverse=True)
    W = np.stack([np.bincount(rng.integers(0, len(u_), len(u_)), minlength=len(u_))[inv] for _ in range(NB)]).astype(float)
    Xk = np.array([r['K'] + r['R'][:2] + [r['R'][2] - RO[r['rdb']]] for r in R_])
    P = {}
    for sc in ['within', 'loro']:
        P[('GRU', sc)] = np.mean([np.load(os.path.join(work, f'seq_d{d}_{sc}_s{s}.npy')) for s in range(3)], 0)
        pg = np.full(len(y), np.nan)
        for tr, te in sp[sc]: pg[te] = C.gbm().fit(Xk[tr], y[tr]).predict_proba(Xk[te])[:, 1]
        P[('GBM_KRp', sc)] = pg
    st, BS, con = {}, {}, {}
    for (mn, sc), p in P.items():
        pp, yy = p[tm], y[tm]; a = C.wauc(pp, yy, np.ones(len(yy))); bs = np.array([C.wauc(pp, yy, W[b]) for b in range(NB)]); cs, ca = C.conf_metrics(pp, yy)
        k = f'{mn}|{sc}'; BS[k] = bs
        st[k] = dict(n=int(tm.sum()), auc=round(a, 3), ci=[round(float(q), 3) for q in np.quantile(bs, [.025, .975])], conf_share=round(cs, 3),
                     conf_acc=None if ca is None else round(ca, 3), decision_usable=bool(cs >= 0.5 and ca is not None and ca >= 0.95),
                     per_seed_auc=[round(C.wauc(np.load(os.path.join(work, f'seq_d{d}_{sc}_s{s}.npy'))[tm], yy, np.ones(len(yy))), 3) for s in range(3)] if mn == 'GRU' else None)
    def diff(a, b, name):
        dd = BS[a] - BS[b]; con[name] = dict(diff=round(st[a]['auc'] - st[b]['auc'], 3), ci=[round(float(q), 3) for q in np.quantile(dd, [.025, .975])])
    diff('GRU|within', 'GRU|loro', 'gap_GRU'); diff('GBM_KRp|within', 'GBM_KRp|loro', 'gap_GBM_KRp')
    diff('GRU|within', 'GBM_KRp|within', 'GRU_minus_GBM_KRp_within'); diff('GRU|loro', 'GBM_KRp|loro', 'GRU_minus_GBM_KRp_loro')
    json.dump(dict(d=d, metrics=st, contrasts=con), open(os.path.join(ana, 'out_vehits', f'p_seq_d{d}.json'), 'w'), indent=1)
    print(d, json.dumps({k: (v['auc'], v['ci'], v['conf_share'], v['conf_acc'], v['decision_usable']) for k, v in st.items()}), json.dumps(con))

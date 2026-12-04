"""Post-hoc checks for review round 5 (2026-12-03), descriptive, aggregates only (out_vehits/p_r5_checks.json).
 a  whether GroupKFold(5) by recording assigns each recording to the same within-site fold at every distance
 b  LORO tail calibration at 12 m (p <= 0.1 and p >= 0.9): mean predicted vs observed, cyclist bootstrap of the difference
 c  paired LORO minus within differences in timely credit and non-crossing alerts (p >= 0.9), cyclist bootstrap
    over the full distance sequence; fitted predictions and vehicle pools held fixed
 d  timely credit with arrival offsets of -0.5 / +0.5 s for the two headline rows
Usage: p_r5_checks.py <s_common dir> <root> <ana> <cache> <workdir>"""
import sys, os, json
import numpy as np
sys.path.insert(0, sys.argv[1]); import s_common as C
root, ana, cache, work = sys.argv[2:6]
DS = [25, 20, 15, 12, 10]; rng = np.random.default_rng(20261205)
P = {d: dict(np.load(os.path.join(work, f'pred_d{d}.npz'), allow_pickle=True)) for d in DS}
res = {}
# a: fold assignment per recording group at each distance
fold = {}
for d in DS:
    q = P[d]; y, grp, site = q['y'], q['grp'], q['site']
    for k, (tr, te) in enumerate(C.splits(y, site, grp, list(q['tests']))['within']):
        for g in np.unique(grp[te]): fold.setdefault(g, {})[d] = k
chg = [g for g, f in fold.items() if len(set(f.values())) > 1]
res['a_within_fold_assignment'] = dict(recordings=len(fold), recordings_changing_fold=len(chg),
                                       events_at_25m_in_changing_recordings=int(np.isin(P[25]['grp'], chg).sum()))
# shared cohort and vehicle pools
VEH = {f[7:-5]: np.concatenate([np.array(v) for v in json.load(open(os.path.join(work, f))).values() if len(v)]) for f in os.listdir(work) if f.startswith('veh_cw_')}
PS = {s: np.sort(0.5 + v / 4.0) for s, v in VEH.items()}
def ok(ta, pool, dl=0.0): return np.searchsorted(pool, ta + dl, side='right') / len(pool)
c = P[25]; tests = list(c['tests']); tm = np.isin(c['site'], tests)
K0, y0, s0, cy0 = c['key'][tm], c['y'][tm], c['site'][tm], c['cyc'][tm]; n0 = len(K0)
pos_in = {d: np.array([{k: i for i, k in enumerate(P[d]['key'])}.get(k, -1) for k in K0]) for d in DS}
u, inv = np.unique(cy0, return_inverse=True)
W = np.stack([np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))[inv] for _ in range(2000)]).astype(float)
def r3(x): return round(float(x), 3)
def ci(b): return [r3(q) for q in np.quantile(b, [.025, .975])]
# b: LORO tail calibration at 12 m
pi = pos_in[12]; pr = pi >= 0; p = P[12]['GBM_KRp|loro'][pi[pr]]; yy = y0[pr]; w = W[:, pr]
for nm, m in [('p<=0.1', p <= 0.1), ('p>=0.9', p >= 0.9)]:
    obs = (w[:, m] * yy[m]).sum(1) / w[:, m].sum(1); pred = (w[:, m] * p[m]).sum(1) / w[:, m].sum(1)
    res[f'b_loro12_{nm}'] = dict(n=int(m.sum()), crossings=int(yy[m].sum()), mean_pred=r3(p[m].mean()), observed=r3(yy[m].mean()),
                                diff_obs_minus_pred=r3(yy[m].mean() - p[m].mean()), ci=ci(obs - pred))
# c, d: sequential first alert
def first_alert(name, thr=0.9):
    first = np.zeros(n0); Tf = np.full(n0, np.nan)
    for d in DS:
        pi = pos_in[d]; pr = pi >= 0; pp = np.full(n0, np.nan); pp[pr] = P[d][name][pi[pr]]
        a = pr & (pp >= thr) & (first == 0); first[a] = d; Tf[a] = P[d]['T'][pi[a]]
    return first > 0, Tf
yc = y0 == 1; out = {}
for name in ['GBM_KRp|within', 'GBM_KRp|loro']:
    al, Tf = first_alert(name)
    for dl in [0.0, -0.5, 0.5]:
        cr = np.zeros(n0); cr[al] = [ok(t, PS[s], dl) for t, s in zip(Tf[al], s0[al])]
        out[(name, dl)] = (cr, al)
        res[f'd_{name}|delta{dl:+}'] = dict(timely=r3((cr * yc).sum() / yc.sum()))
    res[f'd_{name}|noncross_alerted'] = r3((al & ~yc).sum() / (~yc).sum())
cw_, aw = out[('GBM_KRp|within', 0.0)]; cl_, alo = out[('GBM_KRp|loro', 0.0)]
tb = ((W * cl_ * yc).sum(1) - (W * cw_ * yc).sum(1)) / (W * yc).sum(1)
nb = ((W * (alo & ~yc)).sum(1) - (W * (aw & ~yc)).sum(1)) / (W * ~yc).sum(1)
res['c_loro_minus_within_timely'] = dict(diff=r3(((cl_ - cw_) * yc).sum() / yc.sum()), ci=ci(tb))
res['c_loro_minus_within_noncross_alerted'] = dict(diff=r3(((alo & ~yc).sum() - (aw & ~yc).sum()) / (~yc).sum()), ci=ci(nb))
json.dump(res, open(os.path.join(ana, 'out_vehits', 'p_r5_checks.json'), 'w'), indent=1); print(json.dumps(res, indent=1))

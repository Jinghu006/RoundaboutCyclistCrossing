"""Post-hoc (review round 4, 2026-12-03), descriptive. Reads the local per-event predictions from p_r4_pred.py and the
local per-crosswalk vehicle speeds from p_r4_vehicles.py; writes aggregates only to <ana>/out_vehits/p_r4.json.
 A  timely warning: scan 25, 20, 15, 12, 10 m from far to near; the first prediction p >= thr is the alert (a later
    reversal is ignored, no action on abstention). A crossing alerted at distance d gets timely credit = share of
    paired vehicles with T_req <= T_avail(d) (Eq. 5, t_r = 0.5 s, b = 2 m/s^2), vehicles from the same roundabout
    (as Eq. 6) or from the same crosswalk; no alert = no credit. Cohort: test-site events eligible at 25 m.
    Reference: every eligible approach flagged at 25 m.
 B  S(d) with site pairing (= Eq. 6), crosswalk pairing (crosswalks without exiting vehicles dropped), site pairing on
    the same restricted cyclists, and time offsets delta (T_avail + delta < T_req).
 C  rule D: counts, cyclist-bootstrap distribution of the first tested distance that meets D (fitted models held
    fixed), common-cohort diagnostic (events still present at 10 m), tail calibration.
 D  within-crosswalk concordance (positive-negative pairs from the same crosswalk only) and the incremental value of
    adding M-h_w to K+R'.
Usage: p_r4_analysis.py <s_common dir> <ana> <workdir>"""
import sys, os, json
import numpy as np
sys.path.insert(0, sys.argv[1]); import s_common as C
ana, work = sys.argv[2], sys.argv[3]
DS = [25, 20, 15, 12, 10]; rng = np.random.default_rng(20261204)
P = {d: dict(np.load(os.path.join(work, f'pred_d{d}.npz'), allow_pickle=True)) for d in DS}
tests = list(P[25]['tests'])
VEH = {}
for f in os.listdir(work):
    if f.startswith('veh_cw_'): VEH[f[7:-5]] = {f'{f[7:-5]}_{k}': np.array(v) for k, v in json.load(open(os.path.join(work, f))).items()}
def treq(v, tr=0.5, b=2.0): return np.sort(tr + v / (2 * b))
def pools(tr=0.5, b=2.0):
    ps = {s: treq(np.concatenate(list(V.values())), tr, b) for s, V in VEH.items()}
    pc = {c: treq(v, tr, b) for V in VEH.values() for c, v in V.items() if len(v)}
    return ps, pc
PS, PC = pools()
def ok(ta, pool, delta=0.0): return np.searchsorted(pool, ta + delta, side='right') / len(pool)   # share with T_req <= T_avail + delta
def r3(x): return None if x is None else round(float(x), 3)
def qci(b): return [r3(q) for q in np.quantile(b, [.025, .975])]
def boot_w(cyc, nb):
    u, inv = np.unique(cyc, return_inverse=True)
    return np.stack([np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))[inv] for _ in range(nb)]).astype(float), u, inv
res = {}

# cohort: test-site events at 25 m
c = P[25]; tm = np.isin(c['site'], tests)
K0, y0, s0, cy0, cw0 = c['key'][tm], c['y'][tm], c['site'][tm], c['cyc'][tm], c['cw'][tm]
n0 = len(K0); pos_in = {}
for d in DS:
    ix = {k: i for i, k in enumerate(P[d]['key'])}; pos_in[d] = np.array([ix.get(k, -1) for k in K0])
W0, _, _ = boot_w(cy0, 2000)
res['cohort'] = dict(n=n0, n_cross=int(y0.sum()), n_noncross=int((1 - y0).sum()),
                     present={d: dict(n=int((pos_in[d] >= 0).sum()), cross=int(((pos_in[d] >= 0) & (y0 == 1)).sum()),
                                      noncross=int(((pos_in[d] >= 0) & (y0 == 0)).sum())) for d in DS})

# ---------- A: timely warning ----------
A = {}
cw_has = np.array([c_ in PC for c_ in cw0])
def credit_at(d, idx, pool_kind):
    ta = P[d]['T'][idx]
    if pool_kind == 'site': return np.array([ok(t, PS[s]) for t, s in zip(ta, s0[idx >= 0] if False else s0)])
SETS = [('GBM_KRp', 'within'), ('GBM_KRp', 'loro'), ('GRU', 'loro'), ('GRU', 'within')]
for m, sc in SETS:
    for thr in [0.9, 0.5]:
        first = np.zeros(n0); Tf = np.full(n0, np.nan)
        for d in DS:
            pi = pos_in[d]; pr = pi >= 0; p = np.full(n0, np.nan); p[pr] = P[d][f'{m}|{sc}'][pi[pr]]
            a = pr & (p >= thr) & (first == 0); first[a] = d; Tf[a] = P[d]['T'][pi[a]]
        al = first > 0
        cs = np.zeros(n0); cs[al] = [ok(t, PS[s]) for t, s in zip(Tf[al], s0[al])]
        cc = np.zeros(n0); m_cw = al & cw_has; cc[m_cw] = [ok(t, PC[k]) for t, k in zip(Tf[m_cw], cw0[m_cw])]
        yc = (y0 == 1); ycc = yc & cw_has
        o = dict(timely_site=r3((cs * yc).sum() / yc.sum()), late_site=r3(((al & yc).sum() - (cs * yc).sum()) / yc.sum()),
                 never=r3((~al & yc).sum() / yc.sum()), noncross_ever_alerted=r3((al & ~yc).sum() / (~yc).sum()),
                 first_alert_dist_cross={str(d): int(((first == d) & yc).sum()) for d in DS},
                 first_alert_dist_noncross={str(d): int(((first == d) & ~yc).sum()) for d in DS},
                 timely_cw=r3((cc * ycc).sum() / ycc.sum()), never_cw=r3((~al & ycc).sum() / ycc.sum()), n_cross_cw=int(ycc.sum()))
        o['timely_site_ci'] = qci((W0 * cs * yc).sum(1) / (W0 * yc).sum(1)); o['never_ci'] = qci((W0 * (~al & yc)).sum(1) / (W0 * yc).sum(1))
        o['noncross_ever_alerted_ci'] = qci((W0 * (al & ~yc)).sum(1) / (W0 * ~yc).sum(1))
        o['timely_site_per_site'] = {s: r3((cs * yc)[s0 == s].sum() / yc[s0 == s].sum()) for s in tests}
        A[f'{m}|{sc}|p>={thr}'] = o
ta25 = P[25]['T'][pos_in[25]]; cs = np.array([ok(t, PS[s]) for t, s in zip(ta25, s0)]); yc = y0 == 1
A['flag_all_at_25m'] = dict(timely_site=r3((cs * yc).sum() / yc.sum()), timely_site_ci=qci((W0 * cs * yc).sum(1) / (W0 * yc).sum(1)), noncross_ever_alerted=1.0,
                            timely_cw=r3((np.array([ok(t, PC[k]) if k in PC else 0 for t, k in zip(ta25, cw0)]) * (yc & cw_has)).sum() / (yc & cw_has).sum()))
for d in [20, 15, 12, 10]:   # reference: flag every approach still present at d
    pi = pos_in[d]; pr = pi >= 0; cs = np.zeros(n0); cs[pr] = [ok(t, PS[s]) for t, s in zip(P[d]['T'][pi[pr]], s0[pr])]
    A[f'flag_all_at_{d}m'] = dict(timely_site=r3((cs * yc).sum() / yc.sum()))
res['A_timely'] = A

# ---------- B: S(d), all sites incl. rdb7 as in Eq. 6 ----------
B = {}
k20 = None
for d in DS:
    q = P[d]; yc = q['y'] == 1; s_, cwd, T = q['site'][yc], q['cw'][yc], q['T'][yc]
    sh_site = 1 - np.array([ok(t, PS[s]) for t, s in zip(T, s_)])
    hv = np.array([k in PC for k in cwd]); sh_cw = 1 - np.array([ok(t, PC[k]) if k in PC else np.nan for t, k in zip(T, cwd)])
    o = dict(n_cross=int(yc.sum()), S_site=r3(sh_site.mean()), S_site_without_rdb6=r3(sh_site[s_ != 'rdb6'].mean()),
             n_cross_no_vehicle_cw=int((~hv).sum()), no_vehicle_cw={k: int((cwd == k).sum()) for k in np.unique(cwd[~hv])},
             S_site_restricted=r3(sh_site[hv].mean()), S_cw=r3(np.nanmean(sh_cw)),
             per_site_S_site={s: r3(sh_site[s_ == s].mean()) for s in np.unique(s_)}, per_site_S_cw={s: r3(np.nanmean(sh_cw[(s_ == s) & hv])) for s in np.unique(s_[hv])})
    for dl in [-1.0, -0.5, 0.5, 1.0]:
        o[f'S_site_delta{dl:+}'] = r3(1 - np.mean([ok(t, PS[s], dl) for t, s in zip(T, s_)]))
        o[f'S_cw_delta{dl:+}'] = r3(1 - np.mean([ok(t, PC[k], dl) for t, k in zip(T[hv], cwd[hv])]))
    Wb, _, _ = boot_w(q['cyc'][yc], 2000)
    o['S_site_ci'] = qci((Wb * sh_site).sum(1) / Wb.sum(1)); o['S_cw_ci'] = qci((Wb[:, hv] * sh_cw[hv]).sum(1) / Wb[:, hv].sum(1))
    for tr, b in [(0.5, 3.0), (1.0, 2.0), (1.0, 3.0)]:
        ps2, pc2 = pools(tr, b); o[f'S_site|t_r={tr},b={b}'] = r3(1 - np.mean([ok(t, ps2[s]) for t, s in zip(T, s_)]))
        o[f'S_cw|t_r={tr},b={b}'] = r3(1 - np.mean([ok(t, pc2[k]) for t, k in zip(T[hv], cwd[hv])]))
    B[str(d)] = o
# uncensored at 12 and 10 m: crossings of the 20 m set that are missing count as too late
for d in [12, 10]:
    q20, q = P[20], P[d]; yc20 = q20['y'] == 1; kd = set(q['key'][q['y'] == 1]); miss = np.array([k not in kd for k in q20['key'][yc20]])
    sh = 1 - np.array([ok(t, PS[s]) for t, s in zip(q['T'][q['y'] == 1], q['site'][q['y'] == 1])])
    hv20 = np.array([k in PC for k in q20['cw'][yc20]]); hvd = np.array([k in PC for k in q['cw'][q['y'] == 1]])
    shc = 1 - np.array([ok(t, PC[k]) for t, k in zip(q['T'][q['y'] == 1][hvd], q['cw'][q['y'] == 1][hvd])])
    B[f'{d}|uncensored'] = dict(n_missing=int(miss.sum()), S_site=r3((sh.sum() + miss.sum()) / (len(sh) + miss.sum())),
                                S_cw=r3((shc.sum() + (miss & hv20).sum()) / (len(shc) + (miss & hv20).sum())))
res['B_budget'] = B

# ---------- C: rule D ----------
Cr = {}
for m, sc in SETS + [('GBM_KMnh', 'within'), ('GBM_KRpM', 'within'), ('GBM_K', 'within')]:
    nm = f'{m}|{sc}'; per = {}; conf_b, acc_b = {}, {}
    for d in DS:
        pi = pos_in[d]; pr = pi >= 0; p = P[d][nm][pi[pr]]; yy = y0[pr]
        cf = (p >= 0.9) | (p <= 0.1); cor = (p > 0.5) == yy; neg = p <= 0.1; posi = p >= 0.9
        per[str(d)] = dict(n=int(pr.sum()), n_cross=int(yy.sum()), n_noncross=int((1 - yy).sum()), coverage=r3(cf.mean()),
                           coverage_vs_cohort=r3(cf.sum() / n0), accuracy=r3(cor[cf].mean()), conf_neg=int(neg.sum()),
                           conf_neg_crossings=int((neg & (yy == 1)).sum()), conf_pos=int(posi.sum()), conf_pos_noncross=int((posi & (yy == 0)).sum()),
                           meets_D=bool(cf.mean() >= 0.5 and cor[cf].mean() >= 0.95),
                           calib_pos=[r3(p[posi].mean()), r3(yy[posi].mean())] if posi.any() else None,
                           calib_neg=[r3(p[neg].mean()), r3(yy[neg].mean())] if neg.any() else None)
        w = W0[:, pr]; conf_b[d] = (w * cf).sum(1) / w.sum(1); acc_b[d] = (w * (cf & cor)).sum(1) / np.maximum((w * cf).sum(1), 1e-9)
    firsts = []
    for b in range(W0.shape[0]):
        f = next((d for d in DS if conf_b[d][b] >= 0.5 and acc_b[d][b] >= 0.95), None); firsts.append(str(f) if f else 'none')
    u_, cnt = np.unique(firsts, return_counts=True)
    pt = next((d for d in DS if per[str(d)]['meets_D']), None)
    # common cohort: events still present at 10 m
    cc_ = pos_in[10] >= 0; common = {}
    for d in DS:
        pi = pos_in[d][cc_]; p = P[d][nm][pi]; yy = y0[cc_]; cf = (p >= 0.9) | (p <= 0.1)
        common[str(d)] = dict(n=int(cc_.sum()), auc=r3(C.wauc(p, yy, np.ones(len(yy)))), coverage=r3(cf.mean()), accuracy=r3(((p > 0.5) == yy)[cf].mean()))
    Cr[nm] = dict(per_d=per, first_D_point=pt, first_D_bootstrap={k: r3(v / W0.shape[0]) for k, v in zip(u_, cnt)}, common_cohort=common)
res['C_ruleD'] = Cr

# ---------- D: within-crosswalk concordance ----------
Dw = {}
for d in [25, 20, 15]:
    q = P[d]; t_ = np.isin(q['site'], tests); yy, cwd, cyc = q['y'][t_], q['cw'][t_], q['cyc'][t_]
    cws = [k for k in np.unique(cwd) if 0 < yy[cwd == k].sum() < (cwd == k).sum()]
    excl = {k: int((cwd == k).sum()) for k in np.unique(cwd) if k not in cws}
    used = np.isin(cwd, cws)
    nb = 1000 if d == 20 else 0
    Wd = boot_w(cyc, nb)[0] if nb else None
    o = dict(n_events=int(t_.sum()), crosswalks_used=len(cws), crosswalks_single_class=excl, events_represented=r3(used.mean()),
             pairs=int(sum(yy[cwd == k].sum() * (1 - yy[cwd == k]).sum() for k in cws)))
    nums_b = {}
    models = ['GBM_K|within', 'GBM_K|loro', 'GBM_KRp|within', 'GBM_KRp|loro', 'GBM_KMnh|within', 'GBM_KMnh|loro', 'GBM_KRpM|within', 'GBM_KRpM|loro', 'GRU|within', 'GRU|loro', 'CWrate|within']
    for mn in models:
        s = q[mn][t_]; num = 0.0; den = 0.0; nb_num = np.zeros(nb); nb_den = np.zeros(nb)
        for k in cws:
            ii = np.flatnonzero(cwd == k); pp = ii[yy[ii] == 1]; nn = ii[yy[ii] == 0]
            Cm = (s[pp][:, None] > s[nn][None, :]) + 0.5 * (s[pp][:, None] == s[nn][None, :])
            num += Cm.sum(); den += Cm.size
            if nb: nb_num += np.einsum('bi,ij,bj->b', Wd[:, pp], Cm, Wd[:, nn]); nb_den += Wd[:, pp].sum(1) * Wd[:, nn].sum(1)
        o[mn] = dict(auc_within_cw=r3(num / den), pooled_auc=r3(C.wauc(s, yy, np.ones(len(yy)))))
        if nb: o[mn]['ci'] = qci(nb_num / nb_den); nums_b[mn] = nb_num / nb_den
    if nb:
        for a, b_ in [('GBM_KRpM|within', 'GBM_KRp|within'), ('GBM_KRpM|loro', 'GBM_KRp|loro'), ('GBM_KRp|within', 'GBM_K|within'),
                      ('GBM_KRp|loro', 'GBM_K|loro'), ('GBM_KMnh|loro', 'GBM_KRp|loro'), ('GBM_KMnh|within', 'GBM_KRp|within'), ('GBM_KRp|within', 'GBM_KRp|loro')]:
            o[f'within_cw_diff:{a}-{b_}'] = dict(diff=r3(o[a]['auc_within_cw'] - o[b_]['auc_within_cw']), ci=qci(nums_b[a] - nums_b[b_]))
        # pooled incremental value of map features on top of K+R'
        Wp = boot_w(cyc, 1000)[0]
        for sc in ['within', 'loro']:
            sa, sb = q[f'GBM_KRpM|{sc}'][t_], q[f'GBM_KRp|{sc}'][t_]
            bd = [C.wauc(sa, yy, w) - C.wauc(sb, yy, w) for w in Wp]
            o[f'pooled_diff:KRpM-KRp|{sc}'] = dict(diff=r3(C.wauc(sa, yy, np.ones(len(yy))) - C.wauc(sb, yy, np.ones(len(yy)))), ci=qci(np.array(bd)))
    Dw[str(d)] = o
res['D_within_crosswalk'] = Dw
json.dump(res, open(os.path.join(ana, 'out_vehits', 'p_r4.json'), 'w'), indent=1)
print(json.dumps(res)[:3000])

"""VEHITS 2027 paper figures from aggregate JSON outputs only (no trajectories, no per-event data).

Usage: python make_figures.py <opendd_out_vehits_dir> <out_dir>
Writes fig_auc.pdf (Fig. 3; GRU curve from p_seq_d*.json), fig_sites.pdf (Fig. 4; needs p_site_d20.json from scripts/openDD/p_site.py),
fig_budget.pdf (Fig. 5) and budget_within_site.json (within-site pairing, review M1; also needs p_diag_varied.json).
"""
import json, os, sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'],
                     'font.size': 8, 'axes.labelsize': 8, 'legend.fontsize': 7, 'xtick.labelsize': 7.5,
                     'ytick.labelsize': 7.5, 'axes.linewidth': 0.6, 'lines.linewidth': 1.2, 'pdf.fonttype': 42})

D = [25, 20, 15, 12, 10]
v1 = json.load(open(os.path.join(src, 'v1_predict_d25_20_15_12_10.json')))['per_d']
pd = {d: json.load(open(os.path.join(src, f'p_diag_opendd_d{d}.json')))['orig']['metrics'] for d in D}

def get(key, post=False):
    m = [(pd[d] if post else v1[str(d)]['metrics'])[key] for d in D]
    return [x['auc'] for x in m], [x.get('ci') for x in m]

C = {'K': '#7f7f7f', 'KR': '#1f5fa8', 'KM': '#c0392b', 'prior': '#2e8b57'}
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.2), sharey=True)
for ax, scheme, title in [(axs[0], 'within', '(a) Roundabouts seen in training'), (axs[1], 'loro', '(b) Unseen roundabouts (LORO)')]:
    ax.axvspan(9, 13.5, color='0.93', lw=0)
    ax.axhline(0.5, color='0.6', lw=0.6, ls=':')
    for f, lab in [('K', 'K'), ('KR', 'K+R'), ('KM', 'K+M')]:
        y, ci = get(f'{f}|gbm|{scheme}')
        ax.plot(D, y, '-o', ms=3, color=C[f], label=lab)
        if f == 'KR':
            ax.fill_between(D, [c[0] for c in ci], [c[1] for c in ci], color=C[f], alpha=0.15, lw=0)
    if scheme == 'within':
        y, _ = get('prior|-|within')
        ax.plot(D, y, '--', color=C['prior'], lw=1.0, label='crosswalk crossing rate')
    for f, lab, base in [('KRp', "K+R$'$ (post hoc)", 'KR'), ('KMnh', 'K+M$-h_w$ (post hoc)', 'KM')]:
        y, _ = get(f'{f}|gbm|{scheme}', post=True)
        ax.plot(D, y, '--s', ms=2.5, mfc='white', color=C[base], lw=0.9, label=lab)
    # post-hoc GRU sequence model (p_seq.py, mean of three seeds); replaces the former GRU table (review round 4)
    y = [json.load(open(os.path.join(src, f'p_seq_d{d}.json')))['metrics'][f'GRU|{scheme}']['auc'] for d in D]
    ax.plot(D, y, ':^', ms=2.8, color='#6a3d9a', lw=1.1, label='GRU (post hoc)')
    ax.set_xlim(26, 9); ax.set_xticks(D); ax.set_ylim(0.4, 1.0)
    ax.set_xlabel('Distance to crosswalk centre $d$ (m)')
    ax.set_title(title, fontsize=8)
    ax.text(11.25, 0.42, 'conditional', ha='center', fontsize=6.5, color='0.4')
axs[0].set_ylabel('AUC')
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc='lower center', ncol=7, frameon=False, bbox_to_anchor=(0.5, -0.03), handlelength=2.0, columnspacing=0.9)
fig.tight_layout(rect=(0, 0.1, 1, 1))
fig.savefig(os.path.join(out, 'fig_auc.pdf'), bbox_inches='tight')

# Time budget with WITHIN-SITE independent pairing (2026-12-02 review M1): each crossing cyclist is paired only with
# exiting vehicles of the same roundabout; site shares (from v1_budget per site) are averaged weighted by crossing cyclists.
# Uncensored 12 m: crossing cyclists already on the carriageway before reaching 12 m count as too late.
PS = json.load(open(os.path.join(src, 'v1_budget_pooled.json')))['dev']['per_site']
VB = json.load(open(os.path.join(src, 'p_diag_varied.json')))['budget_per_site'] if os.path.exists(os.path.join(src, 'p_diag_varied.json')) else {}
KEYS = ['t_r=0.5,b=2.0', 't_r=0.5,b=3.0', 't_r=1.0,b=2.0', 't_r=1.0,b=3.0']
def within(per, key, d, drop=(), uncensored=False):
    num = den = 0.0; sites = {}
    for s_, o in per.items():
        k = f'{key}|d={d}'
        if s_ in drop or k not in o.get('share_pairs_short', {}): continue
        n = o['T_avail'][str(d)]['n']; sh = o['share_pairs_short'][k]
        if uncensored:
            n20 = o['T_avail']['20']['n']; num += n * sh + (n20 - n); den += n20; sites[s_] = round((n * sh + n20 - n) / n20, 3)
        else:
            num += n * sh; den += n; sites[s_] = sh
    return round(num / den, 3), sites
BW = dict(openDD={}, varieD={})
for key in KEYS:
    for d in [20, 15, 12]:
        BW['openDD'][f'{key}|d={d}'] = dict(zip(['share', 'per_site'], within(PS, key, d)))
        BW['openDD'][f'{key}|d={d}|without_rdb6'] = within(PS, key, d, drop=('rdb6',))[0]
        if VB and f'{key}|d={d}' in VB['Lanaken']['share_pairs_short']:
            BW['varieD'][f'{key}|d={d}'] = dict(zip(['share', 'per_site'], within(VB, key, d)))
    BW['openDD'][f'{key}|d=12|uncensored'] = dict(zip(['share', 'per_site'], within(PS, key, 12, uncensored=True)))
json.dump(dict(note='Within-site independent pairing, weighted by crossing cyclists (review M1, 2026-12-02); computed from per-site aggregates.', **BW),
          open(os.path.join(out, 'budget_within_site.json'), 'w'), indent=1)

# Fig. (time budget): share of pairs with too little time, within-site pairing, openDD
# Open markers (12 m, censored crossings as too late) drawn at x = 11.8 so they do not hide the filled ones (review round 2, #8). Legend kept out of tight_layout and placed at -0.35 so it clears the axis title (review round 3, #1).
DB = [20, 15, 12]
fig, ax = plt.subplots(figsize=(3.35, 2.3))
styles = [('t_r=0.5,b=3.0', '$t_r$ = 0.5 s, $b$ = 3 m/s$^2$', '#9ecae1', 'o'), ('t_r=0.5,b=2.0', '$t_r$ = 0.5 s, $b$ = 2 m/s$^2$', '#1f5fa8', 'o'),
          ('t_r=1.0,b=3.0', '$t_r$ = 1.0 s, $b$ = 3 m/s$^2$', '#f4a582', 's'), ('t_r=1.0,b=2.0', '$t_r$ = 1.0 s, $b$ = 2 m/s$^2$', '#c0392b', 's')]
for key, lab, col, mk in styles:
    ax.plot(DB, [100 * BW['openDD'][f'{key}|d={d}']['share'] for d in DB], '-' + mk, ms=3.5, color=col, label=lab)
    ax.plot([11.8], [100 * BW['openDD'][f'{key}|d=12|uncensored']['share']], marker=mk, ms=4, mfc='white', color=col, ls='none')
ax.plot(DB, [100 * BW['openDD'][f't_r=0.5,b=2.0|d={d}|without_rdb6'] for d in DB], ':', color='#1f5fa8', lw=1.0, label='$t_r$ = 0.5 s, $b$ = 2 m/s$^2$, no rdb6')
ax.plot([], [], 'o', mfc='white', color='0.4', ms=4, ls='none', label='12 m, censored crossings as too late')
ta = v1
ax.set_xticks(DB)
ax.set_xticklabels([f"{d} m\n({ta[str(d)]['T_avail_cross_q'][2]:.1f} s)" for d in DB])
ax.set_xlim(21, 11); ax.set_ylim(0, 100)
ax.set_xlabel('Distance $d$ (median time to carriageway entry)')
ax.set_ylabel('Pairs with $T_\\mathrm{avail} < T_\\mathrm{req}$ (%)')
ax.grid(axis='y', color='0.9', lw=0.5)
leg = ax.legend(loc='upper center', bbox_to_anchor=(0.45, -0.35), ncol=2, frameon=False, fontsize=6.0, handlelength=2.0, columnspacing=0.8)
leg.set_in_layout(False)  # keep tight_layout from shrinking the axes onto the legend
fig.tight_layout()
fig.savefig(os.path.join(out, 'fig_budget.pdf'), bbox_inches='tight', bbox_extra_artists=[leg])

# sanity print of what was drawn
print(json.dumps({k: v['share'] if isinstance(v, dict) else v for k, v in BW['openDD'].items() if 't_r=0.5,b=2.0' in k}))
print(json.dumps({k: v['share'] for k, v in BW['varieD'].items()}))

# Fig. (per site): AUC per test roundabout at 20 m with cyclist-clustered 95% intervals (post-hoc, descriptive)
ps = json.load(open(os.path.join(src, 'p_site_d20.json')))
sites = ['rdb1', 'rdb3', 'rdb4', 'rdb5', 'rdb6', 'Lanaken', 'HerkDeStad']
labels = ['rdb1', 'rdb3', 'rdb4', 'rdb5', 'rdb6', 'Lan.', 'Herk.']
fig, ax = plt.subplots(figsize=(3.35, 2.3))
ax.axhline(0.5, color='0.6', lw=0.6, ls=':')
ax.axvspan(4.5, 6.6, color='0.94', lw=0)
series = [('KRp', 'within', "K+R$'$, seen in training", '0.45', 's', -0.2, True),
          ('KRp', 'loro', "K+R$'$, unseen", '#1f5fa8', 'o', 0.0, True),
          ('KR', 'loro', 'K+R, unseen', '#1f5fa8', 'o', 0.2, False)]
for fs, sc, lab, col, mk, off, filled in series:
    xs, ys, lo, hi = [], [], [], []
    for i, s in enumerate(sites):
        if s in ('Lanaken', 'HerkDeStad'):
            if sc == 'within': continue
            o = ps['varieD'][f'{fs}|{s}']
        else:
            o = ps['openDD'][f'{fs}|{sc}|{s}']
        xs.append(i + off); ys.append(o['auc']); lo.append(o['auc'] - o['ci'][0]); hi.append(o['ci'][1] - o['auc'])
    ax.errorbar(xs, ys, yerr=[lo, hi], fmt=mk, ms=3.6, color=col, mfc=col if filled else 'white', elinewidth=0.8, capsize=1.5, label=lab)
ax.set_xticks(range(len(sites))); ax.set_xticklabels(labels)
ax.set_xlim(-0.6, 6.6); ax.set_ylim(0.15, 1.0); ax.set_ylabel('AUC at 20 m')
ax.text(2.0, 0.18, 'openDD', ha='center', fontsize=6.5, color='0.35')
ax.text(5.55, 0.18, 'varieD', ha='center', fontsize=6.5, color='0.35')
ax.grid(axis='y', color='0.9', lw=0.5)
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=3, frameon=False, fontsize=6.2, handlelength=1.5, columnspacing=0.8)
fig.tight_layout()
fig.savefig(os.path.join(out, 'fig_sites.pdf'), bbox_inches='tight')

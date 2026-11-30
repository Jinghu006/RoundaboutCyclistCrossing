"""Pool v1_budget outputs: per-site and pooled T_req, T_avail and P(T_avail < T_req) under independent pairing. Aggregates only."""
import json, glob, os, sys
import numpy as np
out = sys.argv[1]; res = {}
for mode in ['plan', 'dev']:
    R = {}
    for f in glob.glob(os.path.join(out, f'v1_budget_{mode}_*.json')): R.update(json.load(open(f)))
    site = {}; allv = []; allta = {d: [] for d in ['20', '15', '12']}
    for rdb, o in sorted(R.items()):
        site[rdb] = {k: o[k] for k in o if not k.startswith('_')}
        allv += o['_v']
        if o['_v']:
            for d in allta: allta[d] += o['_ta'][d]
    v = np.array(allv); pooled = dict(vehicles=len(v), v15_q05_50_95=[round(float(x), 2) for x in np.quantile(v, [0.05, 0.5, 0.95])], T_req={}, T_avail={}, share_short={})
    for d in allta: pooled['T_avail'][d] = dict(n=len(allta[d]), q05_50_95=[round(float(x), 2) for x in np.quantile(allta[d], [0.05, 0.5, 0.95])])
    for tr in [0.5, 1.0]:
        for b in [2.0, 3.0]:
            Tr = np.sort(tr + v / (2 * b)); key = f't_r={tr},b={b}'
            pooled['T_req'][key] = [round(float(x), 2) for x in np.quantile(Tr, [0.05, 0.5, 0.95])]
            for d in allta: pooled['share_short'][f'{key}|d={d}'] = round(float(1 - np.mean(np.searchsorted(Tr, np.array(allta[d]), side='right') / len(Tr))), 3)
    res[mode] = dict(per_site=site, pooled_sites_with_vehicles=pooled)
    print('=====', mode); print(json.dumps(pooled, indent=0))
    for rdb, o in site.items(): print(rdb, o.get('exit_crosswalks'), o.get('vehicles'), o.get('per_crosswalk_vehicles'), o.get('v15_q05_50_95'), {d: o['T_avail'][d]['n'] for d in o.get('T_avail', {})}, {k: v for k, v in o.get('share_pairs_short', {}).items() if 't_r=0.5,b=2.0' in k or 't_r=1.0,b=3.0' in k})
json.dump(res, open(os.path.join(out, 'v1_budget_pooled.json'), 'w'), indent=1)

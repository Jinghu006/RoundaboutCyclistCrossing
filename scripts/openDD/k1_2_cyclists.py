"""K1-2: classify every openDD bicycle trajectory relative to the circulatory roadway.
For each track: swept angle (unwrapped, around ring centre) while inside the ring band
(|r - R_ring| <= band) AND inside the COMPLETE drivable area.
  RING    : swept >= 60 deg in band (rides along the circulatory roadway)
  PARTIAL : 20-60 deg
  OUTSIDE : < 20 deg (crosses arms / rides on paths outside the carriageway)
Also: share of points in drivable area, direction (+ = counter-clockwise = legal in DE),
duration, mean speed. Output: per-track CSV (local only, ND licence) + summary JSON."""
import sqlite3, json, sys, os, glob, csv
import numpy as np
from shapely import wkt, contains_xy
from shapely.ops import unary_union
BAND = float(os.environ.get('BAND', 4.0))
root, outdir = sys.argv[1], sys.argv[2]
pat = sys.argv[3] if len(sys.argv) > 3 else 'rdb*'
G = json.load(open(os.path.join(outdir, 'k1_1_geometry.json')))
rows = []
for rdir in sorted(glob.glob(os.path.join(root, pat))):
    rdb = os.path.basename(rdir); g = G[rdb]
    m = sqlite3.connect(f'file:{rdir}/map_{rdb}/map_{rdb}.sqlite?mode=ro', uri=True)
    drv = unary_union([wkt.loads(x) for (x,) in m.execute(f'select geometry from "{rdb}" where type="area" and areaType="COMPLETE"')])
    ctr = np.array(g['center']); R = g['ring_radius_median']
    db = sqlite3.connect(f'file:{rdir}/trajectories_{rdb}_v3.sqlite?mode=ro', uri=True)
    tabs = [r[0] for r in db.execute("select name from sqlite_master where type='table'")]
    for t in tabs:
        data = db.execute(f"select OBJID,TIMESTAMP,UTM_X,UTM_Y,V from '{t}' where CLASS='Bicycle' order by OBJID,TIMESTAMP").fetchall()
        if not data: continue
        a = np.array(data, float)
        for oid in np.unique(a[:, 0]):
            s = a[a[:, 0] == oid]; xy = s[:, 2:4]
            d = xy - ctr; r = np.hypot(d[:, 0], d[:, 1]); th = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
            inside = contains_xy(drv, xy[:, 0], xy[:, 1])
            band = (np.abs(r - R) <= BAND) & inside
            dth = np.diff(th); seg = band[1:] & band[:-1]
            swept = float(np.degrees(np.abs(dth[seg]).sum())); signed = float(np.degrees(dth[seg].sum()))
            cls = 'RING' if swept >= 60 else ('PARTIAL' if swept >= 20 else 'OUTSIDE')
            rows.append(dict(rdb=rdb, table=t, objid=int(oid), n=len(s), dur_s=round(s[-1, 1]-s[0, 1], 2),
                             v_mean=round(float(s[:, 4].mean()), 2), frac_drivable=round(float(inside.mean()), 3),
                             frac_band=round(float(band.mean()), 3), swept_deg=round(swept, 1), dir_ccw=signed > 0,
                             r_min=round(float(r.min()), 1), cls=cls))
    print(rdb, 'done', flush=True)
fn = os.path.join(outdir, f'k1_2_cyclists_{pat.replace("*","all")}.csv')
with open(fn, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
summ = {}
for r in rows:
    k = summ.setdefault(r['rdb'], {'RING': 0, 'PARTIAL': 0, 'OUTSIDE': 0, 'RING_ccw': 0})
    k[r['cls']] += 1; k['RING_ccw'] += (r['cls'] == 'RING' and r['dir_ccw'])
print(json.dumps(summ, indent=0))
tot = {c: sum(v[c] for v in summ.values()) for c in ['RING', 'PARTIAL', 'OUTSIDE', 'RING_ccw']}
print('TOTAL', tot, 'tracks', len(rows))
json.dump(dict(per_rdb=summ, total=tot, band_m=BAND), open(os.path.join(outdir, f'k1_2_summary_{pat.replace("*","all")}.json'), 'w'), indent=1)

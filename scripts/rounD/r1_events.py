"""rounD census: cyclist classes (K1-2 rule), crossing segments (K1-2b rule) and approach events (K1-3A rule),
with the openDD thresholds unchanged. Only aggregate counts are written (fka licence: no redistribution)."""
import sys, os, json, glob, xml.etree.ElementTree as ET
import numpy as np, pandas as pd
from pyproj import Transformer
from shapely.geometry import Polygon
from shapely.ops import unary_union
def llpoly(L, R):
    if np.hypot(*(L[0]-R[0])) > np.hypot(*(L[0]-R[-1])): R = R[::-1]
    return Polygon(np.vstack([L, R[::-1]]))
from shapely import contains_xy
root, out = sys.argv[1], sys.argv[2]
D_FAR, D_NEAR, R_CL, N_CL, R_X = 30.0, 12.0, 7.0, 10, 7.0
tr = Transformer.from_crs('EPSG:4326', 'EPSG:32632', always_xy=True)
metas = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f'{root}/data/*_recordingMeta.csv'))])
res = {}
for mdir in sorted(glob.glob(f'{root}/maps/lanelets/*/')):
    loc = int(os.path.basename(mdir.rstrip('/')).split('_')[0]); name = os.path.basename(mdir.rstrip('/'))
    M = metas[metas.locationId == loc]; ox, oy = M.xUtmOrigin.iloc[0], M.yUtmOrigin.iloc[0]
    t = ET.parse(glob.glob(mdir + '*.osm')[0]).getroot()
    nodes = {}
    for n in t.iter('node'):
        x, y = tr.transform(float(n.get('lon')), float(n.get('lat'))); nodes[n.get('id')] = (x - ox, y - oy)
    ways = {w.get('id'): np.array([nodes[nd.get('ref')] for nd in w.iter('nd')]) for w in t.iter('way')}
    polys = {}
    for r in t.iter('relation'):
        tags = {x.get('k'): x.get('v') for x in r.iter('tag')}; st = tags.get('subtype')
        mem = [(m.get('role'), m.get('ref')) for m in r.iter('member') if m.get('type') == 'way']
        try:
            if tags.get('type') == 'lanelet':
                L = ways[dict(mem)['left']]; Rr = ways[dict(mem)['right']]
                p = llpoly(L, Rr).buffer(0)
            elif tags.get('type') == 'multipolygon':
                pts = np.vstack([ways[ref] for role, ref in mem if role == 'outer']); p = Polygon(pts).buffer(0)
                if not p.is_valid or p.area == 0: p = Polygon(pts).convex_hull
            else: continue
        except Exception: continue
        polys.setdefault(st, []).append(p)
    drv = unary_union(polys['road'])
    xwalks = [p.centroid for p in polys.get('crosswalk', [])]
    # recordings
    T = []
    for rid in M.recordingId:
        tm = pd.read_csv(f'{root}/data/{rid:02d}_tracksMeta.csv'); tk = pd.read_csv(f'{root}/data/{rid:02d}_tracks.csv',
             usecols=['trackId', 'frame', 'xCenter', 'yCenter', 'xVelocity', 'yVelocity', 'lonVelocity', 'lonAcceleration'])
        tk = tk.merge(tm[['trackId', 'class']], on='trackId'); tk['rec'] = rid; T.append(tk)
    T = pd.concat(T); fr = M.frameRate.iloc[0]
    cars = T[T['class'].isin(['car', 'van', 'truck', 'bus', 'trailer'])]
    car_in = float(contains_xy(drv, cars.xCenter.values[::50], cars.yCenter.values[::50]).mean())
    # ring centre: compact traffic island whose surroundings are circulated by cars
    best = None
    cx, cy = cars.xCenter.values[::20], cars.yCenter.values[::20]; vx, vy = cars.xVelocity.values[::20], cars.yVelocity.values[::20]
    for p in polys.get('traffic_island', []):
        c = np.array(p.centroid.coords[0]); ri = np.sqrt(p.area / np.pi)
        if ri < 3: continue
        d = np.c_[cx, cy] - c; r = np.hypot(*d.T); sp = np.hypot(vx, vy) + 1e-6
        tang = np.abs((d[:, 0] * vy - d[:, 1] * vx) / (r * sp + 1e-9))
        band = (r > ri) & (r < ri + 12) & (sp > 2)
        score = (band & (tang > 0.9)).sum()
        if best is None or score > best[0]: best = (score, c, ri, np.median(r[band & (tang > 0.9)]) if score else np.nan)
    _, ctr, r_isl, Rg = best
    bikes = T[T['class'] == 'bicycle']
    cls = {}; tracks = []
    for (rec, tid), s in bikes.groupby(['rec', 'trackId']):
        s = s.sort_values('frame'); xy = s[['xCenter', 'yCenter']].values; d = xy - ctr; r = np.hypot(*d.T)
        indrv = contains_xy(drv, xy[:, 0], xy[:, 1]); inring = indrv & (np.abs(r - Rg) <= 4)
        ang = np.unwrap(np.arctan2(d[:, 1], d[:, 0])); swept = 0.0
        if inring.sum() > 1:
            a = ang[inring]; swept = np.degrees(a.max() - a.min())
        c = 'RING' if swept >= 60 else ('PARTIAL' if swept >= 20 else 'OUTSIDE'); cls[c] = cls.get(c, 0) + 1
        if c != 'OUTSIDE': continue
        tsec = s.frame.values / fr; ins = indrv & (r > Rg + 4); segs = []
        e = np.flatnonzero(np.diff(np.r_[0, ins.astype(int), 0]))
        for st, en in zip(e[::2], e[1::2]):
            if tsec[en - 1] - tsec[st] < 0.5: continue
            plen = float(np.hypot(*np.diff(xy[st:en], axis=0).T).sum())
            segs.append((st, en, xy[st:en].mean(0), plen))
        tracks.append((tsec, xy, segs))
    seg_all = [sg for tr_ in tracks for sg in tr_[2]]
    mids = np.array([sg[2] for sg in seg_all]).reshape(-1, 2); plens = np.array([sg[3] for sg in seg_all])
    def clusters(minn):
        alive = np.ones(len(mids), bool); C = []
        while alive.any():
            P = mids[alive]; idx = np.flatnonzero(alive); D = np.hypot(*(P[:, None] - P[None]).transpose(2, 0, 1))
            cnt = (D <= R_CL).sum(1); j = int(np.argmax(cnt))
            if cnt[j] < minn: break
            memb = idx[D[j] <= R_CL]; ck = np.median(mids[memb], 0); alive[memb] = False
            C.append(dict(c=ck, n=int(len(memb)), r=float(np.hypot(*(ck - ctr)))))
        return C
    def events(centres):
        n = dict(events=0, cross=0, no_cross=0, per_centre=[])
        for ck in centres:
            a = [0, 0]
            for tsec, xy, segs in tracks:
                dist = np.hypot(*(xy - ck).T); far = np.flatnonzero(dist >= D_FAR); near = np.flatnonzero(dist <= D_NEAR)
                if not len(near) or not len(far) or far[0] > near[0]: continue
                i0 = far[far < near[0]][-1]
                cr = [sg for sg in segs if sg[0] > i0 and np.hypot(*(sg[2] - ck)) <= R_X]
                i1 = cr[0][0] if cr else near[0] + int(np.argmin(dist[near[0]:]))
                if i1 - i0 < 10: continue
                a[0 if cr else 1] += 1
            n['per_centre'].append(a); n['cross'] += a[0]; n['no_cross'] += a[1]
        n['events'] = n['cross'] + n['no_cross']; return n
    C10 = [c for c in clusters(N_CL) if c['r'] <= Rg + 20]
    C5 = [c for c in clusters(5) if c['r'] <= Rg + 20]
    res[name] = dict(hours=round(float(M.duration.sum()) / 3600, 2), recordings=len(M), car_points_in_drivable=round(car_in, 3),
                     ring=dict(island_r=round(float(r_isl), 1), R=round(float(Rg), 1)), bike_classes=cls,
                     crossing_segments=len(seg_all), crossing_segments_path_gt15m=int((plens > 15).sum()),
                     clusters_rule10=[dict(n=c['n'], r=round(c['r'], 1)) for c in C10], events_rule10=events([c['c'] for c in C10]),
                     clusters_rule5=[dict(n=c['n'], r=round(c['r'], 1)) for c in C5], events_rule5=events([c['c'] for c in C5]),
                     map_crosswalks=len(xwalks), events_map_crosswalks=events([np.array(p.coords[0]) for p in xwalks]))
    print(name, json.dumps(res[name]), flush=True)
json.dump(res, open(f'{out}/r1_events_summary.json', 'w'), indent=1)

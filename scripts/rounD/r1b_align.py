"""Alignment check: share of car points inside the road-lanelet union, inside map extent, and best rigid shift."""
import sys, glob, os, xml.etree.ElementTree as ET, numpy as np, pandas as pd, json
from pyproj import Transformer
from shapely.geometry import Polygon, MultiPoint
from shapely.ops import unary_union
def llpoly(L, R):
    if np.hypot(*(L[0]-R[0])) > np.hypot(*(L[0]-R[-1])): R = R[::-1]
    return Polygon(np.vstack([L, R[::-1]]))
from shapely import contains_xy
root = sys.argv[1]; tr = Transformer.from_crs('EPSG:4326', 'EPSG:32632', always_xy=True)
metas = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f'{root}/data/*_recordingMeta.csv'))])
for mdir in sorted(glob.glob(f'{root}/maps/lanelets/*/')):
    loc = int(os.path.basename(mdir.rstrip('/')).split('_')[0]); M = metas[metas.locationId == loc]
    ox, oy = M.xUtmOrigin.iloc[0], M.yUtmOrigin.iloc[0]; t = ET.parse(glob.glob(mdir + '*.osm')[0]).getroot()
    nodes = {n.get('id'): tuple(np.subtract(tr.transform(float(n.get('lon')), float(n.get('lat'))), (ox, oy))) for n in t.iter('node')}
    ways = {w.get('id'): np.array([nodes[nd.get('ref')] for nd in w.iter('nd')]) for w in t.iter('way')}
    road = []; allp = []; bad = 0
    for r in t.iter('relation'):
        tags = {x.get('k'): x.get('v') for x in r.iter('tag')}
        if tags.get('type') != 'lanelet': continue
        mem = {m.get('role'): m.get('ref') for m in r.iter('member')}
        p = llpoly(ways[mem['left']], ways[mem['right']])
        if not p.is_valid: bad += 1; p = p.buffer(0)
        allp.append(p)
        if tags.get('subtype') == 'road': road.append(p)
    drv = unary_union(road); every = unary_union(allp); ext = MultiPoint(np.vstack(list(nodes.values()))).convex_hull
    tk = pd.concat([pd.read_csv(f'{root}/data/{rid:02d}_tracks.csv', usecols=['trackId','xCenter','yCenter']).merge(
        pd.read_csv(f'{root}/data/{rid:02d}_tracksMeta.csv')[['trackId','class']], on='trackId') for rid in M.recordingId[:3]])
    c = tk[tk['class'] == 'car'][['xCenter','yCenter']].values[::25]
    f = lambda P, dx=0, dy=0: float(contains_xy(P, c[:,0]+dx, c[:,1]+dy).mean())
    best = max(((f(drv, dx, dy), dx, dy) for dx in np.arange(-6, 6.1, 1.5) for dy in np.arange(-6, 6.1, 1.5)))
    print(os.path.basename(mdir.rstrip('/')), dict(invalid_lanelets=bad, in_road=round(f(drv),3), in_road_buf1=round(f(drv.buffer(1)),3),
          in_any_lanelet=round(f(every),3), in_map_extent=round(f(ext),3), best_shift=[round(best[0],3), best[1], best[2]],
          car_bbox=np.round([c[:,0].min(), c[:,0].max(), c[:,1].min(), c[:,1].max()]).tolist(), map_bbox=np.round(ext.bounds).tolist()))

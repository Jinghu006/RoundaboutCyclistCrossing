"""rounD census step 0: map geometry per location (drivable area from 'road' lanelets, ring centre/radius).
Mirrors openDD K1-1 at the level needed for the K1-2/K1-3A event definitions. Aggregates only."""
import sys, os, json, glob, xml.etree.ElementTree as ET
import numpy as np, pandas as pd
from pyproj import Transformer
from shapely.geometry import Polygon, Point
from shapely.ops import unary_union
from shapely import contains_xy
root, out = sys.argv[1], sys.argv[2]
tr = Transformer.from_crs('EPSG:4326', 'EPSG:32632', always_xy=True)
metas = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f'{root}/data/*_recordingMeta.csv'))])
res = {}
for mdir in sorted(glob.glob(f'{root}/maps/lanelets/*/')):
    osm = glob.glob(mdir + '*.osm')[0]; loc_name = os.path.basename(mdir.rstrip('/'))
    t = ET.parse(osm).getroot()
    lat = {n.get('id'): (float(n.get('lon')), float(n.get('lat'))) for n in t.iter('node')}
    ways = {w.get('id'): [nd.get('ref') for nd in w.iter('nd')] for w in t.iter('way')}
    lls = []
    for r in t.iter('relation'):
        tags = {x.get('k'): x.get('v') for x in r.iter('tag')}
        mem = {m.get('role'): m.get('ref') for m in r.iter('member')}
        lls.append((tags, mem, [m.get('ref') for m in r.iter('member') if m.get('role') == 'outer']))
    res[loc_name] = dict(osm=os.path.basename(osm), lanelet_subtypes=pd.Series([tg.get('subtype') for tg, _, _ in lls]).value_counts().to_dict())
    lonlat = np.array(list(lat.values()))
    res[loc_name]['map_lat_lon_mean'] = [float(lonlat[:, 1].mean()), float(lonlat[:, 0].mean())]
json.dump(res, open(f'{out}/r0_maps.json', 'w'), indent=1)
print(json.dumps(res, indent=1))
print(metas[['recordingId', 'locationId', 'duration', 'numTracks', 'latLocation', 'lonLocation', 'xUtmOrigin', 'yUtmOrigin']].to_string())

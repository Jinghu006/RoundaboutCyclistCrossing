"""varieD integrity check per file: header vs data dictionary, last line complete, track counts per class vs the
paper's supplementary table (geomatics-paper-supplementary.xlsx), duration, sampling step, coordinate frame (centre vs listed lat/lon).
Writes aggregates only."""
import sys, os, json
import numpy as np, pandas as pd, openpyxl
from pyproj import Transformer
vd, out, fn = sys.argv[1], sys.argv[2], sys.argv[3]
cols = list(pd.read_csv(os.path.join(vd, 'Dataset', 'data_dictionary.csv')).attribute)
wb = openpyxl.load_workbook(os.path.join(vd, 'geomatics-paper-supplementary.xlsx'), data_only=True); ws = wb['Appendix_01']
rows = list(ws.iter_rows(values_only=True)); H = rows[0]; meta = {r[0]: dict(zip(H, r)) for r in rows[1:]}
p = os.path.join(vd, fn); m = meta[fn]
with open(p, 'rb') as f:
    head = f.readline().decode().strip().split(',')
    f.seek(-4096, 2); tail = f.read().decode(errors='replace')
last_ok = tail.endswith('\n') and len(tail.rstrip('\n').split('\n')[-1].split(',')) == len(head)
d = pd.read_csv(p, usecols=['trackID', 'type', 'time', 'x_c', 'y_c', 'v'])
cnt = d.groupby('type').trackID.nunique().to_dict()
exp = {k: m[k] for k in ['Bicycle', 'Bus', 'Car', 'Heavy Vehicle', 'Medium Vehicle', 'Motorcycle', 'Pedestrian']}
dt = np.diff(np.sort(d.time.unique()))
cx, cy = float(d.x_c.median()), float(d.y_c.median())
res = dict(file=fn, bytes=os.path.getsize(p), rows=len(d), header_matches_dictionary=head == cols, header=head if head != cols else None,
           last_line_complete=bool(last_ok), nan_xy=int(d[['x_c', 'y_c']].isna().any(axis=1).sum()),
           tracks_by_type=cnt, expected_by_type=exp, total_tracks=int(d.trackID.nunique()), expected_total=m['Total Tracks'],
           time_span_s=round(float(d.time.max() - d.time.min()), 2), expected_duration_s=m['Duration (s)'],
           step_s_median=round(float(np.median(dt)), 4), expected_fps=m['FPS'], x_range=[round(float(d.x_c.min()), 1), round(float(d.x_c.max()), 1)],
           y_range=[round(float(d.y_c.min()), 1), round(float(d.y_c.max()), 1)], v_q99=round(float(d.v.quantile(0.99)), 2))
for epsg in ['EPSG:32631', 'EPSG:32632', 'EPSG:31370', 'EPSG:3812']:
    lon, lat = Transformer.from_crs(epsg, 'EPSG:4326', always_xy=True).transform(cx, cy)
    res[f'centre_{epsg}'] = [round(lat, 6), round(lon, 6)]
res['expected_centre'] = [m['Latitude_WGS84'], m['Longitude_WGS84']]
json.dump(res, open(os.path.join(out, 'c0_' + fn.replace(' ', '_')[:60] + '.json'), 'w'), indent=1)
print(json.dumps(res))

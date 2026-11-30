"""varieD census per file, openDD K1-2 / K1-2b / K1-3A rules (VEHITS analysis plan v1 thresholds unchanged).
No map in varieD: drivable area = 0.5 m raster of motor-vehicle footprints (corner and edge points, >= 3 hits, closing),
roundabout centre = point around which motor vehicles move most tangentially. Min event length 0.33 s (= 10 samples at openDD's 30 Hz).
Aggregates only (varieD terms: no publication of the original data)."""
import sys, os, json
import numpy as np, pandas as pd
from scipy import ndimage
vd, out, fn = sys.argv[1], sys.argv[2], sys.argv[3]
FIX = [float(v) for v in sys.argv[4].split(',')] if len(sys.argv) > 4 else None   # absolute centre x, y and R from another view of the same roundabout
D_FAR, D_NEAR, R_CL, N_CL, R_X, MIN_T = 30.0, 12.0, 7.0, 10, 7.0, 0.33
C = ['trackID', 'type', 'time', 'x_c', 'y_c', 'v', 'v_x', 'v_y', 'x_fl', 'y_fl', 'x_fr', 'y_fr', 'x_rr', 'y_rr', 'x_rl', 'y_rl']
d = pd.read_csv(os.path.join(vd, fn), usecols=C)
x0, y0 = np.floor(d.x_c.min()) - 5, np.floor(d.y_c.min()) - 5
for c in C[3:]:
    if c.startswith('x'): d[c] -= x0
    elif c.startswith('y'): d[c] -= y0
mv = d[d.type.isin(['Car', 'Medium Vehicle', 'Heavy Vehicle', 'Bus'])].iloc[::3]
# drivable raster
res_ = 0.5; W = int(np.ceil(d.x_c.max() / res_)) + 20; H = int(np.ceil(d.y_c.max() / res_)) + 20
P = [mv[['x_c', 'y_c']].values]
cor = [('x_fl', 'y_fl'), ('x_fr', 'y_fr'), ('x_rr', 'y_rr'), ('x_rl', 'y_rl')]
for i in range(4):
    a = mv[list(cor[i])].values; b = mv[list(cor[(i + 1) % 4])].values; P += [a, (a + b) / 2, (a + mv[['x_c', 'y_c']].values) / 2]
P = np.vstack(P); P = P[~np.isnan(P).any(1)]
ix = np.clip((P[:, 0] / res_).astype(int), 0, W - 1); iy = np.clip((P[:, 1] / res_).astype(int), 0, H - 1)
cnt = np.zeros((W, H), int); np.add.at(cnt, (ix, iy), 1)
drv = ndimage.binary_closing(cnt >= 3, iterations=2); drv = ndimage.binary_opening(drv, iterations=1)
def indrv(xy):
    i = np.clip((xy[:, 0] / res_).astype(int), 0, W - 1); j = np.clip((xy[:, 1] / res_).astype(int), 0, H - 1); return drv[i, j]
# roundabout centre search
s = mv[mv.v > 2].iloc[::5]; px, py, vx, vy = s.x_c.values, s.y_c.values, s.v_x.values, s.v_y.values; sp = np.hypot(vx, vy)
best = (-1, None)
for cx in np.arange(0.2 * W * res_, 0.8 * W * res_, 2.0):
    for cy in np.arange(0.2 * H * res_, 0.8 * H * res_, 2.0):
        dx, dy = px - cx, py - cy; r = np.hypot(dx, dy) + 1e-9; tang = np.abs(dx * vy - dy * vx) / (r * sp)
        m = (r > 5) & (r < 35) & (tang > 0.95)
        ang = np.arctan2(dy[m], dx[m]); cov = len(np.unique((ang / (2 * np.pi / 36)).astype(int)))
        sc = m.sum() * cov / 36
        if sc > best[0]: best = (sc, (cx, cy), cov, np.median(r[m]) if m.any() else np.nan)
_, ctr, cov, Rg = best; ctr = np.array(ctr)
if FIX: ctr = np.array([FIX[0] - x0, FIX[1] - y0]); Rg = FIX[2]; cov = -1
# island check: share of drivable cells inside r < R-4 (should be ~0 for a roundabout)
gx, gy = np.meshgrid(np.arange(W) * res_, np.arange(H) * res_, indexing='ij'); rr = np.hypot(gx - ctr[0], gy - ctr[1])
island_drv = float(drv[rr < max(Rg - 5, 1)].mean()) if (rr < max(Rg - 5, 1)).any() else None
ring_drv = float(drv[np.abs(rr - Rg) <= 2].mean())
bikes = d[d.type == 'Bicycle']; cls = {}; tracks = []
for tid, g in bikes.groupby('trackID'):
    g = g.sort_values('time'); xy = g[['x_c', 'y_c']].values; dd = xy - ctr; r = np.hypot(*dd.T); ind = indrv(xy)
    inring = ind & (np.abs(r - Rg) <= 4); swept = 0.0
    if inring.sum() > 1:
        a = np.unwrap(np.arctan2(dd[:, 1], dd[:, 0]))[inring]; swept = np.degrees(a.max() - a.min())
    c = 'RING' if swept >= 60 else ('PARTIAL' if swept >= 20 else 'OUTSIDE'); cls[c] = cls.get(c, 0) + 1
    if c != 'OUTSIDE': continue
    t = g.time.values; ins = ind & (r > Rg + 4); segs = []
    e = np.flatnonzero(np.diff(np.r_[0, ins.astype(int), 0]))
    for st, en in zip(e[::2], e[1::2]):
        if t[en - 1] - t[st] < 0.5: continue
        segs.append((st, en, xy[st:en].mean(0), float(np.hypot(*np.diff(xy[st:en], axis=0).T).sum())))
    tracks.append((t, xy, segs))
seg_all = [sg for tr in tracks for sg in tr[2]]; mids = np.array([sg[2] for sg in seg_all]).reshape(-1, 2)
alive = np.ones(len(mids), bool); Cn = []
while alive.any():
    Pm = mids[alive]; idx = np.flatnonzero(alive); Dm = np.hypot(*(Pm[:, None] - Pm[None]).transpose(2, 0, 1))
    k = (Dm <= R_CL).sum(1); j = int(np.argmax(k))
    if k[j] < N_CL: break
    memb = idx[Dm[j] <= R_CL]; ck = np.median(mids[memb], 0); alive[memb] = False; Cn.append((ck, int(len(memb)), float(np.hypot(*(ck - ctr)))))
near = [c for c in Cn if c[2] <= Rg + 20]; ev = []
for ck, n, rc in near:
    a = [0, 0]
    for t, xy, segs in tracks:
        dist = np.hypot(*(xy - ck).T); far = np.flatnonzero(dist >= D_FAR); nr = np.flatnonzero(dist <= D_NEAR)
        if not len(nr) or not len(far) or far[0] > nr[0]: continue
        i0 = far[far < nr[0]][-1]; cr = [sg for sg in segs if sg[0] > i0 and np.hypot(*(sg[2] - ck)) <= R_X]
        i1 = cr[0][0] if cr else nr[0] + int(np.argmin(dist[nr[0]:]))
        if t[i1] - t[i0] < MIN_T: continue
        a[0 if cr else 1] += 1
    ev.append(dict(n_segments=n, r=round(rc, 1), cross=a[0], no_cross=a[1]))
res = dict(file=fn, fixed_centre=FIX, centre_abs=[round(float(ctr[0] + x0), 2), round(float(ctr[1] + y0), 2)], bbox_abs=[round(float(x0), 1), round(float(y0), 1), round(float(x0 + W * res_), 1), round(float(y0 + H * res_), 1)], area_m=[round(W * res_), round(H * res_)], drivable_share=round(float(drv.mean()), 3),
           roundabout=dict(centre_local=[round(float(ctr[0]), 1), round(float(ctr[1]), 1)], R=round(float(Rg), 1), tangential_angle_coverage_of_36=int(cov),
                           drivable_share_inside_island=None if island_drv is None else round(island_drv, 3), drivable_share_on_ring=round(ring_drv, 3)),
           bikes=int(bikes.trackID.nunique()), bike_classes=cls, crossing_segments=len(seg_all), clusters_all=[dict(n=c[1], r=round(c[2], 1)) for c in Cn],
           crosswalks_near=ev, events=sum(e['cross'] + e['no_cross'] for e in ev), cross=sum(e['cross'] for e in ev), no_cross=sum(e['no_cross'] for e in ev))
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(6, 6)); ax.imshow(drv.T, origin='lower', extent=[0, W * res_, 0, H * res_], cmap='Greys', alpha=0.6)
ax.add_patch(plt.Circle(ctr, Rg, fill=False, color='tab:blue')); ax.add_patch(plt.Circle(ctr, Rg + 20, fill=False, color='tab:blue', ls='--'))
for ck, n, rc in Cn: ax.plot(*ck, 'o', color='tab:red' if rc <= Rg + 20 else 'tab:orange'); ax.annotate(str(n), ck, fontsize=7)
ax.set_title(fn[:50], fontsize=7); ax.set_aspect('equal'); fig.savefig(os.path.join(out, ('c1f_' if FIX else 'c1_') + fn.replace(' ', '_')[:40] + '.png'), dpi=110); plt.close(fig)
json.dump(res, open(os.path.join(out, ('c1f_' if FIX else 'c1_') + fn.replace(' ', '_')[:60] + '.json'), 'w'), indent=1); print(json.dumps(res))

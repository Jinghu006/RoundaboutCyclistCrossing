"""Figure 4 (paper, Section 6), step 1: site layout for one varieD recording.
Same geometry as c1_census.py (unchanged thresholds): drivable area = 0.5 m raster of motor-vehicle footprints,
roundabout centre (or a fixed centre from another view), crosswalk centres = clusters of crossing-segment midpoints.
Saves only the raster, the ring and the crosswalk centres (absolute coordinates); no trajectories.
Usage: f_site_maps.py <varieD dir> <out dir> <csv name> <tag> [fixed x,y,R]"""
import sys, os
import numpy as np, pandas as pd
from scipy import ndimage
vd, out, fn, tag = sys.argv[1:5]
FIX = [float(v) for v in sys.argv[5].split(',')] if len(sys.argv) > 5 else None
R_CL, N_CL = 7.0, 10
C = ['trackID', 'type', 'time', 'x_c', 'y_c', 'v', 'v_x', 'v_y', 'x_fl', 'y_fl', 'x_fr', 'y_fr', 'x_rr', 'y_rr', 'x_rl', 'y_rl']
d = pd.read_csv(os.path.join(vd, fn), usecols=C)
x0, y0 = np.floor(d.x_c.min()) - 5, np.floor(d.y_c.min()) - 5
for c in C[3:]:
    if c.startswith('x'): d[c] -= x0
    elif c.startswith('y'): d[c] -= y0
mv = d[d.type.isin(['Car', 'Medium Vehicle', 'Heavy Vehicle', 'Bus'])].iloc[::3]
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
if FIX:
    ctr = np.array([FIX[0] - x0, FIX[1] - y0]); Rg = FIX[2]
else:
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
mids = []
for tid, g in d[d.type == 'Bicycle'].groupby('trackID'):
    g = g.sort_values('time'); xy = g[['x_c', 'y_c']].values; dd = xy - ctr; r = np.hypot(*dd.T); ind = indrv(xy)
    inring = ind & (np.abs(r - Rg) <= 4); swept = 0.0
    if inring.sum() > 1:
        a = np.unwrap(np.arctan2(dd[:, 1], dd[:, 0]))[inring]; swept = np.degrees(a.max() - a.min())
    if swept >= 20: continue
    t = g.time.values; ins = ind & (r > Rg + 4)
    e = np.flatnonzero(np.diff(np.r_[0, ins.astype(int), 0]))
    for st, en in zip(e[::2], e[1::2]):
        if t[en - 1] - t[st] >= 0.5: mids.append(xy[st:en].mean(0))
mids = np.array(mids).reshape(-1, 2); alive = np.ones(len(mids), bool); Cn = []
while alive.any():
    Pm = mids[alive]; idx = np.flatnonzero(alive); Dm = np.hypot(*(Pm[:, None] - Pm[None]).transpose(2, 0, 1))
    k = (Dm <= R_CL).sum(1); j = int(np.argmax(k))
    if k[j] < N_CL: break
    memb = idx[Dm[j] <= R_CL]; ck = np.median(mids[memb], 0); alive[memb] = False; Cn.append(ck)
near = np.array([c for c in Cn if np.hypot(*(c - ctr)) <= Rg + 20]).reshape(-1, 2)
np.savez_compressed(os.path.join(out, f'f_sitemap_{tag}.npz'), drv=drv.astype(np.uint8), origin=np.array([x0, y0]), res=res_,
                    centre=ctr + [x0, y0], R=Rg, crosswalks=near + [x0, y0])
print(tag, 'R', round(float(Rg), 1), 'centre', np.round(ctr + [x0, y0], 1), 'crosswalks', len(near), np.round(np.hypot(*(near - ctr).T), 1))

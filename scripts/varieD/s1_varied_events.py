"""S1 (supplement 2026-11-30), step 1: varieD approach events with K, K+R, K+M features and exiting-vehicle
speeds, one file per call. Geometry, crossing segments, crosswalk clustering and events follow c1_census.py
unchanged (same thresholds), so event counts must match the census. Substitutes for the missing map (fixed in
the supplement S1.2): lane direction = axial mean of motor-vehicle headings within 5 m of the crosswalk centre
(K+M skipped for that crosswalk if < 20 vehicles); drivable area = the census raster (signed distances by
Euclidean distance transform). Speed v and tangential acceleration a_tan come from the data provider, as in openDD.
Per-event output goes to a local cache outside the shared folders (varieD terms); only counts are printed."""
import sys, os, json, pickle
import numpy as np, pandas as pd
from scipy import ndimage
vd, cache_dir, fn, site = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
FIX = [float(v) for v in sys.argv[5].split(',')] if len(sys.argv) > 5 else None
D_FAR, D_NEAR, R_CL, N_CL, R_X, MIN_T = 30.0, 12.0, 7.0, 10, 7.0, 0.33
DS = [25, 20, 15, 12, 10]; CL = ['Car', 'Medium Vehicle', 'Heavy Vehicle', 'Bus']
C = ['trackID', 'type', 'time', 'x_c', 'y_c', 'v', 'v_x', 'v_y', 'a_tan', 'x_fl', 'y_fl', 'x_fr', 'y_fr', 'x_rr', 'y_rr', 'x_rl', 'y_rl']
d = pd.read_csv(os.path.join(vd, fn), usecols=C)
x0, y0 = np.floor(d.x_c.min()) - 5, np.floor(d.y_c.min()) - 5
for c in C[3:]:
    if c.startswith('x'): d[c] -= x0
    elif c.startswith('y'): d[c] -= y0
mv = d[d.type.isin(CL)].iloc[::3]
res_ = 0.5; W = int(np.ceil(d.x_c.max() / res_)) + 20; H = int(np.ceil(d.y_c.max() / res_)) + 20
P = [mv[['x_c', 'y_c']].values]
cor = [('x_fl', 'y_fl'), ('x_fr', 'y_fr'), ('x_rr', 'y_rr'), ('x_rl', 'y_rl')]
for i in range(4):
    a = mv[list(cor[i])].values; b = mv[list(cor[(i + 1) % 4])].values; P += [a, (a + b) / 2, (a + mv[['x_c', 'y_c']].values) / 2]
P = np.vstack(P); P = P[~np.isnan(P).any(1)]
ix = np.clip((P[:, 0] / res_).astype(int), 0, W - 1); iy = np.clip((P[:, 1] / res_).astype(int), 0, H - 1)
cnt = np.zeros((W, H), int); np.add.at(cnt, (ix, iy), 1)
drv = ndimage.binary_closing(cnt >= 3, iterations=2); drv = ndimage.binary_opening(drv, iterations=1)
din = ndimage.distance_transform_edt(drv) * res_; dout = ndimage.distance_transform_edt(~drv) * res_
def cell(p): return min(max(int(p[0] / res_), 0), W - 1), min(max(int(p[1] / res_), 0), H - 1)
def sdist(p): i, j = cell(p); return float(din[i, j]) if drv[i, j] else -float(dout[i, j])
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
bikes = d[d.type == 'Bicycle']; tracks = []
for tid, g in bikes.groupby('trackID'):
    g = g.sort_values('time'); xy = g[['x_c', 'y_c']].values; dd = xy - ctr; r = np.hypot(*dd.T); ind = indrv(xy)
    inring = ind & (np.abs(r - Rg) <= 4); swept = 0.0
    if inring.sum() > 1:
        a = np.unwrap(np.arctan2(dd[:, 1], dd[:, 0]))[inring]; swept = np.degrees(a.max() - a.min())
    c = 'RING' if swept >= 60 else ('PARTIAL' if swept >= 20 else 'OUTSIDE')
    if c != 'OUTSIDE': continue
    t = g.time.values; ins = ind & (r > Rg + 4); segs = []
    e = np.flatnonzero(np.diff(np.r_[0, ins.astype(int), 0]))
    for st, en in zip(e[::2], e[1::2]):
        if t[en - 1] - t[st] < 0.5: continue
        segs.append((st, en, xy[st:en].mean(0), float(np.hypot(*np.diff(xy[st:en], axis=0).T).sum())))
    tracks.append((tid, t, xy, g.v.values, g.a_tan.values, segs))
seg_all = [sg for tr in tracks for sg in tr[5]]; mids = np.array([sg[2] for sg in seg_all]).reshape(-1, 2)
alive = np.ones(len(mids), bool); Cn = []
while alive.any():
    Pm = mids[alive]; idx = np.flatnonzero(alive); Dm = np.hypot(*(Pm[:, None] - Pm[None]).transpose(2, 0, 1))
    k = (Dm <= R_CL).sum(1); j = int(np.argmax(k))
    if k[j] < N_CL: break
    memb = idx[Dm[j] <= R_CL]; ck = np.median(mids[memb], 0); alive[memb] = False; Cn.append((ck, int(len(memb)), float(np.hypot(*(ck - ctr)))))
near = [c for c in Cn if c[2] <= Rg + 20]
# motor vehicles near each crosswalk: lane axis (K+M) and exiting speeds (time budget)
mvf = d[d.type.isin(CL)]
rows, vspeed, info = [], [], []
for ci, (ck, n, rc) in enumerate(near):
    box = mvf[(np.abs(mvf.x_c - ck[0]) <= 20) & (np.abs(mvf.y_c - ck[1]) <= 20)]
    close = box[(np.hypot(box.x_c - ck[0], box.y_c - ck[1]) <= 5) & (np.hypot(box.v_x, box.v_y) > 1)]
    nveh = int(close.trackID.nunique()); th = None
    if nveh >= 20:
        ang = np.arctan2(close.v_y.values, close.v_x.values); m2 = np.angle(np.mean(np.exp(2j * ang))) / 2
        th = np.array([np.cos(m2), np.sin(m2)])
        if (ctr - ck) @ th < 0: th = -th
    nh = None if th is None else np.array([-th[1], th[0]]); hw = sdist(ck)
    nv = 0
    for oid, g in box.groupby('trackID'):
        g = g.sort_values('time'); xy = g[['x_c', 'y_c']].values; dist = np.hypot(*(xy - ck).T); j = int(np.argmin(dist))
        if dist[j] > 6.0 or j == 0: continue
        rr = np.hypot(*(xy - ctr).T)
        if rr[min(j + 3, len(rr) - 1)] - rr[max(j - 3, 0)] <= 0: continue
        up = np.flatnonzero(dist[:j] >= 15)
        if not len(up): continue
        vspeed.append(float(g.v.values[up[-1]])); nv += 1
    cnt_ev = [0, 0]
    for tid, t, xy, vv, aa, segs in tracks:
        dist = np.hypot(*(xy - ck).T); far = np.flatnonzero(dist >= D_FAR); nr = np.flatnonzero(dist <= D_NEAR)
        if not len(nr) or not len(far) or far[0] > nr[0]: continue
        i0 = far[far < nr[0]][-1]; cr = [sg for sg in segs if sg[0] > i0 and np.hypot(*(sg[2] - ck)) <= R_X]
        i1 = cr[0][0] if cr else nr[0] + int(np.argmin(dist[nr[0]:]))
        if t[i1] - t[i0] < MIN_T: continue
        cross = int(bool(cr)); cnt_ev[1 - cross] += 1
        T, X, Y, V, A, Dd = t[i0:i1 + 1], xy[i0:i1 + 1, 0], xy[i0:i1 + 1, 1], vv[i0:i1 + 1], aa[i0:i1 + 1], dist[i0:i1 + 1]
        for dsel in DS:
            hit = np.flatnonzero(Dd <= dsel)
            if not len(hit): continue
            i = int(hit[0])
            if cross and i >= len(T) - 1: continue
            j0 = max(0, int(np.searchsorted(T, T[i] - 0.5))); jm = max(0, int(np.searchsorted(T, T[i] - 1.0)))
            hv = np.array([X[i] - X[j0], Y[i] - Y[j0]]); hv /= (np.linalg.norm(hv) + 1e-9)
            hp = np.array([X[jm+1] - X[jm], Y[jm+1] - Y[jm]]) if i > jm else hv
            to_c = np.array([ck[0] - X[i], ck[1] - Y[i]]); to_cn = to_c / (np.linalg.norm(to_c) + 1e-9)
            hrate = float(np.arctan2(hp[0]*hv[1] - hp[1]*hv[0], hp @ hv) / max(T[i] - T[jm], 0.1))
            K = [float(V[i]), float(A[i]), float(hv @ to_cn), float(abs(hv[0]*to_c[1] - hv[1]*to_c[0])), hrate]
            pos = np.array([X[i], Y[i]]); p = pos - ctr; rr_ = np.linalg.norm(p); pn = p / rr_; vel = hv * V[i]
            Rf = [float(vel @ pn), float((pn[0]*vel[1] - pn[1]*vel[0]) / rr_), float(rr_)]
            M = None
            if th is not None:
                q = pos - ck; u = float(q @ th); w = float(q @ nh); sgn = 1.0 if w >= 0 else -1.0
                M = [u, abs(w), float(hv @ (-sgn * nh)), float(hv @ th), sdist(pos), hw]
            rows.append(dict(rdb=site, file=fn, cw=f'{fn}_{ci}', cyc=f'{fn}_{tid}', d=dsel, y=cross, K=K, R=Rf, M=M, T=float(T[-1] - T[i])))
    info.append(dict(r=round(rc, 1), cross=cnt_ev[0], no_cross=cnt_ev[1], n_vehicles_5m=nveh, km_available=th is not None, exiting_vehicles=nv))
os.makedirs(cache_dir, exist_ok=True)
pickle.dump(dict(rows=rows, v15=vspeed, info=info), open(os.path.join(cache_dir, 's1_' + fn[:50].replace(' ', '_') + '.pkl'), 'wb'))
print(json.dumps(dict(file=fn, site=site, R=round(float(Rg), 1), crosswalks=info, events=sum(i['cross'] + i['no_cross'] for i in info),
                      cross=sum(i['cross'] for i in info), rows=len(rows), exiting_vehicles=len(vspeed))))

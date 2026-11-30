"""K1-1: roundabout geometry from openDD map sqlite.
Ring = largest strongly connected component of the lane successor graph.
Entry lanes: non-ring lanes with a ring successor. Exit lanes: non-ring lanes with a ring predecessor.
Outputs geometry JSON and an overlay plot on the geo-referenced image."""
import sqlite3, json, sys, os, glob, ast
import numpy as np
from shapely import wkt
from shapely.geometry import Point, MultiLineString
from shapely.ops import unary_union
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

def world_file(path):
    v = [float(x) for x in open(path).read().split()]
    A, D, B, E, C, F = v
    M = np.array([[A, B], [D, E]]); return M, np.array([C, F])

def to_px(xy, M, o):
    return (np.linalg.inv(M) @ (np.asarray(xy) - o).T).T

def scc(nodes, succ):
    index, low, st, on, out, i = {}, {}, [], set(), [], [0]
    sys.setrecursionlimit(10000)
    def visit(v):
        index[v] = low[v] = i[0]; i[0] += 1; st.append(v); on.add(v)
        for w in succ.get(v, []):
            if w not in index: visit(w); low[v] = min(low[v], low[w])
            elif w in on: low[v] = min(low[v], index[w])
        if low[v] == index[v]:
            comp = []
            while True:
                w = st.pop(); on.discard(w); comp.append(w)
                if w == v: break
            out.append(comp)
    for v in nodes:
        if v not in index: visit(v)
    return out

def geometry(rdir):
    rdb = os.path.basename(rdir)
    c = sqlite3.connect(f'file:{rdir}/map_{rdb}/map_{rdb}.sqlite?mode=ro', uri=True)
    lanes, succ, pred, areas = {}, {}, {}, {}
    for i, typ, g, s, p, at in c.execute(f'select id,type,geometry,successors,predecessors,areaType from "{rdb}"'):
        if typ == 'trafficLane':
            lanes[i] = wkt.loads(g)
            succ[i] = ast.literal_eval(s) if s else []
            pred[i] = ast.literal_eval(p) if p else []
        elif typ == 'area':
            areas.setdefault(at, []).append(wkt.loads(g))
    comps = sorted(scc(list(lanes), succ), key=len, reverse=True)
    ring = set(comps[0])
    ring_geom = unary_union([lanes[i] for i in ring])
    pts = np.vstack([np.asarray(lanes[i].coords) for i in ring])
    ctr = pts.mean(0)
    r = np.linalg.norm(pts - ctr, axis=1)
    entries = [i for i in lanes if i not in ring and any(s in ring for s in succ[i])]
    exits = [i for i in lanes if i not in ring and any(p in ring for p in pred[i])]
    def ang(i, end):
        xy = np.asarray(lanes[i].coords)[-1 if end else 0]
        return float(np.degrees(np.arctan2(*(xy - ctr)[::-1])))
    g = dict(rdb=rdb, n_lanes=len(lanes), n_ring_lanes=len(ring), other_sccs=[len(x) for x in comps[1:] if len(x) > 1],
             center=ctr.tolist(), ring_radius_median=float(np.median(r)), ring_radius_min=float(r.min()), ring_radius_max=float(r.max()),
             ring_lanes=sorted(ring), entries={str(i): ang(i, True) for i in entries},
             exits={str(i): ang(i, False) for i in exits}, area_types={k: len(v) for k, v in areas.items()})
    return g, lanes, ring, areas, entries, exits

if __name__ == '__main__':
    root, outdir = sys.argv[1], sys.argv[2]
    allg = {}
    for rdir in sorted(glob.glob(os.path.join(root, 'rdb*'))):
        g, lanes, ring, areas, entries, exits = geometry(rdir); rdb = g['rdb']; allg[rdb] = g
        print(rdb, {k: g[k] for k in ['n_lanes', 'n_ring_lanes', 'other_sccs', 'ring_radius_median', 'ring_radius_min', 'ring_radius_max', 'area_types']},
              'entries', len(entries), 'exits', len(exits), flush=True)
        imgd = os.path.join(rdir, f'geo-referenced_images_{rdb}')
        wf = glob.glob(os.path.join(imgd, '*.pgw')) + glob.glob(os.path.join(imgd, '*.tfw'))
        M, o = world_file(wf[0]); img = plt.imread(os.path.join(imgd, f'{rdb}.png'))
        fig, ax = plt.subplots(figsize=(10, 10)); ax.imshow(img)
        for i, ln in lanes.items():
            p = to_px(np.asarray(ln.coords), M, o)
            col = 'red' if i in ring else ('lime' if i in entries else ('cyan' if i in exits else 'yellow'))
            ax.plot(p[:, 0], p[:, 1], color=col, lw=1.5)
        cp = to_px(np.array([g['center']]), M, o)[0]; ax.plot(*cp, 'w+', ms=15)
        ax.set_title(f'{rdb}: ring red, entry green, exit cyan, other yellow'); ax.axis('off')
        fig.savefig(os.path.join(outdir, f'k1_1_geometry_{rdb}.png'), dpi=80, bbox_inches='tight'); plt.close(fig)
    json.dump(allg, open(os.path.join(outdir, 'k1_1_geometry.json'), 'w'), indent=1)

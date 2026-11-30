"""K1-0 inventory: per roundabout, tables, duration, objects per class (openDD v3)."""
import sqlite3, sys, json, os, glob
root = sys.argv[1]; out = sys.argv[2]
res = {}
pat = sys.argv[3] if len(sys.argv) > 3 else 'rdb*'
for db in sorted(glob.glob(os.path.join(root, pat, 'trajectories_rdb*_v3.sqlite'))):
    rdb = os.path.basename(os.path.dirname(db))
    c = sqlite3.connect(f'file:{db}?mode=ro', uri=True)
    tabs = [r[0] for r in c.execute("select name from sqlite_master where type='table'")]
    cls = {}; dur = 0.0; bike_tabs = 0
    for t in tabs:
        dur += c.execute(f"select max(TIMESTAMP)-min(TIMESTAMP) from '{t}'").fetchone()[0] or 0
        for k, n in c.execute(f"select CLASS, count(distinct OBJID) from '{t}' group by CLASS"):
            cls[k] = cls.get(k, 0) + n
            if k == 'Bicycle' and n: bike_tabs += 1
    res[rdb] = dict(tables=len(tabs), hours=round(dur/3600, 2), classes=cls, tables_with_bicycles=bike_tabs)
    print(rdb, res[rdb], flush=True)
json.dump(res, open(out, 'w'), indent=1)

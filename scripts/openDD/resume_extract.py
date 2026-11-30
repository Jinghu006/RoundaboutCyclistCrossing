"""Resumable extraction of one member from a zip into a file (append-only; no deletes).
Usage: resume_extract.py ZIP MEMBER OUTFILE [seconds]"""
import zipfile, sys, os, time
z, member, out = sys.argv[1:4]; budget = float(sys.argv[4]) if len(sys.argv) > 4 else 150
t0 = time.time()
done = os.path.getsize(out) if os.path.exists(out) else 0
with zipfile.ZipFile(z) as zf:
    total = zf.getinfo(member).file_size
    if done >= total:
        print('complete', done, total); sys.exit(0)
    with zf.open(member) as src, open(out, 'ab') as dst:
        skip = done
        while skip:
            skip -= len(src.read(min(skip, 1 << 24)))
        while time.time() - t0 < budget:
            buf = src.read(1 << 22)
            if not buf: break
            dst.write(buf); done += len(buf)
print('progress', done, total, f'{100*done/total:.1f}%')

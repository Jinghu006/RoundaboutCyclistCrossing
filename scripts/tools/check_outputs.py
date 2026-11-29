"""Refuse commits that would leak per-record data.

Checks the files staged in git (or, with --all, every tracked or untracked
non-ignored file) for:
  - forbidden extensions (.npy, .npz, .csv, .pkl, .parquet, .sqlite, .db);
  - JSON files containing any key that starts with an underscore.
Exit code 1 if anything is found.
"""
import json
import subprocess
import sys

FORBIDDEN_EXT = (".npy", ".npz", ".csv", ".pkl", ".parquet", ".sqlite", ".db")


def staged_files(all_files):
    if all_files:
        cmd = ["git", "ls-files", "--cached", "--others", "--exclude-standard"]
    else:
        cmd = ["git", "diff", "--cached", "--name-only", "--diff-filter=ACMR"]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    return [p for p in out.splitlines() if p]


def underscore_keys(obj, path=""):
    found = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            here = f"{path}.{k}" if path else str(k)
            if str(k).startswith("_"):
                found.append(here)
            found.extend(underscore_keys(v, here))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            found.extend(underscore_keys(v, f"{path}[{i}]"))
    return found


def main():
    problems = []
    for p in staged_files("--all" in sys.argv):
        low = p.lower()
        if low.endswith(FORBIDDEN_EXT):
            problems.append(f"{p}: per-record file type")
        elif low.endswith(".json"):
            try:
                with open(p, encoding="utf-8") as f:
                    keys = underscore_keys(json.load(f))
            except (OSError, ValueError) as e:
                problems.append(f"{p}: cannot parse ({e})")
                continue
            if keys:
                problems.append(f"{p}: underscore fields {keys[:5]}")
    if problems:
        print("check_outputs: refused")
        for line in problems:
            print("  " + line)
        return 1
    print("check_outputs: ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())

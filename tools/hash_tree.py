"""Write SHA-256 hashes of every file under a directory to a JSON file.

Usage:
    python tools/hash_tree.py <directory> <out.json> [--exclude-dir NAME ...]
    python tools/hash_tree.py --compare <before.json> <after.json>

Used by the audit to prove that ``runs/full`` is unchanged and to record the
source revision (there is no Git on the machine the study ran on).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def hash_tree(root: Path, exclude_dirs: set[str]) -> dict[str, str]:
    out = {}
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(root)
        if any(part in exclude_dirs for part in rel.parts[:-1]):
            continue
        out[rel.as_posix()] = sha256(p)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("paths", nargs=2)
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--exclude-dir", action="append", default=[])
    a = ap.parse_args(argv)
    if a.compare:
        before = json.loads(Path(a.paths[0]).read_text())["files"]
        after = json.loads(Path(a.paths[1]).read_text())["files"]
        changed = sorted(k for k in before if k in after and before[k] != after[k])
        missing = sorted(set(before) - set(after))
        added = sorted(set(after) - set(before))
        print(f"files before {len(before)}, after {len(after)}; changed {len(changed)}, "
              f"missing {len(missing)}, added {len(added)}")
        for label, items in (("changed", changed), ("missing", missing), ("added", added)):
            for k in items:
                print(f"  {label}: {k}")
        return 0 if not (changed or missing or added) else 1
    root = Path(a.paths[0])
    files = hash_tree(root, set(a.exclude_dir))
    Path(a.paths[1]).parent.mkdir(parents=True, exist_ok=True)
    Path(a.paths[1]).write_text(json.dumps({"root": root.as_posix(), "n_files": len(files),
                                            "files": files}, indent=1))
    print(f"hashed {len(files)} files under {root} -> {a.paths[1]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

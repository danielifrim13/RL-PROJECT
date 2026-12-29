"""Compare the checkpoints and scores of two convergence runs (e.g. resumed vs uninterrupted).

Usage:  python tools/compare_checkpoints.py <run_a> <run_b>
Exit code 0 when every checkpoint array (theta, Adam moments, step, validation log)
and every score array is bit-identical.
"""
import sys
from pathlib import Path

import numpy as np


def main(a, b):
    a, b = Path(a), Path(b)
    fa = sorted(p.name for p in (a / "checkpoints").glob("*.npz"))
    fb = sorted(p.name for p in (b / "checkpoints").glob("*.npz"))
    if fa != fb:
        print("checkpoint file lists differ")
        return 1
    bad = 0
    for name in fa:
        with np.load(a / "checkpoints" / name) as za, np.load(b / "checkpoints" / name) as zb:
            for k in ("theta", "m1", "m2", "step", "val_log"):
                if not np.array_equal(za[k], zb[k]):
                    print(f"DIFF {name}:{k}")
                    bad += 1
    with np.load(a / "scores.npz") as sa, np.load(b / "scores.npz") as sb:
        for k in sa.files:
            if not np.array_equal(sa[k], sb[k]):
                print(f"DIFF scores:{k}")
                bad += 1
    print(f"compared {len(fa)} checkpoints and scores: {'identical' if bad == 0 else f'{bad} differences'}")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:3]))

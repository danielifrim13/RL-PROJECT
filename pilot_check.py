"""Exploratory check of the pilot discrepancy within this implementation.

The starter archive (pilot code and arrays) was not available, so the pilot
cannot be replayed and no pilot weights can be scored.  This script instead
varies, inside this implementation, the protocol factors that differ between
the pilot and the full study, and reports how much each moves ARI and RMSE of P
(and G) at B = 12, sigma = 0.8:

* learning rate (pilot P 0.04; full study P 0.08; G 0.12 in both),
* updates per fit (pilot 100; full study 150),
* number of fits averaged (pilot 3; full study 10),
* evaluation bank (full study: the matched 1,000-matrix test bank; pilot: an
  independent high-noise bank of 512 matrices, here an independently seeded bank
  from this simulator, not the pilot's bank).

Training uses this implementation's seed scheme; the pilot's seeds 100-102,
30000 and 50000 belong to the starter's generator and cannot be reproduced here.
Nothing in runs/full is written or re-selected; results are exploratory.

Usage:  python pilot_check.py runs/full --out runs/audit_v1/pilot_check
"""
from __future__ import annotations

import argparse
import json
import time
from itertools import combinations
from pathlib import Path

import numpy as np

import analyze as A
import experiment as E
import study

PILOT = A.PILOT if hasattr(A, "PILOT") else None
INDEPENDENT_SPLIT_EXTRA = (77,)  # an extra spawn-key level => disjoint from train/validation/test streams


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    run, out = Path(a.run), Path(a.out)
    if run.resolve() in out.resolve().parents or run.resolve() == out.resolve():
        raise SystemExit("output must not be inside the source run")
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    man = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    cfg = man["config"]
    root = int(cfg["root_seed"])
    B = 12
    with np.load(run / "cases.npz") as z:
        keys = ("a", "z", "b", "eps", "init", "hold", "u", "c", "ids")
        test = {k: z[f"test_{k}"] for k in keys}
    indep = E.make_bank(root, E.SPLIT_TEST, range(512), extra=INDEPENDENT_SPLIT_EXTRA,
                        user_sd=cfg["simulator"]["user_sd"])
    with np.load(run / "weights.npz") as w:
        weights = {k: w[k] for k in w.files}
    feats = E.feature_indices(cfg["estimator"]["features"])

    def train(obj, lr, phase, rep, updates):
        scfg = dict(cfg, updates=updates)
        spec = study.make_spec(scfg, obj, B, lr, phase, rep, "main")
        th, _ = E.train_policy(spec)
        return th

    def score(theta, bank_, sigma):
        tr = E.evaluate_learned(theta, feats, "adaptive", bank_, B, sigma)
        return tr.rmse[-1], tr.ari[-1]

    configs = []
    # P: the full study's fits (lr 0.08, 150 updates, 10 final seeds), and the same seeds at 100 updates
    configs.append(("P", "full study: lr 0.08, 150 upd, 10 final fits", 0.08, 150, E.PHASE_FINAL, range(10), "saved"))
    configs.append(("P", "lr 0.08, 100 upd, 10 final fits", 0.08, 100, E.PHASE_FINAL, range(10), "train"))
    configs.append(("P", "lr 0.04, 150 upd, 3 screening fits", 0.04, 150, E.PHASE_SCREEN, range(3), "saved"))
    configs.append(("P", "lr 0.04, 100 upd, 3 screening fits (pilot-like)", 0.04, 100, E.PHASE_SCREEN, range(3), "train"))
    configs.append(("P", "lr 0.04, 100 upd, 10 final-seed fits", 0.04, 100, E.PHASE_FINAL, range(10), "train"))
    configs.append(("G", "full study: lr 0.12, 150 upd, 10 final fits", 0.12, 150, E.PHASE_FINAL, range(10), "saved"))
    configs.append(("G", "lr 0.12, 100 upd, 3 screening fits (pilot-like)", 0.12, 100, E.PHASE_SCREEN, range(3), "train"))

    rows, per_fit = [], []
    for pol, label, lr, upd, phase, reps, src in configs:
        obj = "rmse" if pol == "P" else "ari"
        res = {"matched": {"rmse": [], "ari": []}, "independent": {"rmse": [], "ari": []}}
        for rep in reps:
            if src == "saved":
                key = (f"main__B{B}__{obj}__r{rep}" if phase == E.PHASE_FINAL
                       else f"screen__B{B}__{obj}__lr{lr}__r{rep}")
                th = weights[key]
            else:
                th = train(obj, lr, phase, rep, upd)
            for bname, bank_ in (("matched", test), ("independent", indep)):
                r, ar = score(th, bank_, 0.8)
                res[bname]["rmse"].append(r)
                res[bname]["ari"].append(ar)
                per_fit.append(dict(policy=pol, config=label, replicate=rep, bank=bname,
                                    rmse_sigma08=float(r.mean()), ari_sigma08=float(ar.mean())))
        for bname in ("matched", "independent"):
            ari = np.array(res[bname]["ari"])
            rm = np.array(res[bname]["rmse"])
            rows.append(dict(policy=pol, config=label, bank=bname, n_fits=ari.shape[0], n_matrices=ari.shape[1],
                             ari_sigma08=float(ari.mean()), rmse_sigma08=float(rm.mean()),
                             ari_per_fit=";".join(f"{x:.4f}" for x in ari.mean(axis=1)),
                             ari_matrix_se=float(ari.mean(axis=0).std(ddof=1) / np.sqrt(ari.shape[1]))))
        print(f"{pol} {label}: done", flush=True)

    # spread of 3-fit averages among the full study's 10 P fits
    p10 = np.array([r["ari_sigma08"] for r in per_fit if r["policy"] == "P" and r["bank"] == "matched"
                    and r["config"].startswith("full study")])
    subset_means = np.array([p10[list(c)].mean() for c in combinations(range(10), 3)])
    summary = {
        "label": "EXPLORATORY pilot-discrepancy check (starter archive unavailable)",
        "pilot_reference": {"ari_P_sigma08": 0.7091, "ari_G_sigma08": 0.7748},
        "full_study": {"ari_P_sigma08": float(p10.mean())},
        "three_fit_subsets_of_full_P": {"n": int(len(subset_means)), "min": float(subset_means.min()),
                                        "max": float(subset_means.max()),
                                        "share_at_or_above_pilot": float((subset_means >= 0.7091).mean())},
        "runtime_seconds": round(time.time() - t0, 1),
        "independent_bank": f"make_bank(root, split=2, ids 0..511, extra={INDEPENDENT_SPLIT_EXTRA})",
    }
    A.write_csv(out / "pilot_check.csv", rows)
    A.write_csv(out / "pilot_check_per_fit.csv", per_fit)
    (out / "pilot_check.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")

    L = ["# Pilot discrepancy: exploratory check within this implementation", "",
         "**The starter archive (`RL_Query_Lab.zip`) was not available.** The pilot could not be replayed, its "
         "arrays and weights could not be compared, and pilot and full-study weights could not be scored on a "
         "common bank. Those comparisons remain **unresolved**. Missing inputs do not show that the pilot is "
         "irreproducible.", "",
         "What this check does: it varies, inside this implementation, the protocol factors that differ between "
         "the pilot and the full study, and scores P and G at B = 12, sigma = 0.8. Training seeds follow this "
         "implementation's scheme (not the starter's 100–102); the independent bank is drawn from this simulator "
         "(not the pilot's seed 50000).", "",
         "| Policy | Configuration | Bank | Fits | ARI σ0.8 | RMSE σ0.8 | ARI per fit |", "|---|---|---|---:|---:|---:|---|"]
    for r in rows:
        L.append(f"| {r['policy']} | {r['config']} | {r['bank']} ({r['n_matrices']}) | {r['n_fits']} | "
                 f"{r['ari_sigma08']:.4f} | {r['rmse_sigma08']:.4f} | {r['ari_per_fit']} |")
    s = summary["three_fit_subsets_of_full_P"]
    L += ["", f"Pilot reference: ARI(P, 0.8) = 0.7091, ARI(G, 0.8) = 0.7748. Full study: ARI(P, 0.8) = "
          f"{summary['full_study']['ari_P_sigma08']:.4f}.", "",
          f"Among all {s['n']} averages of 3 of the full study's 10 P fits (matched bank), ARI(P, 0.8) ranges "
          f"{s['min']:.4f}–{s['max']:.4f}; the share at or above the pilot's 0.7091 is {s['share_at_or_above_pilot']:.3f}.",
          "", "Interpretation rules: these are single-implementation comparisons with few fits; they indicate "
          "which factors can move the number, not which factor caused the pilot difference.", ""]
    (out / "pilot_check.md").write_text("\n".join(L), encoding="utf-8")
    print(f"pilot check written to {out} in {summary['runtime_seconds']} s")


if __name__ == "__main__":
    main()

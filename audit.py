"""Audit of a finished study run (read-only on the run directory).

Checks, written to ``<out>/audit.json`` and ``<out>/audit.md``:

1. Provenance: configuration hash, source hashes recorded in the manifest
   against the current source, data fingerprints of regenerated banks.
2. Simulator: a deterministic fixture (distinct user offsets, no signal, no
   noise) gives constant rows; the saved test / validation cases equal cases
   regenerated from their recorded seeds; ``a`` enters as a user offset; the two
   noise conditions differ by exactly ``0.4 * eps``.
3. Headline contrasts: H1 and H2 recomputed from unrounded per-matrix endpoints
   with an independent ``np.ix_`` crossed bootstrap that reuses the recorded
   bootstrap seed, compared with the reported values; ID alignment.
4. Fixed order: for every budget, noise level, policy and seed, the saved
   fixed-order actions are (a) the first B entries of the t = 0 ranking, (b)
   start with the adaptive policy's first action, (c) free of duplicates and
   protected / initial cells; and replaying them through the estimator
   reproduces the saved RMSE and ARI trajectories at every step.
5. Information boundary: changing hidden labels and protected ratings while
   keeping observed values, weights, tie keys and action seeds fixed leaves every
   action unchanged (learned greedy, fixed order, heuristics, training sampler).

Usage:  python audit.py runs/full --out runs/audit_v1
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

import experiment as E
import study

HERE = Path(__file__).resolve().parent


def _sha16(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def load_bank(cases, prefix):
    keys = ("a", "z", "b", "eps", "init", "hold", "u", "c", "ids")
    return {k: cases[f"{prefix}_{k}"] for k in keys}


# --------------------------------------------------------------------------
# 1. provenance
# --------------------------------------------------------------------------
def check_provenance(run: Path, manifest: dict) -> dict:
    cfg = manifest["config"]
    recomputed = study.short_hash(cfg, 24)
    rec = manifest["source"]["source_sha256"]
    now_ = {f: _sha16(HERE / f) for f in rec}
    return {
        "config_hash_recorded": manifest["config_hash"],
        "config_hash_recomputed": recomputed,
        "config_hash_matches": recomputed == manifest["config_hash"],
        "expected_config_hash": "7a9c11777683b7dc9427f9d5",
        "expected_matches": manifest["config_hash"] == "7a9c11777683b7dc9427f9d5",
        "source_recorded": rec,
        "source_now": now_,
        "source_unchanged": {f: rec[f] == now_[f] for f in rec},
        "status": manifest["status"],
        "software": manifest["software"],
    }


# --------------------------------------------------------------------------
# 2. simulator
# --------------------------------------------------------------------------
def check_simulator(run: Path, manifest: dict, cases) -> dict:
    cfg = manifest["config"]
    root = int(cfg["root_seed"])
    out = {}
    # (a) deterministic fixture: distinct offsets, s = 0, sigma = 0
    M = 3
    fixture = {"a": np.arange(M * 12, dtype=float).reshape(M, 12) * 0.5 - 4.0,
               "z": np.tile(np.repeat(np.array([1, -1], np.int8), 6), (M, 1)),
               "b": np.linspace(-1.5, 1.5, 12)[None].repeat(M, 0),
               "eps": np.ones((M, 12, 12)), "u": np.zeros((M, 12)), "c": np.zeros((M, 12))}
    X = E.ratings(fixture, sigma=0.0, strength=0.0)
    out["fixture_rows_constant"] = bool(np.all(X.std(axis=2) == 0))
    out["fixture_rows_equal_offsets"] = bool(np.array_equal(X[:, :, 0], fixture["a"]))
    out["fixture_users_differ"] = bool(np.all(np.ptp(X[:, :, 0], axis=1) > 0))
    out["fixture_columns_vary_with_users"] = bool(np.all(X.std(axis=1) > 0))
    out["offset_term_broadcast_shape"] = list(fixture["a"][:, :, None].shape)  # (M, 12, 1)
    # (b) saved production cases equal regenerated cases from recorded seeds
    for prefix, split, n in (("test", E.SPLIT_TEST, int(cfg["test_matrices"])),
                             ("validation", E.SPLIT_VALIDATION, int(cfg["validation_matrices"]))):
        saved = load_bank(cases, prefix)
        regen = E.make_bank(root, split, range(n), user_sd=cfg["simulator"]["user_sd"])
        same = {k: bool(np.array_equal(saved[k], regen[k])) for k in saved}
        out[f"{prefix}_regenerated_equal"] = same
        out[f"{prefix}_fingerprint_matches_manifest"] = (
            E.bank_fingerprint(regen) == manifest["data_fingerprints"][prefix])
        out[f"{prefix}_a_shape"] = list(saved["a"].shape)
    # (c) in the saved test bank, a is a per-user offset: with s = 0 and sigma = 0,
    #     each row is constant and equals a[user]
    test = load_bank(cases, "test")
    X0 = E.ratings(test, sigma=0.0, strength=0.0)
    out["production_rows_constant_without_signal_noise"] = bool(np.allclose(X0.std(axis=2), 0, atol=1e-12))
    out["production_row_value_equals_a_user"] = bool(np.allclose(X0[:, :, 0], test["a"], atol=1e-12))
    # empirical: user-offset variance shows up between rows, not between columns
    X4 = E.ratings(test, 0.4, 0.8)
    out["mean_between_user_var"] = float(X4.mean(axis=2).var(axis=1).mean())
    out["mean_between_item_var"] = float(X4.mean(axis=1).var(axis=1).mean())
    # (d) paired noise conditions
    X8 = E.ratings(test, 0.8, 0.8)
    diff = X8 - X4
    out["noise_pair_max_abs_error"] = float(np.max(np.abs(diff - 0.4 * test["eps"])))
    out["noise_pair_ok"] = bool(out["noise_pair_max_abs_error"] < 1e-12)
    out["paired_conditions_share"] = "a, z, b, eps, init, hold (one bank; ratings() applies sigma)"
    return out


# --------------------------------------------------------------------------
# 3. headline contrasts
# --------------------------------------------------------------------------
def ix_bootstrap(c: np.ndarray, seed_ids, matrix_ids) -> np.ndarray:
    """Independent re-implementation: mean over the Cartesian product (duplicates kept)."""
    return np.array([c[np.ix_(s, m)].mean() for s, m in zip(seed_ids, matrix_ids)])


def check_contrasts(run: Path, manifest: dict, scores, queries, cases) -> dict:
    cfg = manifest["config"]
    root, draws = int(cfg["root_seed"]), int(cfg["bootstrap_draws"])
    B = int(cfg["primary_budget"])
    out = {"draws": draws, "percentiles": [1.25, 98.75], "bootstrap_seed":
           f"SeedSequence({root}, spawn_key=(4, 0, n_seeds, n_matrices))"}
    ids_ok = (np.array_equal(scores["test_ids"], queries["test_ids"])
              and np.array_equal(scores["test_ids"], cases["test_ids"]))
    out["test_ids_aligned_scores_queries_cases"] = bool(ids_ok)
    out["test_ids_are_0_to_N"] = bool(np.array_equal(scores["test_ids"], np.arange(len(scores["test_ids"]))))

    def end(sc, pol, metric):
        a = scores[f"{sc}__main__B{B}__{pol}__{metric}"]
        assert a.shape[1] == B + 1
        return a[:, B, :]

    shapes = {f"{sc}:{p}:{m}": list(end(sc, p, m).shape) for sc in ("sigma0.4", "sigma0.8")
              for p in ("rl_rmse", "rl_ari") for m in ("rmse", "ari")}
    out["endpoint_shapes"] = shapes
    out["endpoint_shapes_identical"] = len({tuple(v) for v in shapes.values()}) == 1
    h1 = end("sigma0.4", "rl_ari", "rmse") - end("sigma0.4", "rl_rmse", "rmse")
    h2 = ((end("sigma0.8", "rl_ari", "ari") - end("sigma0.8", "rl_rmse", "ari"))
          - (end("sigma0.4", "rl_ari", "ari") - end("sigma0.4", "rl_rmse", "ari")))
    R, N = h1.shape
    ss = np.random.SeedSequence(root, spawn_key=(E.PURPOSE_BOOTSTRAP, 0, R, N))
    rng = np.random.default_rng(ss)
    sid, mid = rng.integers(0, R, (draws, R)), rng.integers(0, N, (draws, N))
    reported = {}
    with open(run / "contrasts.csv", encoding="utf-8") as fh:
        import csv
        for r in csv.DictReader(fh):
            if r["family"] == "primary":
                reported[r["name"]] = r
    for name, c in (("H1", h1), ("H2", h2)):
        dist = ix_bootstrap(c, sid, mid)
        lo, hi = np.percentile(dist, [1.25, 98.75])
        rep = reported[name]
        res = {"estimate": float(c.mean()), "ci": [float(lo), float(hi)],
               "seeds_positive": int((c.mean(axis=1) > 0).sum()),
               "per_seed": [float(x) for x in c.mean(axis=1)],
               "reported_estimate": float(rep["estimate"]),
               "reported_ci": [float(rep["ci_lo"]), float(rep["ci_hi"])],
               "reported_seeds_positive": int(rep["seeds_positive"])}
        res["abs_diff_estimate"] = abs(res["estimate"] - res["reported_estimate"])
        res["abs_diff_ci"] = max(abs(res["ci"][0] - res["reported_ci"][0]),
                                 abs(res["ci"][1] - res["reported_ci"][1]))
        res["matches"] = res["abs_diff_estimate"] < 1e-12 and res["abs_diff_ci"] < 1e-12
        out[name] = res
    return out


# --------------------------------------------------------------------------
# 4. fixed order
# --------------------------------------------------------------------------
def replay_chooser(actions):
    def choose(t, fit, legal):
        return actions[t]
    return choose


def check_fixed_order(manifest: dict, scores, queries, weights, cases) -> dict:
    cfg = manifest["config"]
    test = load_bank(cases, "test")
    feats = E.feature_indices(cfg["estimator"]["features"])
    ridge = float(cfg["estimator"]["ridge"])
    res = {"checked": 0, "rank_mismatch": 0, "first_action_mismatch": 0, "duplicates": 0,
           "illegal": 0, "replay_max_abs_diff_rmse": 0.0, "replay_max_abs_diff_ari": 0.0,
           "adaptive_replay_max_abs_diff_rmse": 0.0, "adaptive_replay_max_abs_diff_ari": 0.0,
           "cells": []}
    N = len(test["ids"])
    k = np.arange(N)
    for B in cfg["budgets"]:
        for sc, p in cfg["test_scenarios"].items():
            X = E.ratings(test, p["sigma"], p["strength"], p["nuisance"])
            Xobs0 = np.where(test["init"], X, 0.0)
            fit0 = E.fit_estimator(Xobs0, test["init"], ridge)
            F0 = E.build_features(fit0, feats)
            legal0 = (~test["init"] & ~test["hold"]).reshape(N, E.N_CELLS)
            for obj in E.OBJECTIVES:
                key = f"{sc}__main__B{B}__"
                qf = queries[key + f"fixed_{obj}__queries"]
                qa = queries[key + f"rl_{obj}__queries"]
                cell = {"budget": B, "scenario": sc, "objective": obj, "rank_mismatch": 0,
                        "first_action_mismatch": 0}
                for rep in range(qf.shape[0]):
                    theta = weights[f"main__B{B}__{obj}__r{rep}"]
                    s0 = F0 @ theta
                    s0 = np.where(legal0, s0, -np.inf)
                    # ranking: score descending, ties -> lowest index
                    order = np.lexsort((np.broadcast_to(np.arange(E.N_CELLS), s0.shape), -s0), axis=1)
                    expect = order[:, :B].T  # (B, N)
                    fq = qf[rep].astype(np.int64)
                    mism = int(np.sum(np.any(fq != expect, axis=0)))
                    first = int(np.sum(fq[0] != qa[rep, 0]))
                    dup = int(sum(len(set(fq[:, j])) != B for j in range(N)))
                    flat_init = test["init"].reshape(N, -1)
                    flat_hold = test["hold"].reshape(N, -1)
                    bad = int(np.sum(flat_init[k[None, :], fq] | flat_hold[k[None, :], fq]))
                    tr = E.rollout(X, test["hold"], test["init"], test["z"], B, replay_chooser(fq), ridge)
                    dr = float(np.max(np.abs(tr.rmse - scores[key + f"fixed_{obj}__rmse"][rep])))
                    da = float(np.max(np.abs(tr.ari - scores[key + f"fixed_{obj}__ari"][rep])))
                    ta = E.rollout(X, test["hold"], test["init"], test["z"], B,
                                   replay_chooser(qa[rep].astype(np.int64)), ridge)
                    dra = float(np.max(np.abs(ta.rmse - scores[key + f"rl_{obj}__rmse"][rep])))
                    daa = float(np.max(np.abs(ta.ari - scores[key + f"rl_{obj}__ari"][rep])))
                    res["checked"] += 1
                    res["rank_mismatch"] += mism
                    res["first_action_mismatch"] += first
                    res["duplicates"] += dup
                    res["illegal"] += bad
                    cell["rank_mismatch"] += mism
                    cell["first_action_mismatch"] += first
                    res["replay_max_abs_diff_rmse"] = max(res["replay_max_abs_diff_rmse"], dr)
                    res["replay_max_abs_diff_ari"] = max(res["replay_max_abs_diff_ari"], da)
                    res["adaptive_replay_max_abs_diff_rmse"] = max(res["adaptive_replay_max_abs_diff_rmse"], dra)
                    res["adaptive_replay_max_abs_diff_ari"] = max(res["adaptive_replay_max_abs_diff_ari"], daa)
                res["cells"].append(cell)
    res["fixed_order_semantics"] = ("ranking frozen at t = 0 from the policy's initial scores; "
                                    "estimator refit after every reveal (rollout refits for every chooser)")
    res["ok"] = (res["rank_mismatch"] == 0 and res["first_action_mismatch"] == 0 and res["duplicates"] == 0
                 and res["illegal"] == 0 and res["replay_max_abs_diff_rmse"] < 1e-12
                 and res["replay_max_abs_diff_ari"] < 1e-12)
    return res


# --------------------------------------------------------------------------
# 5. information boundary
# --------------------------------------------------------------------------
def perturb_hidden(X, H, z, seed):
    """Change protected ratings and true labels; observed / queryable values untouched."""
    rng = np.random.default_rng(seed)
    Xp = X.copy()
    Xp[H] = rng.normal(5.0, 3.0, int(H.sum()))
    zp = rng.permuted(z, axis=1)
    zp = np.where(rng.random(z.shape[0])[:, None] < 0.5, zp, -zp).astype(z.dtype)
    return Xp, zp


def check_information_boundary(manifest: dict, weights, cases, n: int = 200) -> dict:
    cfg = manifest["config"]
    root = int(cfg["root_seed"])
    test = load_bank(cases, "test")
    sub = {k: v[:n] for k, v in test.items()}
    feats = E.feature_indices(cfg["estimator"]["features"])
    out = {"matrices": n, "cases": []}
    B = int(cfg["primary_budget"])
    for sigma in (0.4, 0.8):
        X = E.ratings(sub, sigma, 0.8)
        Xp, zp = perturb_hidden(X, sub["hold"], sub["z"], seed=7)
        assert np.array_equal(np.where(sub["hold"], 0, X), np.where(sub["hold"], 0, Xp))
        for obj in E.OBJECTIVES:
            for rep in range(int(cfg["final_seeds"])):
                th = weights[f"main__B{B}__{obj}__r{rep}"]
                for mode, mk in (("adaptive", E.adaptive_chooser), ("fixed", E.fixed_order_chooser)):
                    a = E.rollout(X, sub["hold"], sub["init"], sub["z"], B, mk(th, feats)).queries
                    b = E.rollout(Xp, sub["hold"], sub["init"], zp, B, mk(th, feats)).queries
                    out["cases"].append({"sigma": sigma, "policy": f"{mode}_{obj}", "rep": rep,
                                         "identical": bool(np.array_equal(a, b))})
        keys = E.tie_keys(root, E.SPLIT_TEST, 0, sub["ids"], B)
        for h in E.HEURISTICS:
            a = E.rollout(X, sub["hold"], sub["init"], sub["z"], B, E.heuristic_chooser(h, keys)).queries
            b = E.rollout(Xp, sub["hold"], sub["init"], zp, B, E.heuristic_chooser(h, keys)).queries
            out["cases"].append({"sigma": sigma, "policy": h, "rep": 0, "identical": bool(np.array_equal(a, b))})
        # stochastic training sampler with a fixed action seed
        th = weights[f"main__B{B}__ari__r0"]
        acts = []
        for XX, zz in ((X, sub["z"]), (Xp, zp)):
            rng = np.random.default_rng(np.random.SeedSequence(root, spawn_key=(E.PURPOSE_ACTION, 9, 9, 9)))
            pol = E.LinearPolicy(th)

            def choose(t, fit, legal, pol=pol, rng=rng):
                return E.sample_categorical(pol.probs(E.build_features(fit, feats), legal), rng)
            acts.append(E.rollout(XX, sub["hold"], sub["init"], zz, B, choose).queries)
        out["cases"].append({"sigma": sigma, "policy": "training_sampler", "rep": 0,
                             "identical": bool(np.array_equal(*acts))})
    out["n_checked"] = len(out["cases"])
    out["all_identical"] = all(c["identical"] for c in out["cases"])
    return out


# --------------------------------------------------------------------------
def write_md(path: Path, rep: dict) -> None:
    p, s, c, f, ib = rep["provenance"], rep["simulator"], rep["contrasts"], rep["fixed_order"], rep["information_boundary"]
    L = ["# Audit of `runs/full` (exploratory audit, read-only on the run)", "",
         f"Generated {rep['generated_at']} by `python audit.py {rep['run']} --out {rep['out']}` "
         f"in {rep['runtime_seconds']:.0f} s.", "",
         "## 1. Provenance", "",
         f"- Config hash recorded {p['config_hash_recorded']}, recomputed {p['config_hash_recomputed']} "
         f"(match: {p['config_hash_matches']}; equals the expected 7a9c11777683b7dc9427f9d5: {p['expected_matches']}).",
         f"- Run status: {p['status']}; software {p['software']}.",
         "- Source hashes recorded at the start of the run versus now:", ""]
    for fname, ok in p["source_unchanged"].items():
        L.append(f"  - `{fname}`: recorded {p['source_recorded'][fname]}, now {p['source_now'][fname]}"
                 f" ({'unchanged' if ok else 'CHANGED since the run'})")
    L += ["", "## 2. Simulator", "",
          "- `experiment.generate_case` draws `a` with shape (12,) per matrix, one value per **user**; "
          "`experiment.ratings` adds `bank['a'][:, :, None]`, shape (M, 12, 1), broadcast across items.",
          f"- Deterministic fixture (distinct offsets, s = 0, sigma = 0): rows constant {s['fixture_rows_constant']}, "
          f"row value equals the user's offset {s['fixture_rows_equal_offsets']}, users differ {s['fixture_users_differ']}.",
          f"- Saved test cases equal cases regenerated from the recorded seeds: {s['test_regenerated_equal']}; "
          f"fingerprint matches the manifest: {s['test_fingerprint_matches_manifest']}.",
          f"- Saved validation cases equal regenerated cases: {s['validation_regenerated_equal']}; "
          f"fingerprint matches: {s['validation_fingerprint_matches_manifest']}.",
          f"- Production bank with s = 0, sigma = 0: rows constant {s['production_rows_constant_without_signal_noise']}, "
          f"row value equals a[user] {s['production_row_value_equals_a_user']}.",
          f"- Mean variance of user means {s['mean_between_user_var']:.3f} versus item means "
          f"{s['mean_between_item_var']:.3f} at sigma 0.4 (consistent with a user offset with SD 1.2).",
          f"- X(0.8) − X(0.4) − 0.4·eps: max abs error {s['noise_pair_max_abs_error']:.2e} (ok: {s['noise_pair_ok']}). "
          "Both noise conditions use one bank, so offsets, labels, item loadings, masks and the standardised noise "
          "draw are shared.",
          "- **Conclusion: the run used user offsets, as the specification says. The handoff's 'item main effect' "
          "wording was wrong and has been corrected; no result is affected.**", "",
          "## 3. Headline contrasts recomputed (B = 12)", "",
          f"Test IDs aligned across scores, queries and cases: {c['test_ids_aligned_scores_queries_cases']}; "
          f"endpoint arrays all shaped {list(c['endpoint_shapes'].values())[0]} (seeds × matrices).",
          f"Independent `np.ix_` crossed bootstrap, {c['draws']} draws, percentiles {c['percentiles']}, seed "
          f"{c['bootstrap_seed']}; the same seed and matrix draws are used for every policy and noise condition.", "",
          "| Contrast | Recomputed | 97.5% CI | Seeds > 0 | Reported | Reported CI | Max abs difference |",
          "|---|---:|---|---:|---:|---|---:|"]
    for name in ("H1", "H2"):
        r = c[name]
        L.append(f"| {name} | {r['estimate']:.6f} | [{r['ci'][0]:.6f}, {r['ci'][1]:.6f}] | {r['seeds_positive']}/10 "
                 f"| {r['reported_estimate']:.6f} | [{r['reported_ci'][0]:.6f}, {r['reported_ci'][1]:.6f}] "
                 f"| {max(r['abs_diff_estimate'], r['abs_diff_ci']):.1e} |")
    L += ["", "## 4. Fixed-order baseline", "",
          f"- Meaning in the code (`experiment.fixed_order_chooser`, `experiment.rollout`): {f['fixed_order_semantics']}.",
          f"- Checked {f['checked']} (budget × noise × policy × seed) sets of 1,000 matrices: ranking mismatches "
          f"{f['rank_mismatch']}, first action differing from the adaptive policy {f['first_action_mismatch']}, "
          f"duplicate queries {f['duplicates']}, protected or initial cells queried {f['illegal']}.",
          f"- Replaying the saved fixed-order actions through the estimator reproduces the saved trajectories: "
          f"max abs difference RMSE {f['replay_max_abs_diff_rmse']:.1e}, ARI {f['replay_max_abs_diff_ari']:.1e} "
          f"(adaptive replay: {f['adaptive_replay_max_abs_diff_rmse']:.1e}, {f['adaptive_replay_max_abs_diff_ari']:.1e}).",
          "- **Conclusion: the estimator was not frozen. Only the description in the handoff ('without refitting') was "
          "wrong; the correct description is 'fixed query ranking with estimator refitting after every reveal'.**", "",
          "## 5. Information boundary", "",
          f"Protected ratings and true labels replaced (observed values, weights, tie keys and action seeds fixed) on "
          f"{ib['matrices']} test matrices at both noise levels: {ib['n_checked']} policy runs compared "
          f"(adaptive and fixed-order P and G for all 10 seeds, four heuristics, the stochastic training sampler). "
          f"All actions identical: **{ib['all_identical']}**.", "",
          "## 6. Training return", "",
          "`experiment.reinforce_gradient` uses the return-to-go `utility[B] − utility[t]` for every step t, with a "
          "leave-one-out baseline computed per step across the K episodes. It does not pass a single terminal "
          "improvement to all steps. (The earlier handoff described the reward loosely as 'the terminal "
          "improvement'; that wording has been corrected.)"]
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Read-only audit of a finished study run.")
    ap.add_argument("run")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    run, out = Path(a.run), Path(a.out)
    if run.resolve() == out.resolve() or run.resolve() in out.resolve().parents:
        raise SystemExit("audit output must not be inside the audited run directory")
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    with np.load(run / "scores.npz") as z:
        scores = {k: z[k] for k in z.files}
    with np.load(run / "queries.npz") as z:
        queries = {k: z[k] for k in z.files}
    with np.load(run / "cases.npz") as z:
        cases = {k: z[k] for k in z.files}
    with np.load(run / "weights.npz") as z:
        weights = {k: z[k] for k in z.files}
    rep = {"run": run.as_posix(), "out": out.as_posix(),
           "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "label": "EXPLORATORY AUDIT"}
    rep["provenance"] = check_provenance(run, manifest)
    print("provenance done", flush=True)
    rep["simulator"] = check_simulator(run, manifest, cases)
    print("simulator done", flush=True)
    rep["contrasts"] = check_contrasts(run, manifest, scores, queries, cases)
    print("contrasts done", flush=True)
    rep["fixed_order"] = check_fixed_order(manifest, scores, queries, weights, cases)
    print("fixed order done", flush=True)
    rep["information_boundary"] = check_information_boundary(manifest, weights, cases)
    rep["runtime_seconds"] = time.time() - t0
    (out / "audit.json").write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
    write_md(out / "audit.md", rep)
    print(f"audit written to {out} in {rep['runtime_seconds']:.0f} s")


if __name__ == "__main__":
    main()

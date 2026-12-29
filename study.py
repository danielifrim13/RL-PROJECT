"""Experiment runner: screening -> frozen selection -> final fits -> test scoring.

Usage
-----
    python study.py --config configs/smoke.json --out runs/smoke
    python study.py --config configs/full.json  --out runs/full
    python study.py --config configs/full.json  --out runs/full --resume

Every fit is cached under ``<out>/fits/<fit_id>.npz`` where ``fit_id`` hashes
the complete training specification (objective, budget, rate, phase, replicate,
variant, simulator, estimator, optimizer and root seed).  Every evaluation is
cached under ``<out>/evals``.  A restart with ``--resume`` reuses completed
work; a restart with a different configuration is refused.
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import datetime as _dt
import hashlib
import json
import platform
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

import experiment as E

HERE = Path(__file__).resolve().parent
SOURCE_FILES = ("experiment.py", "study.py", "analyze.py", "figures.py")

LEARNED = ("rl_rmse", "rl_ari", "fixed_rmse", "fixed_ari")
HYPOTHESES = {
    "H1": ("At B = primary budget and sigma = 0.4, H1 = RMSE(G) - RMSE(P) on the 24 "
           "protected cells; H1 > 0 favours the prediction policy P."),
    "H2": ("gap(sigma) = ARI(G, sigma) - ARI(P, sigma); H2 = gap(0.8) - gap(0.4); "
           "H2 > 0 means doubling the noise increases the group policy's relative ARI advantage."),
    "inference": ("Crossed bootstrap over training-pair IDs and test-matrix IDs; two-sided "
                  "97.5% percentile intervals (1.25, 98.75) for H1 and H2 (Bonferroni for two)."),
}
SEED_SCHEME = {
    "root_seed": "config.root_seed; all streams are numpy SeedSequence(root, spawn_key=...)",
    "data": "(1, split, [phase, replicate, update,] matrix_id); split 0=train, 1=validation, 2=test",
    "training_cases": ("(1, 0, phase, replicate, update, k): shared across objectives, rates, budgets "
                       "and ablation variants; phase 0 = screening, 1 = final fitting"),
    "action_sampling": "(2, phase, replicate, update): independent of data generation",
    "heuristic_ties": "(3, split, stream, matrix_id): identical across noise levels and scenarios",
    "bootstrap": "(4, 0): one shared set of resampled seed and matrix IDs for all contrasts",
    "controls": "test-bank latent draws reused; nuisance u, c drawn last from the same per-matrix stream",
}
SELECTION_RULE = ("Per budget and objective: highest mean greedy validation endpoint of the "
                  "policy's own objective (lowest RMSE / highest ARI) at sigma_train, averaged "
                  "over screening seeds and validation matrices; ties -> lower learning rate. "
                  "Heuristics: best mean validation endpoint per metric and budget (averaged "
                  "over tie streams); ties -> table order random, coverage, leverage, uncertainty.")


class Interrupted(Exception):
    pass


def canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def short_hash(obj, n: int = 16) -> str:
    return hashlib.sha256(canonical(obj).encode()).hexdigest()[:n]


def now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
def load_config(path) -> dict:
    with open(path, encoding="utf-8") as fh:
        cfg = json.load(fh)
    validate_config(cfg)
    return cfg


def validate_config(cfg: dict) -> None:
    for key in ("profile", "label", "root_seed", "simulator", "estimator", "budgets",
                "primary_budget", "learning_rates", "screening_seeds", "final_seeds",
                "updates", "episodes_per_update", "adam", "validation_matrices",
                "test_matrices", "heuristic_streams", "bootstrap_draws", "test_scenarios",
                "ablations", "controls", "primary_interval", "exploratory_interval"):
        if key not in cfg:
            raise ValueError(f"config missing '{key}'")
    for B in cfg["budgets"]:
        if E.validate_budget(B) < 1:
            raise ValueError("trained budgets must be >= 1")
    if cfg["primary_budget"] not in cfg["budgets"]:
        raise ValueError("primary_budget must be one of the trained budgets")
    if cfg["episodes_per_update"] < 2:
        raise ValueError("episodes_per_update (K) must be >= 2")
    unknown = set(cfg["estimator"]["features"]) - set(E.FEATURE_NAMES)
    if unknown:
        raise ValueError(f"unknown features {unknown}")
    if set(cfg["test_scenarios"]) != {"sigma0.4", "sigma0.8"}:
        raise ValueError("test_scenarios must be exactly sigma0.4 and sigma0.8")
    if cfg["test_scenarios"]["sigma0.4"]["sigma"] != cfg["simulator"]["sigma_train"]:
        raise ValueError("standard evaluation noise must equal sigma_train")


def variant_settings(cfg: dict, variant: str):
    feats = list(cfg["estimator"]["features"])
    ridge = float(cfg["estimator"]["ridge"])
    if variant != "main":
        ab = cfg["ablations"][variant]
        feats = [f for f in feats if f not in ab.get("drop_features", [])]
        ridge = float(ab.get("ridge", ridge))
    return feats, ridge


def make_spec(cfg, objective, budget, lr, phase, replicate, variant) -> E.TrainSpec:
    feats, ridge = variant_settings(cfg, variant)
    sim = cfg["simulator"]
    return E.TrainSpec(
        objective=objective, budget=int(budget), lr=float(lr), phase=int(phase),
        replicate=int(replicate), updates=int(cfg["updates"]),
        episodes=int(cfg["episodes_per_update"]), root_seed=int(cfg["root_seed"]),
        sigma=float(sim["sigma_train"]), strength=float(sim["group_strength"]),
        user_sd=float(sim["user_sd"]), ridge=ridge, feature_idx=tuple(E.feature_indices(feats)),
        beta1=float(cfg["adam"]["beta1"]), beta2=float(cfg["adam"]["beta2"]),
        adam_eps=float(cfg["adam"]["eps"]))


def fit_identity(spec: E.TrainSpec, variant: str) -> dict:
    d = dataclasses.asdict(spec)
    d["feature_idx"] = list(d["feature_idx"])
    d["variant"] = variant
    d["code"] = "reinforce-loo-adam-v1"
    return d


def software_versions() -> dict:
    import matplotlib
    return {"python": sys.version.split()[0], "numpy": np.__version__,
            "matplotlib": matplotlib.__version__, "platform": platform.platform()}


def source_revision() -> dict:
    rev = None
    try:
        rev = subprocess.run(["git", "rev-parse", "HEAD"], cwd=HERE, capture_output=True,
                             text=True, timeout=10).stdout.strip() or None
        dirty = subprocess.run(["git", "status", "--porcelain", "--", *SOURCE_FILES], cwd=HERE,
                               capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:  # git missing or not a repository
        dirty = ""
    hashes = {}
    for f in SOURCE_FILES:
        p = HERE / f
        if p.exists():
            hashes[f] = hashlib.sha256(p.read_bytes()).hexdigest()[:16]
    return {"git_commit": rev, "git_dirty": bool(dirty), "source_sha256": hashes}


# --------------------------------------------------------------------------
# Runner
# --------------------------------------------------------------------------
class Runner:
    def __init__(self, cfg: dict, out: Path, resume: bool, stop_after: int | None = None,
                 analyze: bool = True, quiet: bool = False):
        self.cfg = cfg
        self.out = Path(out)
        self.resume = resume
        self.stop_after = stop_after
        self.analyze = analyze
        self.quiet = quiet
        self.new_fits = 0
        self.failures: list[dict] = []
        self.root = int(cfg["root_seed"])
        self.config_hash = short_hash(cfg, 24)
        self.fit_runtime: dict[str, float] = {}

    # -- bookkeeping ---------------------------------------------------------
    def log(self, msg: str) -> None:
        line = f"[{_dt.datetime.now().strftime('%H:%M:%S')}] {msg}"
        if not self.quiet:
            print(line, flush=True)
        with open(self.out / "log.txt", "a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    def write_manifest(self) -> None:
        tmp = self.out / "manifest.json.tmp"
        tmp.write_text(json.dumps(self.manifest, indent=2, default=str), encoding="utf-8")
        tmp.replace(self.out / "manifest.json")

    def setup(self, argv) -> None:
        mpath = self.out / "manifest.json"
        if mpath.exists():
            old = json.loads(mpath.read_text(encoding="utf-8"))
            if not self.resume:
                raise SystemExit(f"{self.out} already holds a run (status "
                                 f"'{old.get('status')}'). Use --resume or a new --out directory.")
            if old.get("config_hash") != self.config_hash:
                raise SystemExit("Refusing to resume: the configuration differs from the one "
                                 f"recorded in {mpath} ({old.get('config_hash')} != {self.config_hash}).")
            self.manifest = old
            self.manifest["status"] = "running"
            self.manifest.setdefault("sessions", []).append({"started": now(), "argv": argv})
            self.log("Resuming existing run")
        else:
            if self.out.exists() and any(self.out.iterdir()) and not self.resume:
                raise SystemExit(f"{self.out} is not empty and has no manifest; choose an unused directory.")
            self.out.mkdir(parents=True, exist_ok=True)
            self.manifest = {
                "profile": self.cfg["profile"],
                "label": self.cfg["label"],
                "is_study_result": self.cfg["profile"] == "full",
                "config": self.cfg,
                "config_hash": self.config_hash,
                "hypotheses": HYPOTHESES,
                "seed_scheme": SEED_SCHEME,
                "selection_rule": SELECTION_RULE,
                "software": software_versions(),
                "source": source_revision(),
                "protocol_frozen_at": now(),
                "status": "running",
                "stages": {},
                "sessions": [{"started": now(), "argv": argv}],
                "failures": [],
                "fit_runtime_seconds": {},
            }
        for sub in ("fits", "evals", "figures"):
            (self.out / sub).mkdir(parents=True, exist_ok=True)
        self.failures = list(self.manifest.get("failures", []))
        self.write_manifest()

    def stage(self, name: str, status: str) -> None:
        self.manifest["stages"][name] = {"status": status, "at": now()}
        self.write_manifest()

    # -- caching -------------------------------------------------------------
    def fit(self, spec: E.TrainSpec, variant: str, tag: str):
        ident = fit_identity(spec, variant)
        fid = short_hash(ident)
        path = self.out / "fits" / f"{fid}.npz"
        if path.exists():
            with np.load(path, allow_pickle=False) as z:
                if json.loads(str(z["identity"])) != json.loads(canonical(ident)):
                    raise RuntimeError(f"fit cache {path} does not match its identity")
                logs = {k[4:]: z[k] for k in z.files if k.startswith("log_")}
                return fid, z["theta"].copy(), logs
        if self.stop_after is not None and self.new_fits >= self.stop_after:
            raise Interrupted(f"stopped after {self.new_fits} new fits (--stop-after)")
        t0 = time.time()
        try:
            theta, logs = E.train_policy(spec)
            if not np.all(np.isfinite(theta)):
                raise FloatingPointError("non-finite weights")
        except Exception as exc:  # recorded, never silently dropped
            fail = {"fit_id": fid, "tag": tag, "error": repr(exc),
                    "traceback": traceback.format_exc(limit=3), "at": now()}
            self.failures.append(fail)
            self.manifest["failures"] = self.failures
            self.write_manifest()
            self.log(f"FAILED fit {tag}: {exc!r}")
            return fid, None, None
        runtime = time.time() - t0
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, theta=theta, identity=np.array(canonical(ident)),
                 runtime=np.array(runtime), **{f"log_{k}": v for k, v in logs.items()})
        tmp.replace(path)
        self.new_fits += 1
        self.manifest["fit_runtime_seconds"][fid] = round(runtime, 3)
        self.log(f"fit {tag} [{fid}] {runtime:.1f}s  final {spec.objective} "
                 f"rmse={logs['final_rmse'][-1]:.3f} ari={logs['final_ari'][-1]:.3f}")
        return fid, theta, logs

    def cached_eval(self, ident: dict, fn):
        eid = short_hash(ident)
        path = self.out / "evals" / f"{eid}.npz"
        if path.exists():
            with np.load(path, allow_pickle=False) as z:
                return {k: z[k] for k in ("rmse", "ari", "queries")}
        traj = fn()
        res = {"rmse": traj.rmse, "ari": traj.ari, "queries": traj.queries}
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, identity=np.array(canonical(ident)), **res)
        tmp.replace(path)
        return res

    # -- main pipeline -------------------------------------------------------
    def run(self, argv) -> None:
        self.setup(argv)
        t_start = time.time()
        try:
            self._run()
        except Interrupted as exc:
            self.manifest["status"] = "interrupted"
            self.manifest["sessions"][-1]["ended"] = now()
            self.write_manifest()
            self.log(f"INTERRUPTED: {exc}. Resume with: python study.py --config <config> "
                     f"--out {self.out} --resume")
            raise
        self.manifest["sessions"][-1]["ended"] = now()
        self.manifest["sessions"][-1]["wall_seconds"] = round(time.time() - t_start, 1)
        self.write_manifest()

    def _run(self) -> None:
        cfg = self.cfg
        sim = cfg["simulator"]
        budgets = [int(b) for b in cfg["budgets"]]
        maxB = max(budgets)
        primary = int(cfg["primary_budget"])
        sig_train = float(sim["sigma_train"])
        streams = int(cfg["heuristic_streams"])

        # ---------------- validation bank ----------------
        val = E.make_bank(self.root, E.SPLIT_VALIDATION, range(cfg["validation_matrices"]),
                          user_sd=sim["user_sd"])
        val_fp = E.bank_fingerprint(val)
        self.manifest.setdefault("data_fingerprints", {})["validation"] = val_fp
        self.write_manifest()

        # ---------------- screening ----------------
        self.stage("screening", "running")
        screen_rows, train_rows, weights = [], [], {}
        for B in budgets:
            for obj in E.OBJECTIVES:
                for lr in cfg["learning_rates"]:
                    for rep in range(cfg["screening_seeds"]):
                        spec = make_spec(cfg, obj, B, lr, E.PHASE_SCREEN, rep, "main")
                        tag = f"screen B={B} {obj} lr={lr} r={rep}"
                        fid, theta, logs = self.fit(spec, "main", tag)
                        row = dict(phase="screen", variant="main", budget=B, objective=obj, lr=lr,
                                   replicate=rep, fit_id=fid, failed=theta is None)
                        if theta is not None:
                            weights[f"screen__B{B}__{obj}__lr{lr}__r{rep}"] = theta
                            train_rows += self._train_rows(row, logs)
                            ev = self.cached_eval(
                                {"kind": "val_learned", "fit": fid, "bank": val_fp, "budget": B,
                                 "sigma": sig_train, "strength": sim["group_strength"]},
                                lambda: E.evaluate_learned(theta, spec.feature_idx, "adaptive", val,
                                                           B, sig_train, sim["group_strength"],
                                                           ridge=spec.ridge))
                            row["val_rmse"] = float(ev["rmse"][-1].mean())
                            row["val_ari"] = float(ev["ari"][-1].mean())
                        screen_rows.append(row)
        self.stage("screening", "complete")

        # ---------------- heuristic validation ----------------
        heur_val = {h: np.zeros((streams, maxB + 1, len(val["ids"])) ) for h in E.HEURISTICS}
        heur_val_ari = {h: np.zeros_like(heur_val[h]) for h in E.HEURISTICS}
        for s in range(streams):
            keys = None
            for h in E.HEURISTICS:
                ident = {"kind": "val_heur", "h": h, "stream": s, "bank": val_fp, "budget": maxB,
                         "sigma": sig_train, "strength": sim["group_strength"],
                         "ridge": cfg["estimator"]["ridge"]}
                def run_h(h=h):
                    nonlocal keys
                    if keys is None:
                        keys = E.tie_keys(self.root, E.SPLIT_VALIDATION, s, val["ids"], maxB)
                    return E.evaluate_heuristic(h, val, maxB, sig_train, keys, sim["group_strength"],
                                                ridge=cfg["estimator"]["ridge"])
                ev = self.cached_eval(ident, run_h)
                heur_val[h][s] = ev["rmse"]
                heur_val_ari[h][s] = ev["ari"]

        # ---------------- selection (frozen before any test scoring) ----------------
        selection = self.select(screen_rows, heur_val, heur_val_ari, budgets)
        self.freeze_selection(selection)
        self.write_validation_csv(screen_rows, heur_val, heur_val_ari, selection, budgets)

        # ---------------- final fits ----------------
        self.stage("final_fits", "running")
        finals = {}  # (variant, B, obj, rep) -> (fid, theta, spec)
        plan = [("main", B) for B in budgets] + [(v, primary) for v in cfg["ablations"]]
        for variant, B in plan:
            for obj in E.OBJECTIVES:
                lr = selection["rates"][str(B)][obj]
                for rep in range(cfg["final_seeds"]):
                    spec = make_spec(cfg, obj, B, lr, E.PHASE_FINAL, rep, variant)
                    tag = f"final {variant} B={B} {obj} lr={lr} r={rep}"
                    fid, theta, logs = self.fit(spec, variant, tag)
                    finals[(variant, B, obj, rep)] = (fid, theta, spec)
                    row = dict(phase="final", variant=variant, budget=B, objective=obj, lr=lr,
                               replicate=rep, fit_id=fid, failed=theta is None)
                    if theta is not None:
                        weights[f"{variant}__B{B}__{obj}__r{rep}"] = theta
                        train_rows += self._train_rows(row, logs)
        self.stage("final_fits", "complete")
        self.write_training_csv(train_rows)
        self.write_weights(weights)

        # ---------------- test bank & scoring ----------------
        self.stage("test_scoring", "running")
        test = E.make_bank(self.root, E.SPLIT_TEST, range(cfg["test_matrices"]), user_sd=sim["user_sd"])
        test_fp = E.bank_fingerprint(test)
        self.manifest["data_fingerprints"]["test"] = test_fp
        self.write_manifest()
        self.save_cases(val, test)
        N = len(test["ids"])

        scenarios = {f"{k}": v for k, v in cfg["test_scenarios"].items()}
        controls = {f"control_{k}": v for k, v in cfg["controls"].items()}
        # jobs: (scenario, scenario params, variant, budget)
        jobs = [(sc, p, "main", B) for B in budgets for sc, p in scenarios.items()]
        jobs += [(sc, p, v, primary) for v in cfg["ablations"] for sc, p in scenarios.items()]
        jobs += [(sc, p, "main", primary) for sc, p in controls.items()]

        scores, schema = {}, []
        for sc, p, variant, B in jobs:
            feats, ridge = variant_settings(cfg, variant)
            for obj in E.OBJECTIVES:
                for mode, pname in (("adaptive", f"rl_{obj}"), ("fixed", f"fixed_{obj}")):
                    rm = np.full((cfg["final_seeds"], B + 1, N), np.nan)
                    ar = np.full_like(rm, np.nan)
                    qu = np.full((cfg["final_seeds"], B, N), -1, dtype=np.int16)
                    for rep in range(cfg["final_seeds"]):
                        fid, theta, spec = finals[(variant, B, obj, rep)]
                        if theta is None:
                            continue
                        ev = self.cached_eval(
                            {"kind": "test_learned", "fit": fid, "mode": mode, "budget": B,
                             "scenario": p, "bank": test_fp, "ridge": ridge},
                            lambda: E.evaluate_learned(theta, spec.feature_idx, mode, test, B,
                                                       p["sigma"], p["strength"], p["nuisance"], ridge))
                        rm[rep], ar[rep], qu[rep] = ev["rmse"], ev["ari"], ev["queries"]
                    key = f"{sc}__{variant}__B{B}__{pname}"
                    scores[key + "__rmse"], scores[key + "__ari"], scores[key + "__queries"] = rm, ar, qu
                    schema.append(dict(key=key, scenario=sc, variant=variant, budget=B, policy=pname,
                                       kind="learned", axis0="training_replicate",
                                       n_axis0=cfg["final_seeds"], learning_rate=selection["rates"][str(B)][obj],
                                       sigma=p["sigma"], strength=p["strength"], nuisance=p["nuisance"],
                                       ridge=ridge, features=feats))
            self.log(f"scored learned policies: {sc} {variant} B={B}")

        # heuristics: run to the largest budget needed per (scenario, ridge); slice per budget.
        heur_jobs = {}
        for sc, p, variant, B in jobs:
            if variant == "noU":  # estimator unchanged -> identical to main heuristics
                continue
            _, ridge = variant_settings(cfg, variant)
            heur_jobs.setdefault((sc, canonical(p), ridge, variant), []).append(B)
        for s in range(streams):
            keys = None
            for (sc, pj, ridge, variant), Bs in heur_jobs.items():
                p = json.loads(pj)
                Bmax = max(Bs)
                for h in E.HEURISTICS:
                    def run_h(h=h, p=p, ridge=ridge, Bmax=Bmax):
                        nonlocal keys
                        if keys is None:
                            keys = E.tie_keys(self.root, E.SPLIT_TEST, s, test["ids"], maxB)
                        return E.evaluate_heuristic(h, test, Bmax, p["sigma"], keys, p["strength"],
                                                    p["nuisance"], ridge)
                    ev = self.cached_eval({"kind": "test_heur", "h": h, "stream": s, "budget": Bmax,
                                           "scenario": p, "bank": test_fp, "ridge": ridge}, run_h)
                    for B in Bs:
                        key = f"{sc}__{variant}__B{B}__{h}"
                        if key + "__rmse" not in scores:
                            scores[key + "__rmse"] = np.empty((streams, B + 1, N))
                            scores[key + "__ari"] = np.empty((streams, B + 1, N))
                            scores[key + "__queries"] = np.empty((streams, B, N), dtype=np.int16)
                            schema.append(dict(key=key, scenario=sc, variant=variant, budget=B, policy=h,
                                               kind="heuristic", axis0="tie_break_stream",
                                               n_axis0=streams, sigma=p["sigma"], strength=p["strength"],
                                               nuisance=p["nuisance"], ridge=ridge,
                                               note="prefix of a single rollout to the largest budget "
                                                    "(heuristics are not trained per budget)"))
                        scores[key + "__rmse"][s] = ev["rmse"][:B + 1]
                        scores[key + "__ari"][s] = ev["ari"][:B + 1]
                        scores[key + "__queries"][s] = ev["queries"][:B]
            self.log(f"scored heuristics, stream {s}")
        self.save_scores(scores, schema, test["ids"])
        self.stage("test_scoring", "complete")

        if self.analyze:
            import analyze
            import figures
            self.stage("analysis", "running")
            analyze.analyze_run(self.out)
            figures.make_figures(self.out)
            analyze.write_results_md(self.out)
            self.stage("analysis", "complete")
        self.manifest["status"] = "complete" if not self.failures else "complete_with_failures"
        self.manifest["completed_at"] = now()
        self.write_manifest()
        self.log(f"Run complete: {self.out}")

    # -- selection -----------------------------------------------------------
    def select(self, screen_rows, heur_val, heur_val_ari, budgets) -> dict:
        rates, val_means, heur, heur_means = {}, {}, {}, {}
        for B in budgets:
            rates[str(B)], val_means[str(B)] = {}, {}
            for obj in E.OBJECTIVES:
                metric = "val_rmse" if obj == "rmse" else "val_ari"
                best_lr, best = None, None
                for lr in sorted(self.cfg["learning_rates"]):
                    vals = [r[metric] for r in screen_rows if r["budget"] == B and
                            r["objective"] == obj and r["lr"] == lr and not r["failed"]]
                    if not vals:
                        continue
                    m = round(float(np.mean(vals)), 12)
                    val_means[str(B)][f"{obj}@{lr}"] = m
                    better = best is None or (m < best if obj == "rmse" else m > best)
                    if better:
                        best_lr, best = lr, m
                if best_lr is None:
                    raise RuntimeError(f"all screening fits failed for B={B} {obj}")
                rates[str(B)][obj] = best_lr
            heur[str(B)], heur_means[str(B)] = {}, {}
            for metric, arr in (("rmse", heur_val), ("ari", heur_val_ari)):
                best_h, best = None, None
                for h in E.HEURISTICS:  # table order
                    m = round(float(arr[h][:, B].mean()), 12)
                    heur_means[str(B)][f"{h}:{metric}"] = m
                    better = best is None or (m < best if metric == "rmse" else m > best)
                    if better:
                        best_h, best = h, m
                heur[str(B)][metric] = best_h
        return {"rates": rates, "heuristics": heur, "validation_means": val_means,
                "heuristic_validation_means": heur_means, "rule": SELECTION_RULE}

    def freeze_selection(self, selection: dict) -> None:
        path = self.out / "selection.json"
        if path.exists():
            old = json.loads(path.read_text(encoding="utf-8"))
            for k in ("rates", "heuristics"):
                if old[k] != selection[k]:
                    raise RuntimeError("recomputed selection differs from the frozen selection.json")
            self.selection = old
            return
        selection = dict(selection, frozen_at=now(), frozen_before_test_scoring=True,
                         validation_fingerprint=self.manifest["data_fingerprints"]["validation"])
        path.write_text(json.dumps(selection, indent=2), encoding="utf-8")
        self.selection = selection
        self.stage("selection", "frozen")
        self.log(f"selection frozen: rates={selection['rates']} heuristics={selection['heuristics']}")

    # -- writers -------------------------------------------------------------
    @staticmethod
    def _train_rows(base, logs):
        rows = []
        for i in range(len(logs["update"])):
            r = dict(base)
            r.update({k: float(v[i]) if k != "update" else int(v[i]) for k, v in logs.items()})
            rows.append(r)
        return rows

    def write_training_csv(self, rows) -> None:
        cols = ["phase", "variant", "budget", "objective", "lr", "replicate", "fit_id", "failed",
                "update", "mean_return", "initial_rmse", "final_rmse", "initial_ari", "final_ari",
                "grad_norm", "weight_norm"]
        with open(self.out / "training.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, cols, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)

    def write_validation_csv(self, screen_rows, heur_val, heur_val_ari, selection, budgets) -> None:
        cols = ["kind", "budget", "objective_or_policy", "lr", "replicate", "fit_id", "failed",
                "val_rmse", "val_ari", "selected_for"]
        rows = []
        for r in screen_rows:
            sel = selection["rates"][str(r["budget"])][r["objective"]] == r["lr"]
            rows.append(dict(kind="learned_screen", budget=r["budget"], objective_or_policy=r["objective"],
                             lr=r["lr"], replicate=r["replicate"], fit_id=r["fit_id"], failed=r["failed"],
                             val_rmse=r.get("val_rmse"), val_ari=r.get("val_ari"),
                             selected_for=r["objective"] if sel else ""))
        for B in budgets:
            for h in E.HEURISTICS:
                sel = [m for m, hh in selection["heuristics"][str(B)].items() if hh == h]
                rows.append(dict(kind="heuristic", budget=B, objective_or_policy=h,
                                 replicate="mean_over_streams",
                                 val_rmse=float(heur_val[h][:, B].mean()),
                                 val_ari=float(heur_val_ari[h][:, B].mean()),
                                 selected_for="+".join(sel)))
        with open(self.out / "validation.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, cols)
            w.writeheader()
            w.writerows(rows)

    def write_weights(self, weights) -> None:
        extra = {}
        for v in ["main", *self.cfg["ablations"]]:
            extra[f"feature_names__{v}"] = np.array(variant_settings(self.cfg, v)[0])
        np.savez(self.out / "weights.npz", **weights, **extra)

    def save_cases(self, val, test) -> None:
        arrays = {f"validation_{k}": v for k, v in val.items()}
        arrays.update({f"test_{k}": v for k, v in test.items()})
        arrays["schema"] = np.array(json.dumps({
            "prefixes": ["validation_", "test_"],
            "a": "user offsets (N,12)", "z": "true groups +1/-1 (N,12)",
            "b": "standardized item pattern (N,12)", "eps": "standardized errors (N,12,12)",
            "init": "initial observed mask (N,12,12)", "hold": "protected holdout mask (N,12,12)",
            "u,c": "nuisance user/item draws used only by the nuisance control",
            "ids": "stable matrix IDs", "ratings": "X = a + s*z*b + nuis*u*c + sigma*eps",
            "training_cases": "not stored; regenerate with experiment.make_bank(root, 0, range(K), "
                              "extra=(phase, replicate, update))"}))
        np.savez_compressed(self.out / "cases.npz", **arrays)

    def save_scores(self, scores, schema, test_ids) -> None:
        sc = {k: v for k, v in scores.items() if not k.endswith("__queries")}
        qu = {k: v for k, v in scores.items() if k.endswith("__queries")}
        np.savez_compressed(self.out / "scores.npz", test_ids=test_ids, **sc)
        np.savez_compressed(self.out / "queries.npz", test_ids=test_ids, **qu)
        doc = {
            "key_format": "{scenario}__{variant}__B{budget}__{policy}__{rmse|ari|queries}",
            "scores_shape": "(axis0, budget+1, n_test_matrices); index t = number of queries made",
            "queries_shape": ("(axis0, budget, n_test_matrices); flat row-major cell id user*12+item; "
                              "-1 = missing (failed fit)"),
            "matrix_axis": "test_ids (stored in scores.npz, queries.npz, cases.npz)",
            "entries": schema,
        }
        (self.out / "schema.json").write_text(json.dumps(doc, indent=2), encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", action="store_true", help="reuse completed fits in --out")
    ap.add_argument("--stop-after", type=int, default=None,
                    help="testing aid: stop after this many NEW fits (simulates an interruption)")
    ap.add_argument("--no-analysis", action="store_true", help="skip analysis and figures")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    runner = Runner(cfg, Path(args.out), args.resume, args.stop_after, not args.no_analysis)
    try:
        runner.run(sys.argv if argv is None else ["study.py", *argv])
    except Interrupted:
        print(f"Interrupted. Resume with:\n  python study.py --config {args.config} --out {args.out} --resume")
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())

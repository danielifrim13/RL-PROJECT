"""Exploratory follow-up: does longer REINFORCE training change the results?

Re-trains the full run's final P and G policies (same seeds, same frozen
learning rates, same simulator / estimator / features / optimizer / rewards) for
``updates`` updates, saving checkpoints with the complete optimizer state, logs
greedy validation metrics every ``validation_every`` updates, then scores every
checkpoint on the source run's test bank at both noise levels.  A separate
validation-only learning-rate check covers one (budget, objective).

The source run (``runs/full``) is only read.  Everything is written to ``--out``.

Usage:
    python convergence.py --config configs/convergence_v1.json --out runs/convergence_v1 [--workers 8]
    python convergence.py --config configs/convergence_v1.json --out runs/convergence_v1 --resume
    python convergence_analysis.py runs/convergence_v1        # tables + figures only
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

import experiment as E
import study

HERE = Path(__file__).resolve().parent
SOURCE_FILES = ("experiment.py", "study.py", "analyze.py", "convergence.py", "convergence_analysis.py")

ANALYSIS_PLAN = {
    "status": "EXPLORATORY follow-up on previously analysed data (the test bank was already used by runs/full)",
    "question": "Does training beyond 150 updates change greedy test performance of P and G, and the H1/H2 contrasts?",
    "fits": "both objectives x budgets x final seeds; phase FINAL, same replicate indices as runs/full; "
            "learning rate = runs/full selection.json rate for (budget, objective)",
    "checkpoints": "all prespecified checkpoints are saved and scored, whatever validation shows; no checkpoint "
                   "is selected on test performance and the original results are not replaced",
    "comparisons": "for each policy, budget, noise level and metric: ckpt2 - ckpt1, ckpt3 - ckpt1, ckpt3 - ckpt2 "
                   "(negative RMSE / positive ARI = improvement); per-seed means; paired crossed bootstrap 95% "
                   "intervals over seeds and matrices",
    "contrasts": "H1 and H2 recomputed for equal-duration P and G at each checkpoint, and their changes "
                 "between checkpoints (same bootstrap draws)",
    "behaviour": "distinct users, distinct items, P-G query-set Jaccard per checkpoint",
    "replay": "checkpoint equal to the source run's update count compared bit-for-bit with the source weights; "
              "its test scores compared with the source scores",
    "lr_check": "validation-only; screening seeds; rates compared at equal durations; best rate per checkpoint "
                "reported with whether it lies on the grid boundary; never selected on test",
    "language": "intervals spanning zero are reported as uncertain; no claim of convergence or equivalence from "
                "a non-significant difference",
}


class Interrupted(RuntimeError):
    pass


def _now():
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------
# Source run access (read-only)
# --------------------------------------------------------------------------
class Source:
    def __init__(self, path: Path):
        self.dir = Path(path)
        self.manifest = json.loads((self.dir / "manifest.json").read_text(encoding="utf-8"))
        self.cfg = self.manifest["config"]
        self.selection = json.loads((self.dir / "selection.json").read_text(encoding="utf-8"))

    def input_hashes(self) -> dict:
        return {f: sha256_file(self.dir / f) for f in
                ("manifest.json", "selection.json", "weights.npz", "cases.npz", "scores.npz", "queries.npz")}

    def banks(self, n_val=None, n_test=None):
        with np.load(self.dir / "cases.npz") as z:
            keys = ("a", "z", "b", "eps", "init", "hold", "u", "c", "ids")
            val = {k: z[f"validation_{k}"] for k in keys}
            test = {k: z[f"test_{k}"] for k in keys}
        if E.bank_fingerprint(val) != self.manifest["data_fingerprints"]["validation"]:
            raise RuntimeError("source validation bank does not match its recorded fingerprint")
        if E.bank_fingerprint(test) != self.manifest["data_fingerprints"]["test"]:
            raise RuntimeError("source test bank does not match its recorded fingerprint")
        if n_val:
            val = {k: v[:n_val] for k, v in val.items()}
        if n_test:
            test = {k: v[:n_test] for k, v in test.items()}
        return val, test


def make_spec(src: Source, cfg: dict, objective: str, budget: int, lr: float, phase: int, rep: int):
    """Original spec with only the update count (and, for the smoke profile, K) changed."""
    scfg = dict(src.cfg)
    scfg["updates"] = int(cfg["updates"])
    scfg["episodes_per_update"] = int(cfg["episodes_per_update"])
    return study.make_spec(scfg, objective, budget, lr, phase, rep, "main")


def fit_jobs(src: Source, cfg: dict) -> list[dict]:
    jobs = []
    for B in cfg["budgets"]:
        for obj in E.OBJECTIVES:
            lr = float(src.selection["rates"][str(B)][obj])
            for rep in range(int(cfg["final_seeds"])):
                jobs.append(dict(kind="final", budget=int(B), objective=obj, lr=lr,
                                 phase=E.PHASE_FINAL, replicate=rep,
                                 source_weight_key=f"main__B{B}__{obj}__r{rep}",
                                 tag=f"final_B{B}_{obj}_r{rep}"))
    lc = cfg["lr_check"]
    for lr in lc["rates"]:
        for rep in range(int(lc["screening_seeds"])):
            jobs.append(dict(kind="lr_check", budget=int(lc["budget"]), objective=lc["objective"], lr=float(lr),
                             phase=E.PHASE_SCREEN, replicate=rep,
                             source_weight_key=f"screen__B{lc['budget']}__{lc['objective']}__lr{lr}__r{rep}",
                             tag=f"lrcheck_B{lc['budget']}_{lc['objective']}_lr{lr}_r{rep}"))
    return jobs


# --------------------------------------------------------------------------
# One trajectory (runs in a worker process)
# --------------------------------------------------------------------------
def ckpt_path(out: Path, tag: str, step: int) -> Path:
    return out / "checkpoints" / f"{tag}__u{step:04d}.npz"


def save_ckpt(path: Path, state: E.OptimizerState, ident: dict, logs: dict, val_log: list):
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, theta=state.theta, m1=state.m1, m2=state.m2, step=np.array(state.step),
             identity=np.array(study.canonical(ident)),
             val_log=np.array(val_log, dtype=np.float64).reshape(-1, 3),
             **{f"log_{k}": np.asarray(v) for k, v in logs.items()})
    os.replace(tmp, path)


def load_ckpt(path: Path, ident: dict):
    with np.load(path, allow_pickle=False) as z:
        if json.loads(str(z["identity"])) != json.loads(study.canonical(ident)):
            raise RuntimeError(f"checkpoint {path} does not match its identity")
        state = E.OptimizerState(z["theta"].copy(), z["m1"].copy(), z["m2"].copy(), int(z["step"]))
        logs = {k[4:]: z[k].tolist() for k in z.files if k.startswith("log_")}
        val_log = [tuple(r) for r in z["val_log"].tolist()]
    return state, logs, val_log


def run_trajectory(args) -> dict:
    """Train one trajectory to the last checkpoint, resuming from the latest checkpoint on disk."""
    out, src_dir, cfg, job, stop_at_update = args
    out = Path(out)
    src = Source(src_dir)
    val, _ = src.banks(cfg.get("validation_matrices"), cfg.get("test_matrices"))
    spec = make_spec(src, cfg, job["objective"], job["budget"], job["lr"], job["phase"], job["replicate"])
    ident = dict(study.fit_identity(spec, "main"), checkpoints=list(cfg["checkpoints"]),
                 validation_every=int(cfg["validation_every"]), job=job["tag"])
    ckpts = sorted(int(c) for c in cfg["checkpoints"])
    final = ckpts[-1]
    if ckpt_path(out, job["tag"], final).exists():
        return {"tag": job["tag"], "status": "cached"}
    state, logs, val_log = None, {}, []
    for c in reversed(ckpts):
        p = ckpt_path(out, job["tag"], c)
        if p.exists():
            state, logs, val_log = load_ckpt(p, ident)
            break
    resumed_from = state.step if state else 0
    sig = float(src.cfg["simulator"]["sigma_train"])
    every = int(cfg["validation_every"])
    t0 = time.time()

    def on_update(n_done, st, session_logs):
        if n_done % every == 0:
            tr = E.evaluate_learned(st.theta, spec.feature_idx, "adaptive", val, spec.budget, sig,
                                    spec.strength, ridge=spec.ridge)
            val_log.append((n_done, float(tr.rmse[-1].mean()), float(tr.ari[-1].mean())))
        if n_done in ckpts:
            merged = {k: list(logs.get(k, [])) + list(v) for k, v in session_logs.items()}
            save_ckpt(ckpt_path(out, job["tag"], n_done), st, ident, merged, val_log)
        if stop_at_update is not None and stop_at_update <= n_done < final:
            raise Interrupted(f"{job['tag']} stopped at update {n_done}")

    try:
        E.train_policy(spec, init_state=state, on_update=on_update)
    except Interrupted:
        return {"tag": job["tag"], "status": "interrupted", "resumed_from": resumed_from}
    return {"tag": job["tag"], "status": "trained", "resumed_from": resumed_from,
            "seconds": round(time.time() - t0, 2)}


# --------------------------------------------------------------------------
# Runner
# --------------------------------------------------------------------------
class Runner:
    def __init__(self, cfg: dict, out: Path, resume: bool, workers: int, stop_at_update=None,
                 analyze: bool = True, quiet: bool = False):
        self.cfg, self.out, self.resume, self.workers = cfg, Path(out), resume, max(1, int(workers))
        self.stop_at_update, self.analyze, self.quiet = stop_at_update, analyze, quiet
        self.config_hash = study.short_hash(cfg, 24)
        self.src = Source(HERE / cfg["source_run"] if not Path(cfg["source_run"]).is_absolute()
                          else cfg["source_run"])

    def log(self, msg):
        line = f"[{_dt.datetime.now().strftime('%H:%M:%S')}] {msg}"
        if not self.quiet:
            print(line, flush=True)
        with open(self.out / "log.txt", "a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    def write_manifest(self):
        tmp = self.out / "manifest.json.tmp"
        tmp.write_text(json.dumps(self.manifest, indent=2, default=str), encoding="utf-8")
        os.replace(tmp, self.out / "manifest.json")

    def setup(self, argv):
        src_out = self.src.dir.resolve()
        if self.out.resolve() == src_out or src_out in self.out.resolve().parents:
            raise SystemExit("--out must not be inside the source run")
        if self.src.manifest["config_hash"] != self.cfg["expected_source_config_hash"]:
            raise SystemExit("source run configuration hash differs from expected_source_config_hash")
        mpath = self.out / "manifest.json"
        if mpath.exists():
            old = json.loads(mpath.read_text(encoding="utf-8"))
            if not self.resume:
                raise SystemExit(f"{self.out} already holds a run. Use --resume or a new --out directory.")
            if old.get("config_hash") != self.config_hash:
                raise SystemExit(f"Refusing to resume: configuration differs ({old.get('config_hash')} != "
                                 f"{self.config_hash}).")
            if old.get("source_input_sha256") != self.src.input_hashes():
                raise SystemExit("Refusing to resume: the source run's files changed.")
            self.manifest = old
            self.manifest.setdefault("sessions", []).append({"started": _now(), "argv": argv})
            self.manifest["status"] = "running"
        else:
            if self.out.exists() and any(self.out.iterdir()):
                raise SystemExit(f"{self.out} is not empty and has no manifest; choose an unused directory.")
            (self.out / "checkpoints").mkdir(parents=True, exist_ok=True)
            jobs = fit_jobs(self.src, self.cfg)
            self.manifest = {
                "label": self.cfg["label"], "profile": self.cfg["profile"], "config": self.cfg,
                "config_hash": self.config_hash, "analysis_plan": ANALYSIS_PLAN,
                "source_run": str(self.cfg["source_run"]),  # as configured (relative to the project)
                "source_config_hash": self.src.manifest["config_hash"],
                "source_input_sha256": self.src.input_hashes(),
                "seed_mapping": [dict(j, seed_scheme="data (1,0,phase,replicate,update,k); actions "
                                      "(2,phase,replicate,update); root %d" % int(self.src.cfg["root_seed"]))
                                 for j in jobs],
                "software": study.software_versions(),
                "source": {f: sha256_file(HERE / f)[:16] for f in SOURCE_FILES if (HERE / f).exists()},
                "protocol_frozen_at": _now(), "status": "running",
                "sessions": [{"started": _now(), "argv": argv}], "stages": {},
            }
        (self.out / "checkpoints").mkdir(parents=True, exist_ok=True)
        self.write_manifest()

    def stage(self, name, status):
        self.manifest["stages"][name] = {"status": status, "at": _now()}
        self.write_manifest()

    def train_all(self):
        jobs = fit_jobs(self.src, self.cfg)
        args = [(str(self.out), str(self.src.dir), self.cfg, j, self.stop_at_update) for j in jobs]
        self.stage("training", "running")
        t0 = time.time()
        results = []
        if self.workers == 1:
            for a in args:
                r = run_trajectory(a)
                results.append(r)
                self.log(f"{r['tag']}: {r['status']}" + (f" ({r.get('seconds')} s)" if r.get("seconds") else ""))
        else:
            import multiprocessing as mp
            ctx = mp.get_context("spawn")
            with ctx.Pool(self.workers) as pool:
                for r in pool.imap_unordered(run_trajectory, args):
                    results.append(r)
                    self.log(f"{r['tag']}: {r['status']}" + (f" ({r.get('seconds')} s)" if r.get("seconds") else ""))
        self.manifest.setdefault("training_sessions", []).append(
            {"at": _now(), "wall_seconds": round(time.time() - t0, 1), "results": results})
        if any(r["status"] == "interrupted" for r in results):
            self.manifest["status"] = "interrupted"
            self.write_manifest()
            raise Interrupted("training interrupted; resume with --resume")
        self.stage("training", "complete")

    def score_all(self):
        """Greedy adaptive scoring of every final-fit checkpoint on the source test bank (both noise levels),
        and validation scoring of the lr-check checkpoints."""
        self.stage("scoring", "running")
        val, test = self.src.banks(self.cfg.get("validation_matrices"), self.cfg.get("test_matrices"))
        self.manifest["data_fingerprints"] = {"validation": E.bank_fingerprint(val), "test": E.bank_fingerprint(test)}
        ckpts = sorted(int(c) for c in self.cfg["checkpoints"])
        R = int(self.cfg["final_seeds"])
        N = len(test["ids"])
        scores = {}
        for B in self.cfg["budgets"]:
            for obj in E.OBJECTIVES:
                for c in ckpts:
                    for sc, p in self.cfg["test_scenarios"].items():
                        rm = np.empty((R, B + 1, N))
                        ar = np.empty((R, B + 1, N))
                        qu = np.empty((R, B, N), dtype=np.int16)
                        for rep in range(R):
                            tag = f"final_B{B}_{obj}_r{rep}"
                            with np.load(ckpt_path(self.out, tag, c)) as z:
                                theta = z["theta"].copy()
                            tr = E.evaluate_learned(theta, E.feature_indices(self.src.cfg["estimator"]["features"]),
                                                    "adaptive", test, B, p["sigma"], p["strength"], p["nuisance"],
                                                    float(self.src.cfg["estimator"]["ridge"]))
                            rm[rep], ar[rep], qu[rep] = tr.rmse, tr.ari, tr.queries
                        key = f"{sc}__B{B}__rl_{obj}__u{c}"
                        scores[key + "__rmse"], scores[key + "__ari"], scores[key + "__queries"] = rm, ar, qu
                self.log(f"scored B={B} {obj}")
        np.savez_compressed(self.out / "scores.npz", test_ids=test["ids"], **scores)
        # lr check: validation only
        lc = self.cfg["lr_check"]
        B = int(lc["budget"])
        sig = float(self.src.cfg["simulator"]["sigma_train"])
        rows = []
        for lr in lc["rates"]:
            for rep in range(int(lc["screening_seeds"])):
                tag = f"lrcheck_B{B}_{lc['objective']}_lr{float(lr)}_r{rep}"
                for c in ckpts:
                    with np.load(ckpt_path(self.out, tag, c)) as z:
                        theta = z["theta"].copy()
                    tr = E.evaluate_learned(theta, E.feature_indices(self.src.cfg["estimator"]["features"]),
                                            "adaptive", val, B, sig, float(self.src.cfg["simulator"]["group_strength"]),
                                            ridge=float(self.src.cfg["estimator"]["ridge"]))
                    rows.append(dict(budget=B, objective=lc["objective"], lr=float(lr), replicate=rep,
                                     checkpoint=c, val_rmse=float(tr.rmse[-1].mean()),
                                     val_ari=float(tr.ari[-1].mean())))
        import analyze
        analyze.write_csv(self.out / "lr_check_validation.csv", rows)
        self.stage("scoring", "complete")

    def run(self, argv):
        self.setup(argv)
        self.train_all()
        self.score_all()
        if self.analyze:
            import convergence_analysis
            self.stage("analysis", "running")
            convergence_analysis.analyze(self.out)
            self.stage("analysis", "complete")
        self.manifest["status"] = "complete"
        self.manifest["completed_at"] = _now()
        self.write_manifest()
        self.log(f"complete: {self.out}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--stop-at-update", type=int, default=None,
                    help="testing aid: interrupt every trajectory once it reaches this update")
    ap.add_argument("--no-analysis", action="store_true")
    a = ap.parse_args(argv)
    cfg = json.loads(Path(a.config).read_text(encoding="utf-8"))
    runner = Runner(cfg, Path(a.out), a.resume, a.workers, a.stop_at_update, analyze=not a.no_analysis)
    try:
        runner.run(sys.argv[1:] if argv is None else argv)
    except Interrupted as exc:
        print(f"INTERRUPTED: {exc}")
        return 2
    return 0


if __name__ == "__main__":
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(v, "1")
    sys.exit(main())

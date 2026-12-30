"""Exploratory comparison: a deep Q-network (DQN) in place of REINFORCE.

``extension.py`` trained a small network with REINFORCE, a policy gradient method.
Here a network of the same shape learns action values instead, so the two families
of methods can be compared on the same task.

What is the same as for the REINFORCE network
* the eight cell features, the estimator, both rewards and the 12-query budget;
* the training tables (128 per iteration, up to 500 iterations) and the validation tables;
* the number of settings searched (32 per goal, three runs each, three checkpoints);
* the test tables, so scores can be compared table by table.

What DQN adds
* Q(state, cell) = v . tanh(W' x + b) + c, trained on r + gamma * max Q_target(next state);
* a replay buffer, a target network that is copied at intervals, and epsilon-greedy
  exploration that falls linearly;
* one extra input, the share of queries still to come. The value of a query depends on
  how many remain, whereas REINFORCE handles this with a separate baseline at each step.

Selection uses validation tables only and is saved before testing.  This script reads
``runs/extension_v1/scores.npz`` for the comparison and never writes outside ``--out``.

Usage
    python dqn.py --config configs/dqn_v1.json --out runs/dqn_v1 --workers 8
Completed fits are cached, so repeating the command continues an interrupted run.
"""
from __future__ import annotations

import extension as X  # first: it limits every worker to one numerical thread

import argparse
import csv
import hashlib
import itertools
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import experiment as E

PURPOSE_DQN = 6  # spawn-key purpose code; 1-5 are used elsewhere
KEYS = ("hidden", "lr", "gamma", "sync")
F = X.F + 1  # cell features plus the share of queries still to come


# --------------------------------------------------------------------------
# Network
# --------------------------------------------------------------------------
class QNet:
    """One tanh hidden layer applied to every cell, with an output bias."""

    def __init__(self, hidden):
        self.h = int(hidden)
        self.size = (F + 2) * self.h + 1

    def unpack(self, th):
        k = F * self.h
        return th[:k].reshape(F, self.h), th[k:k + self.h], th[k + self.h:-1], th[-1]

    def init(self, rng):
        th = np.zeros(self.size)
        th[:F * self.h] = rng.standard_normal(F * self.h) / np.sqrt(F)
        return th

    def q(self, th, x, remaining):
        """x (..., 8) cell features; ``remaining`` broadcasts over the leading axes."""
        W, b, v, c = (np.asarray(p, dtype=x.dtype) for p in self.unpack(th))
        a = x @ W[:-1]
        a += np.multiply.outer(np.asarray(remaining, dtype=x.dtype), W[-1]) + b
        return np.tanh(a, out=a) @ v + c

    def loss_grad(self, th, x, target):
        """Mean Huber loss (threshold 1) of Q(x) against fixed targets; x (m, 9)."""
        W, b, v, c = (np.asarray(p, dtype=x.dtype) for p in self.unpack(th))
        a = np.tanh(x @ W + b)
        err = a @ v + c - target
        g = np.clip(err, -1.0, 1.0) / len(x)
        s = (1.0 - a * a) * v * g[:, None]
        loss = np.where(np.abs(err) <= 1, 0.5 * err ** 2, np.abs(err) - 0.5).mean()
        return float(loss), np.concatenate([(x.T @ s).ravel(), s.sum(0), a.T @ g, [g.sum()]]).astype(np.float64)


# --------------------------------------------------------------------------
# Replay buffer and targets
# --------------------------------------------------------------------------
class Replay:
    """The most recent ``cap`` iterations, stored as whole episodes of K tables."""

    def __init__(self, cap, B, K):
        self.cap, self.B, self.K, self.n = cap, B, K, 0
        self.x = np.zeros((cap, B + 1, K, E.N_CELLS, X.F), dtype=np.float32)
        self.legal = np.zeros((cap, B + 1, K, E.N_CELLS), dtype=bool)
        self.a = np.zeros((cap, B, K), dtype=np.int64)
        self.r = np.zeros((cap, B, K), dtype=np.float32)

    def slot(self):
        return self.n % self.cap

    def sample(self, m, rng):
        return (rng.integers(min(self.n, self.cap), size=m), rng.integers(self.B, size=m), rng.integers(self.K, size=m))


def targets(net, th_target, buf, idx, gamma, chunk=64):  # small chunks stay in the processor cache
    """r + gamma * max over legal cells of the target network; no future after the last query."""
    i, t, k = idx
    y = buf.r[i, t, k].copy()
    for s in range(0, len(i), chunk):
        j = s + np.flatnonzero(t[s:s + chunk] + 1 < buf.B)
        if not len(j):
            continue
        legal = buf.legal[i[j], t[j] + 1, k[j]]
        x = buf.x[i[j], t[j] + 1, k[j]][legal]
        rem = np.broadcast_to((1.0 - (t[j] + 1) / buf.B)[:, None], legal.shape)[legal]
        q = np.full(legal.shape, -np.inf, dtype=np.float32)
        q[legal] = net.q(th_target, x, rem)
        y[j] += gamma * q.max(axis=1)
    return y


def epsilon(cfg, upd):
    lo, n = cfg["epsilon_end"], cfg["epsilon_iterations"]
    return max(lo, 1.0 - (1.0 - lo) * upd / n)


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------
def train(cfg, job):
    """Returns {iterations: weights} at the checkpoints and a log (final RMSE, final ARI, loss)."""
    net = QNet(job["hidden"])
    B, K, m, steps = cfg["budget"], cfg["episodes"], cfg["minibatch"], cfg["steps_per_iteration"]
    ss = np.random.SeedSequence(cfg["root_seed"], spawn_key=(PURPOSE_DQN, job["phase"], job["replicate"]))
    rng = np.random.default_rng(ss)
    th = net.init(rng)
    m1, m2, n_step = np.zeros(net.size), np.zeros(net.size), 0
    spec = E.TrainSpec(job["objective"], B, job["lr"], job["phase"], job["replicate"], job["updates"], K, cfg["root_seed"])
    buf = Replay(cfg["replay_iterations"], B, K)
    saved, log = {}, []
    for upd in range(job["updates"]):
        # 1. Play one batch of tables with epsilon-greedy choices and remember them.
        bank = E.training_bank(spec, upd)
        R = E.ratings(bank, spec.sigma, spec.strength)
        s, eps = buf.slot(), epsilon(cfg, upd)

        def choose(t, fit, legal):
            q = net.q(th, buf.x[s, t], 1.0 - t / B)
            explore = rng.random(K) < eps
            rand = E.greedy_action(rng.random(legal.shape), legal)
            buf.legal[s, t] = legal
            buf.a[s, t] = np.where(explore, rand, E.greedy_action(q, legal))
            return buf.a[s, t]

        def remember(t, fit):
            buf.x[s, t] = E.build_features(fit)

        traj = E.rollout(R, bank["hold"], bank["init"], bank["z"], B, choose, spec.ridge, on_step=remember)
        buf.r[s] = E.rewards(job["objective"], traj)
        buf.n += 1
        # 2. Learn from random past queries.
        if upd % job["sync"] == 0:
            th_target = th.copy()
        i, t, k = buf.sample(m * steps, rng)
        y = targets(net, th_target, buf, (i, t, k), job["gamma"])
        x = np.concatenate([buf.x[i, t, k, buf.a[i, t, k]], (1.0 - t / B)[:, None].astype(np.float32)], axis=1)
        losses = []
        for j in range(0, len(y), m):
            loss, g = net.loss_grad(th, x[j:j + m], y[j:j + m])
            n_step += 1
            m1 = 0.9 * m1 + 0.1 * g
            m2 = 0.999 * m2 + 0.001 * g * g
            th = th - job["lr"] * (m1 / (1 - 0.9 ** n_step)) / (np.sqrt(m2 / (1 - 0.999 ** n_step)) + 1e-8)
            losses.append(loss)
        if not np.all(np.isfinite(th)):
            raise FloatingPointError(f"non-finite weights at iteration {upd}")
        log.append((traj.rmse[-1].mean(), traj.ari[-1].mean(), np.mean(losses)))
        if upd + 1 in cfg["checkpoints"]:
            saved[upd + 1] = th.copy()
    return saved, np.array(log)


def evaluate(hidden, th, bank, budget, sigma):
    """Greedy play: always the legal cell with the highest Q-value."""
    net = QNet(hidden)
    return E.rollout(E.ratings(bank, sigma), bank["hold"], bank["init"], bank["z"], budget,
                     lambda t, fit, legal: E.greedy_action(net.q(th, E.build_features(fit), 1.0 - t / budget), legal))


# --------------------------------------------------------------------------
# Jobs and cache
# --------------------------------------------------------------------------
def job_id(cfg, job):
    fixed = {k: cfg[k] for k in ("budget", "root_seed", "checkpoints", "episodes", "minibatch", "steps_per_iteration",
                                 "replay_iterations", "epsilon_end", "epsilon_iterations", "validation_matrices")}
    return hashlib.sha256(json.dumps(dict(job, **fixed, code="dqn-v1"), sort_keys=True).encode()).hexdigest()[:16]


_BANK = {}


def run_job(args):
    """Worker: train (or load) one agent.  Tuning jobs are also scored on validation."""
    cfg, job, out = args
    path = Path(out) / "fits" / f"{job_id(cfg, job)}.npz"
    if not path.exists():
        t0 = time.time()
        saved, log = train(cfg, job)
        arrays = {f"theta_{k}": v for k, v in saved.items()}
        if job["phase"] == E.PHASE_SCREEN:
            if "val" not in _BANK:
                _BANK["val"] = E.make_bank(cfg["root_seed"], E.SPLIT_VALIDATION, range(cfg["validation_matrices"]))
            for k, th in saved.items():
                tr = evaluate(job["hidden"], th, _BANK["val"], cfg["budget"], 0.4)
                arrays[f"val_{k}"] = np.array([tr.rmse[-1].mean(), tr.ari[-1].mean()])
        tmp = path.with_suffix(f".{os.getpid()}.tmp.npz")
        np.savez(tmp, log=log, job=np.array(json.dumps(job)), seconds=np.array(time.time() - t0), **arrays)
        tmp.replace(path)
    with np.load(path) as z:
        return job, {k: z[k] for k in z.files if k != "job"}


def run_all(cfg, jobs, out, workers, label):
    t0, res = time.time(), []
    with Pool(workers) as pool:
        for i, r in enumerate(pool.imap_unordered(run_job, [(cfg, j, str(out)) for j in jobs]), 1):
            res.append(r)
            if i % 16 == 0 or i == len(jobs):
                print(f"{label}: {i}/{len(jobs)} after {(time.time() - t0) / 60:.1f} min", flush=True)
    return res


# --------------------------------------------------------------------------
# Selection (validation only)
# --------------------------------------------------------------------------
def select(cfg, results, out):
    table = {}
    for job, r in results:
        for ck in cfg["checkpoints"]:
            table.setdefault((job["objective"], *(job[k] for k in KEYS), ck), []).append(
                (job["replicate"], *r[f"val_{ck}"]))
    rows, best = [], {}
    for key in sorted(table):
        v = np.array(sorted(table[key]))
        assert len(v) == cfg["screening_seeds"]
        row = dict(zip(("objective", *KEYS, "updates"), key), val_rmse=v[:, 1].mean(), val_ari=v[:, 2].mean())
        rows.append(row)
        score = round(-row["val_rmse"] if key[0] == "rmse" else row["val_ari"], 12)
        if key[0] not in best or score > best[key[0]][0]:  # ties keep the earlier (smaller) setting
            best[key[0]] = (score, row)
    with open(out / "tuning.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, list(rows[0])); w.writeheader(); w.writerows(rows)
    ranges = dict(cfg["search"], updates=cfg["checkpoints"])
    chosen = {o: dict(row, at_edge=[k for k in ("lr", "updates") if row[k] in (min(ranges[k]), max(ranges[k]))])
              for o, (_, row) in best.items()}
    path = out / "selection.json"
    if path.exists():
        assert json.loads(path.read_text(encoding="utf-8"))["chosen"] == json.loads(json.dumps(chosen)), \
            "recomputed selection differs from the saved one"
    else:
        path.write_text(json.dumps({"saved_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "rule":
                        "best mean validation score on the agent's own goal at noise 0.4",
                        "chosen": chosen}, indent=2), encoding="utf-8")
    return chosen


# --------------------------------------------------------------------------
# Test, contrasts and summary
# --------------------------------------------------------------------------
def score_job(args):
    hidden, th, sigma, cfg = args
    if "test" not in _BANK:
        _BANK["test"] = E.make_bank(cfg["root_seed"], E.SPLIT_TEST, range(*cfg["test_ids"]))
    tr = evaluate(hidden, th, _BANK["test"], cfg["budget"], sigma)
    return tr.rmse[-1], tr.ari[-1], tr.queries.astype(np.int16)


def test_all(cfg, chosen, finals, out, workers):
    pol = {(j["objective"], j["replicate"]): (j["hidden"], r[f"theta_{chosen[j['objective']]['updates']}"])
           for j, r in finals}
    todo = [(o, sg, r) for o in E.OBJECTIVES for sg in (0.4, 0.8) for r in range(cfg["final_seeds"])]
    arr = {}
    with Pool(workers) as pool:
        res = pool.map(score_job, [(*pol[(o, r)], sg, cfg) for o, sg, r in todo], chunksize=2)
    for (o, sg, _), vals in zip(todo, res):
        for name, v in zip(("rmse", "ari", "queries"), vals):
            arr.setdefault(f"dqn_{o}__{sg}__{name}", []).append(v)
    arr = {k: np.stack(v) for k, v in arr.items()}
    np.savez_compressed(out / "scores.npz", **arr)
    return arr


def contrasts(cfg, a, out):
    """Crossed bootstrap over training runs and tables, with the draws used in extension.py."""
    n, N, D = cfg["final_seeds"], cfg["test_ids"][1] - cfg["test_ids"][0], cfg["bootstrap_draws"]
    rng = np.random.default_rng(np.random.SeedSequence(cfg["root_seed"], spawn_key=(E.PURPOSE_BOOTSTRAP, 77)))
    R = rng.multinomial(n, np.full(n, 1 / n), D).astype(float)
    C = rng.multinomial(N, np.full(N, 1 / N), D).astype(float)
    g = lambda s, sg, m: a[f"{s}__{sg}__{m}"]
    rule = lambda sg, m: np.broadcast_to(a[f"uncertainty__{sg}__{m}"].mean(0), (n, N))
    P, G = "dqn_rmse", "dqn_ari"
    defs = {"H1 dqn": g(G, 0.4, "rmse") - g(P, 0.4, "rmse"),
            "H2 dqn": (g(G, 0.8, "ari") - g(P, 0.8, "ari")) - (g(G, 0.4, "ari") - g(P, 0.4, "ari"))}
    for sg in (0.4, 0.8):
        defs[f"RMSE G-P dqn {sg}"] = g(G, sg, "rmse") - g(P, sg, "rmse")
        defs[f"ARI G-P dqn {sg}"] = g(G, sg, "ari") - g(P, sg, "ari")
        defs[f"RMSE P-uncertainty dqn {sg}"] = g(P, sg, "rmse") - rule(sg, "rmse")
        defs[f"ARI G-uncertainty dqn {sg}"] = g(G, sg, "ari") - rule(sg, "ari")
        for other in ("mlp", "linear", "original"):
            defs[f"RMSE P dqn-{other} {sg}"] = g(P, sg, "rmse") - g(f"{other}_rmse", sg, "rmse")
            defs[f"ARI G dqn-{other} {sg}"] = g(G, sg, "ari") - g(f"{other}_ari", sg, "ari")
    rows = []
    for name, x in defs.items():
        lo, hi = np.percentile(X.bootstrap_means(x, R, C), (2.5, 97.5))
        s = x.mean(1)
        rows.append(dict(contrast=name, estimate=x.mean(), ci_lo=lo, ci_hi=hi, runs_positive=int((s > 0).sum()),
                         run_min=s.min(), run_max=s.max()))
    with open(out / "contrasts.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, list(rows[0])); w.writeheader(); w.writerows(rows)
    return rows


def write_results(cfg, chosen, a, rows, out):
    L = ["# DQN compared with REINFORCE (exploratory)", "",
         f"{cfg['budget']} queries. Test tables {cfg['test_ids'][0]}-{cfg['test_ids'][1] - 1}, the same as for the "
         f"REINFORCE network. {cfg['final_seeds']} training runs per agent. 95% crossed-bootstrap intervals, unadjusted.",
         "", "## Settings chosen on validation", "",
         "| Goal | Hidden units | Learning rate | Discount | Target copied every | Iterations | At edge of range |",
         "|---|---|---|---|---|---|---|"]
    for o, r in chosen.items():
        L.append(f"| {o} | {r['hidden']} | {r['lr']} | {r['gamma']} | {r['sync']} iterations | {r['updates']} | "
                 f"{', '.join(r['at_edge']) or 'no'} |")
    L += ["", "## Mean test scores", "", "| Method | RMSE 0.4 | RMSE 0.8 | ARI 0.4 | ARI 0.8 |", "|---|---|---|---|---|"]
    slots = ("dqn_rmse", "dqn_ari", "mlp_rmse", "mlp_ari", "linear_rmse", "linear_ari", "original_rmse",
             "original_ari", "uncertainty", "random")
    for s in slots:
        L.append(f"| {s} | " + " | ".join(f"{a[f'{s}__{sg}__{m}'].mean():.4f}" for m in ("rmse", "ari") for sg in (0.4, 0.8)) + " |")
    L += ["", "## Mean score of each training run (noise 0.4, own goal)", ""]
    for s, m in (("dqn_rmse", "rmse"), ("mlp_rmse", "rmse"), ("dqn_ari", "ari"), ("mlp_ari", "ari")):
        L.append(f"- {s}: " + ", ".join(f"{v:.4f}" for v in np.sort(a[f"{s}__0.4__{m}"].mean(1))))
    L += ["", "## Queries: distinct users and items per table (noise 0.4)", "", "| Agent | Users | Items |", "|---|---|---|"]
    for s in slots[:4]:
        q = np.moveaxis(a[f"{s}__0.4__queries"], 1, -1).reshape(-1, cfg["budget"])
        L.append(f"| {s} | " + " | ".join(f"{np.mean([len(np.unique(v)) for v in f]):.2f}" for f in (q // 12, q % 12)) + " |")
    L += ["", "## Contrasts", "", "| Contrast | Estimate | 95% interval | Runs above zero |", "|---|---|---|---|"]
    L += [f"| {r['contrast']} | {r['estimate']:+.4f} | [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}] | "
          f"{r['runs_positive']}/{cfg['final_seeds']} |" for r in rows]
    (out / "results.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    out, runs = Path(args.out), X.HERE / "runs"
    for name in ("full", "extension_v1"):
        if (runs / name).resolve() in (out.resolve(), *out.resolve().parents):
            raise SystemExit(f"refusing to write inside runs/{name}")
    (out / "fits").mkdir(parents=True, exist_ok=True)
    cpath = out / "config.json"
    if cpath.exists() and json.loads(cpath.read_text(encoding="utf-8")) != cfg:
        raise SystemExit(f"{out} holds a run with a different configuration")
    cpath.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    settings = [dict(zip(KEYS, v)) for v in itertools.product(*(cfg["search"][k] for k in KEYS))]
    screen = [dict(c, objective=o, replicate=r, phase=E.PHASE_SCREEN, updates=max(cfg["checkpoints"]))
              for r in range(cfg["screening_seeds"]) for c in settings for o in E.OBJECTIVES]
    chosen = select(cfg, run_all(cfg, screen, out, args.workers, "tuning"), out)
    print("chosen:", json.dumps(chosen), flush=True)
    final = [dict({k: c[k] for k in KEYS}, objective=o, replicate=r, phase=E.PHASE_FINAL, updates=c["updates"])
             for o, c in chosen.items() for r in range(cfg["final_seeds"])]
    a = test_all(cfg, chosen, run_all(cfg, final, out, args.workers, "final runs"), out, args.workers)
    lo, hi = (v - 1000 for v in cfg["test_ids"])  # extension_v1 holds tables 1000-2999, in order
    with np.load(runs / "extension_v1/scores.npz") as z:  # read only
        a.update({k: (z[k][:, :, lo:hi] if k.endswith("queries") else z[k][:, lo:hi]) for k in z.files})
    write_results(cfg, chosen, a, contrasts(cfg, a, out), out)
    print("done:", out / "results.md", flush=True)


if __name__ == "__main__":
    main()

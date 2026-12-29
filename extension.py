"""Exploratory extension: a neural network policy and a wider hyperparameter search.

The original study (``runs/full``) used a linear softmax policy and tuned only the
learning rate.  This extension asks whether a more flexible policy or wider tuning
changes the conclusions at the primary budget.

Design (fixed in the configuration file before anything is trained)
* Two policy classes see the same eight features, tables, rewards and estimator:
  ``linear`` (8 weights) and ``mlp`` (one tanh hidden layer applied to every cell).
* Both are trained with REINFORCE, a leave-one-out baseline and Adam.  The search
  covers the learning rate, an entropy bonus, the batch size, the training length
  and, for the network, the hidden size.
* Selection uses the validation tables only and is saved before testing.
* Testing uses NEW tables (ids that the original study never generated), so the
  comparison does not reuse tables whose results were already known.

Nothing here writes to ``runs/full``; its saved weights are only read.

Usage
    python extension.py --config configs/extension_v1.json --out runs/extension_v1 --workers 6
Completed fits are cached, so repeating the command continues an interrupted run.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")  # one thread per worker process

import argparse
import csv
import hashlib
import itertools
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import experiment as E

HERE = Path(__file__).resolve().parent
PURPOSE_INIT = 5  # spawn-key purpose code; 1-4 are used by the original study
FEATURES = list(range(len(E.FEATURE_NAMES)))
F = len(FEATURES)


# --------------------------------------------------------------------------
# Policies: scores and their reverse-mode gradient
# --------------------------------------------------------------------------
class Linear:
    name = "linear"
    dtype = np.float64

    def __init__(self, hidden=0):
        self.size = F

    def init(self, rng):
        return np.zeros(F)

    def hidden(self, theta, x):
        return x

    def output(self, theta, a):
        return a @ theta

    def scores(self, theta, x):
        return x @ theta

    def backward(self, theta, x, g, a=None):
        """Gradient of sum(g * scores) with respect to theta."""
        return np.tensordot(g, x, axes=g.ndim)


class MLP:
    """score(cell) = v . tanh(W' x + b): one small network shared by all cells."""
    name = "mlp"
    dtype = np.float32  # single precision inside the training loop, for speed

    def __init__(self, hidden):
        self.h = int(hidden)
        self.size = F * self.h + 2 * self.h

    def unpack(self, theta):
        k = F * self.h
        return theta[:k].reshape(F, self.h), theta[k:k + self.h], theta[k + self.h:]

    def init(self, rng):
        """Random first layer; zero output layer, so training starts from a uniform policy."""
        theta = np.zeros(self.size)
        theta[:F * self.h] = rng.standard_normal(F * self.h) / np.sqrt(F)
        return theta

    def hidden(self, theta, x):
        W, b, _ = self.unpack(theta)
        return np.tanh(x @ W.astype(x.dtype) + b.astype(x.dtype))

    def output(self, theta, a):
        return a @ self.unpack(theta)[2].astype(a.dtype)

    def scores(self, theta, x):
        return self.output(theta, self.hidden(theta, x))

    def backward(self, theta, x, g, a=None):
        """``a`` may hold the hidden activations already computed for ``x``."""
        v = self.unpack(theta)[2].astype(x.dtype)
        x, g = x.reshape(-1, F), g.reshape(-1).astype(x.dtype)
        if a is None:
            a = self.hidden(theta, x)
        s = (1.0 - a * a) * v * g[:, None]
        return np.concatenate([(x.T @ s).ravel(), s.sum(axis=0), a.T @ g]).astype(np.float64)


def make_policy(kind, hidden=0):
    return {"linear": Linear, "mlp": MLP}[kind](hidden)


def softmax(scores, legal):
    z = np.where(legal, scores, -np.inf)
    z = z - z.max(axis=-1, keepdims=True)
    e = np.where(legal, np.exp(z), 0.0)
    return e / e.sum(axis=-1, keepdims=True)


def score_cotangent(prob, action, adv, entropy):
    """d/d(scores) of [adv * log pi(action) + entropy * H(pi)] for every decision."""
    g = -adv[..., None] * prob
    np.put_along_axis(g, action[..., None], np.take_along_axis(g, action[..., None], -1) + adv[..., None], -1)
    if entropy:
        logp = np.log(np.where(prob > 0, prob, 1.0))
        H = -(prob * logp).sum(axis=-1, keepdims=True)
        g -= entropy * prob * (logp + H)
    return g


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------
def train(cfg, job, bank_for=None):
    """Train one policy; returns {updates: weights} at the checkpoints and a log."""
    pol = make_policy(job["kind"], job["hidden"])
    B, K, root = cfg["budget"], job["episodes"], cfg["root_seed"]
    ss = np.random.SeedSequence(root, spawn_key=(PURPOSE_INIT, job["phase"], job["replicate"]))
    theta = pol.init(np.random.default_rng(ss))
    m1, m2 = np.zeros(pol.size), np.zeros(pol.size)
    b1, b2, eps = 0.9, 0.999, 1e-8
    spec = E.TrainSpec(job["objective"], B, job["lr"], job["phase"], job["replicate"], job["updates"], K, root)
    saved, log = {}, []
    for upd in range(job["updates"]):
        bank = bank_for(spec, upd) if bank_for else E.training_bank(spec, upd)
        X = E.ratings(bank, spec.sigma, spec.strength)
        rng = E.action_rng(spec, upd)
        feats, hid, masks = [], [], []  # legal cells only: the others have zero gradient
        probs = np.empty((B, K, E.N_CELLS))
        acts = np.empty((B, K), dtype=np.int64)

        def choose(t, fit, legal):
            feats.append(E.build_features(fit)[legal].astype(pol.dtype))
            hid.append(pol.hidden(theta, feats[t]))
            masks.append(legal)
            s = np.zeros(legal.shape)
            s[legal] = pol.output(theta, hid[t])
            probs[t] = softmax(s, legal)
            acts[t] = E.sample_categorical(probs[t], rng)
            return acts[t]

        traj = E.rollout(X, bank["hold"], bank["init"], bank["z"], B, choose, spec.ridge)
        U = E.utility(job["objective"], traj.rmse, traj.ari)
        G = U[-1] - U[:-1]
        adv = G - (G.sum(axis=1, keepdims=True) - G) / (K - 1)
        g = score_cotangent(probs, acts, adv, job["entropy"])[np.stack(masks)]
        grad = pol.backward(theta, np.concatenate(feats), g, np.concatenate(hid)) / K
        if not np.all(np.isfinite(grad)):
            raise FloatingPointError(f"non-finite gradient at update {upd}")
        m1 = b1 * m1 + (1 - b1) * grad
        m2 = b2 * m2 + (1 - b2) * grad ** 2
        theta = theta + job["lr"] * (m1 / (1 - b1 ** (upd + 1))) / (np.sqrt(m2 / (1 - b2 ** (upd + 1))) + eps)
        log.append((traj.rmse[-1].mean(), traj.ari[-1].mean()))
        if upd + 1 in cfg["checkpoints"]:
            saved[upd + 1] = theta.copy()
    return saved, np.array(log)


def evaluate(kind, hidden, theta, bank, budget, sigma):
    pol = make_policy(kind, hidden)
    X = E.ratings(bank, sigma)
    return E.rollout(X, bank["hold"], bank["init"], bank["z"], budget,
                     lambda t, fit, legal: E.greedy_action(pol.scores(theta, E.build_features(fit)), legal))


# --------------------------------------------------------------------------
# Jobs and cache
# --------------------------------------------------------------------------
def configurations(cfg):
    out = []
    for kind, g in cfg["search"].items():
        for hidden, lr, ent, K in itertools.product(g["hidden"], g["lr"], g["entropy"], g["episodes"]):
            out.append(dict(kind=kind, hidden=hidden, lr=lr, entropy=ent, episodes=K))
    return out


def job_id(cfg, job):
    ident = dict(job, budget=cfg["budget"], root=cfg["root_seed"], checkpoints=cfg["checkpoints"], code="ext-v1")
    return hashlib.sha256(json.dumps(ident, sort_keys=True).encode()).hexdigest()[:16]


_VAL = {}


def run_job(args):
    """Worker: train (or load) one policy.  Screening jobs are also scored on validation."""
    cfg, job, out = args
    path = Path(out) / "fits" / f"{job_id(cfg, job)}.npz"
    if not path.exists():
        t0 = time.time()
        saved, log = train(cfg, job)
        arrays = {f"theta_{k}": v for k, v in saved.items()}
        if job["phase"] == E.PHASE_SCREEN:
            if not _VAL:
                _VAL.update(E.make_bank(cfg["root_seed"], E.SPLIT_VALIDATION, range(cfg["validation_matrices"])))
            for k, th in saved.items():
                tr = evaluate(job["kind"], job["hidden"], th, _VAL, cfg["budget"], 0.4)
                arrays[f"val_{k}"] = np.array([tr.rmse[-1].mean(), tr.ari[-1].mean()])
        tmp = path.with_suffix(f".{os.getpid()}.tmp.npz")
        np.savez(tmp, log=log, job=np.array(json.dumps(job)), seconds=np.array(time.time() - t0), **arrays)
        tmp.replace(path)
    with np.load(path) as z:
        return job, {k: z[k] for k in z.files if k != "job"}


def run_all(cfg, jobs, out, workers, label):
    t0, res = time.time(), []
    jobs = sorted(jobs, key=lambda j: -j["episodes"] * j["updates"])
    with Pool(workers) as pool:
        for i, r in enumerate(pool.imap_unordered(run_job, [(cfg, j, str(out)) for j in jobs]), 1):
            res.append(r)
            if i % 20 == 0 or i == len(jobs):
                print(f"{label}: {i}/{len(jobs)} after {(time.time() - t0) / 60:.1f} min", flush=True)
    return res


# --------------------------------------------------------------------------
# Selection (validation only)
# --------------------------------------------------------------------------
KEYS = ("kind", "hidden", "lr", "entropy", "episodes")


def select(cfg, results, out):
    table = {}
    for job, r in results:
        for ck in cfg["checkpoints"]:
            key = (job["objective"], *(job[k] for k in KEYS), ck)
            table.setdefault(key, []).append((job["replicate"], *r[f"val_{ck}"]))
    rows, best = [], {}
    for key in sorted(table):
        v = np.array(sorted(table[key]))
        assert len(v) == cfg["screening_seeds"]
        row = dict(zip(("objective", *KEYS, "updates"), key), val_rmse=v[:, 1].mean(), val_ari=v[:, 2].mean())
        rows.append(row)
        score = round(-row["val_rmse"] if key[0] == "rmse" else row["val_ari"], 12)
        slot = f"{key[1]}_{key[0]}"
        if slot not in best or score > best[slot][0]:  # ties keep the earlier (smaller) setting
            best[slot] = (score, row)
    with open(out / "tuning.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, list(rows[0])); w.writeheader(); w.writerows(rows)
    chosen = {}
    for slot, (_, row) in best.items():
        g = cfg["search"][row["kind"]]
        edges = [k for k, vals in (("lr", g["lr"]), ("updates", cfg["checkpoints"]))
                 if row[k] in (min(vals), max(vals))]
        chosen[slot] = dict(row, at_edge=edges)
    path = out / "selection.json"
    if path.exists():
        assert json.loads(path.read_text(encoding="utf-8"))["chosen"] == json.loads(json.dumps(chosen)), \
            "recomputed selection differs from the saved one"
    else:
        path.write_text(json.dumps({"saved_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "rule":
                        "best mean validation score on the policy's own goal at noise 0.4, per policy class",
                        "chosen": chosen}, indent=2), encoding="utf-8")
    return chosen


# --------------------------------------------------------------------------
# Test on new tables
# --------------------------------------------------------------------------
def score_job(args):
    kind, hidden, theta, sigma, cfg = args
    if "test" not in _VAL:
        lo, hi = cfg["test_ids"]
        _VAL["test"] = E.make_bank(cfg["root_seed"], E.SPLIT_TEST, range(lo, hi))
    tr = evaluate(kind, hidden, theta, _VAL["test"], cfg["budget"], sigma)
    return tr.rmse[-1], tr.ari[-1], tr.queries.astype(np.int16)


def heuristic_job(args):
    name, stream, sigma, cfg = args
    lo, hi = cfg["test_ids"]
    if "test" not in _VAL:
        _VAL["test"] = E.make_bank(cfg["root_seed"], E.SPLIT_TEST, range(lo, hi))
    keys = E.tie_keys(cfg["root_seed"], E.SPLIT_TEST, stream, range(lo, hi), cfg["budget"])
    tr = E.evaluate_heuristic(name, _VAL["test"], cfg["budget"], sigma, keys)
    return tr.rmse[-1], tr.ari[-1], tr.queries.astype(np.int16)


def test_all(cfg, chosen, finals, out, workers):
    n = cfg["final_seeds"]
    pols = {}
    for job, r in finals:
        slot = f"{job['kind']}_{job['objective']}"
        pols[(slot, job["replicate"])] = (job["kind"], job["hidden"], r[f"theta_{chosen[slot]['updates']}"])
    with np.load(HERE / "runs/full/weights.npz") as w:  # read only
        for obj in E.OBJECTIVES:
            for rep in range(n):
                pols[(f"original_{obj}", rep)] = ("linear", 0, w[f"main__B{cfg['budget']}__{obj}__r{rep}"])
    slots = sorted({s for s, _ in pols})
    todo = [(s, sg, r) for s in slots for sg in (0.4, 0.8) for r in range(n)]
    rules = [(h, sg, s) for h in E.HEURISTICS for sg in (0.4, 0.8) for s in range(cfg["heuristic_streams"])]
    arr = {}
    with Pool(workers) as pool:
        res = pool.map(score_job, [(*pols[(s, r)], sg, cfg) for s, sg, r in todo], chunksize=4)
        res_h = pool.map(heuristic_job, [(h, s, sg, cfg) for h, sg, s in rules], chunksize=4)
    for keys, vals in ((todo, res), (rules, res_h)):
        for (s, sg, _), (rm, ar, qu) in zip(keys, vals):
            for m, v in (("rmse", rm), ("ari", ar), ("queries", qu)):
                arr.setdefault(f"{s}__{sg}__{m}", []).append(v)
    arr = {k: np.stack(v) for k, v in arr.items()}
    np.savez_compressed(out / "scores.npz", **arr)
    return arr


# --------------------------------------------------------------------------
# Contrasts: crossed bootstrap over training runs and tables
# --------------------------------------------------------------------------
def bootstrap_means(x, R, C):
    """x (runs, tables); R, C are resampling count matrices. Returns one mean per draw."""
    return np.einsum("dr,rc,dc->d", R, x, C, optimize=True) / (x.shape[0] * x.shape[1])


def contrasts(cfg, a, out):
    n, N = cfg["final_seeds"], cfg["test_ids"][1] - cfg["test_ids"][0]
    rng = np.random.default_rng(np.random.SeedSequence(cfg["root_seed"], spawn_key=(E.PURPOSE_BOOTSTRAP, 77)))
    D = cfg["bootstrap_draws"]
    R = rng.multinomial(n, np.full(n, 1 / n), D).astype(float)
    C = rng.multinomial(N, np.full(N, 1 / N), D).astype(float)
    g = lambda s, sg, m: a[f"{s}__{sg}__{m}"]
    rule = lambda h, sg, m: np.broadcast_to(a[f"{h}__{sg}__{m}"].mean(0), (n, N))
    defs = {}
    for c in ("original", "linear", "mlp"):
        P, Gp = f"{c}_rmse", f"{c}_ari"
        defs[f"H1 {c}"] = g(Gp, 0.4, "rmse") - g(P, 0.4, "rmse")
        defs[f"H2 {c}"] = ((g(Gp, 0.8, "ari") - g(P, 0.8, "ari")) - (g(Gp, 0.4, "ari") - g(P, 0.4, "ari")))
        for sg in (0.4, 0.8):
            defs[f"RMSE G-P {c} {sg}"] = g(Gp, sg, "rmse") - g(P, sg, "rmse")
            defs[f"ARI G-P {c} {sg}"] = g(Gp, sg, "ari") - g(P, sg, "ari")
            defs[f"RMSE P-uncertainty {c} {sg}"] = g(P, sg, "rmse") - rule("uncertainty", sg, "rmse")
            defs[f"ARI G-uncertainty {c} {sg}"] = g(Gp, sg, "ari") - rule("uncertainty", sg, "ari")
    for sg in (0.4, 0.8):
        for x, y in (("mlp", "linear"), ("linear", "original"), ("mlp", "original")):
            defs[f"RMSE P {x}-{y} {sg}"] = g(f"{x}_rmse", sg, "rmse") - g(f"{y}_rmse", sg, "rmse")
            defs[f"ARI G {x}-{y} {sg}"] = g(f"{x}_ari", sg, "ari") - g(f"{y}_ari", sg, "ari")
    rows = []
    for name, x in defs.items():
        lo, hi = np.percentile(bootstrap_means(x, R, C), (2.5, 97.5))
        s = x.mean(1)
        rows.append(dict(contrast=name, estimate=x.mean(), ci_lo=lo, ci_hi=hi, runs_positive=int((s > 0).sum()),
                         run_min=s.min(), run_max=s.max()))
    with open(out / "contrasts.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, list(rows[0])); w.writeheader(); w.writerows(rows)
    return rows


def write_results(cfg, chosen, a, rows, out):
    L = ["# Extension: neural network policy and wider tuning (exploratory)", "",
         f"{cfg['budget']} queries. Test tables {cfg['test_ids'][0]}-{cfg['test_ids'][1] - 1}, not used by the original "
         f"study. {cfg['final_seeds']} training runs per policy. 95% crossed-bootstrap intervals, unadjusted.", "",
         "## Settings chosen on validation", "",
         "| Policy | Learning rate | Entropy bonus | Tables per update | Updates | Hidden units | At edge of range |",
         "|---|---|---|---|---|---|---|"]
    for s, r in sorted(chosen.items()):
        L.append(f"| {s} | {r['lr']} | {r['entropy']} | {r['episodes']} | {r['updates']} | {r['hidden'] or '-'} | "
                 f"{', '.join(r['at_edge']) or 'no'} |")
    L += ["", "## Mean test scores", "", "| Method | RMSE 0.4 | RMSE 0.8 | ARI 0.4 | ARI 0.8 |", "|---|---|---|---|---|"]
    for s in sorted({k.split("__")[0] for k in a}):
        L.append(f"| {s} | " + " | ".join(f"{a[f'{s}__{sg}__{m}'].mean():.4f}" for m in ("rmse", "ari") for sg in (0.4, 0.8)) + " |")
    L += ["", "## Queries: distinct users and items per table (noise 0.4)", "", "| Policy | Users | Items |", "|---|---|---|"]
    for s in sorted({k.split("__")[0] for k in a}):
        q = a[f"{s}__0.4__queries"]
        cnt = [np.mean([len(np.unique(v)) for v in np.moveaxis(f, 1, -1).reshape(-1, cfg["budget"])])
               for f in (q // 12, q % 12)]
        L.append(f"| {s} | {cnt[0]:.2f} | {cnt[1]:.2f} |")
    L += ["", "## Contrasts", "", "| Contrast | Estimate | 95% interval | Runs above zero |", "|---|---|---|---|"]
    L += [f"| {r['contrast']} | {r['estimate']:+.4f} | [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}] | {r['runs_positive']}/{cfg['final_seeds']} |" for r in rows]
    (out / "results.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    out = Path(args.out)
    full = (HERE / "runs/full").resolve()
    if full in (out.resolve(), *out.resolve().parents):
        raise SystemExit("refusing to write inside runs/full")
    (out / "fits").mkdir(parents=True, exist_ok=True)
    cpath = out / "config.json"
    if cpath.exists() and json.loads(cpath.read_text(encoding="utf-8")) != cfg:
        raise SystemExit(f"{out} holds a run with a different configuration")
    cpath.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    top = max(cfg["checkpoints"])
    screen = [dict(c, objective=o, replicate=r, phase=E.PHASE_SCREEN, updates=top)
              for c in configurations(cfg) for o in E.OBJECTIVES for r in range(cfg["screening_seeds"])]
    chosen = select(cfg, run_all(cfg, screen, out, args.workers, "tuning"), out)
    print("chosen:", json.dumps(chosen), flush=True)
    final = [dict({k: c[k] for k in KEYS}, objective=c["objective"], replicate=r, phase=E.PHASE_FINAL,
                  updates=c["updates"]) for c in chosen.values() for r in range(cfg["final_seeds"])]
    finals = run_all(cfg, final, out, args.workers, "final runs")
    a = test_all(cfg, chosen, finals, out, args.workers)
    rows = contrasts(cfg, a, out)
    write_results(cfg, chosen, a, rows, out)
    print("done:", out / "results.md", flush=True)


if __name__ == "__main__":
    main()

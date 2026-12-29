"""Core of the task-aware active matrix completion study.

Contents
--------
* Simulator: 12 x 12 rating matrices ``X = a + s*z*b (+ nuis*u*c) + sigma*eps``
  with balanced hidden groups, fixed initial / holdout / queryable splits.
* Shared estimator: rank-one "two groups along one item direction" fit that
  only ever sees ``where(M, X, 0)`` and ``M``.
* Linear softmax policy over the eight candidate features, REINFORCE with a
  leave-one-out baseline and Adam ascent.
* Heuristic baselines (random, coverage, leverage, uncertainty) and greedy
  adaptive / fixed-order evaluation of learned policies.

Information boundary
--------------------
Only :func:`rollout` and the scorers (:func:`rmse_holdout`, :func:`ari`) touch
the complete matrix ``X`` and the true labels.  :func:`fit_estimator` receives
``where(M, X, 0)`` and ``M`` (and verifies that unobserved entries are zero).
Policies receive only the feature tensor and the legal mask.  Heuristics
receive only estimator outputs (computed from observed data) and the legal mask.

Tie handling
------------
* Leading eigenvector: ``numpy.linalg.eigh`` returns eigenvalues in ascending
  order; we take the last column.  If the top eigenvalue is degenerate the
  returned basis vector is the deterministic LAPACK choice for that input.
  The eigenvector sign is fixed so that its largest-magnitude entry (lowest
  index among equal magnitudes) is positive.  All outputs used downstream
  (Xhat, |w|, |v|, |d|, L, U, the ARI of zhat) are invariant to that sign.
* ``zhat = 1`` when ``w >= 0`` (so ``w == 0`` goes to group 1).  Group names
  are arbitrary; ARI is invariant to swapping them.
* Learned policies, greedy: masked argmax, ties -> lowest row-major cell index.
* Heuristics: cells within ``1e-12 * (1 + |best|)`` of the best legal score
  are tied and broken uniformly at random using a pre-drawn, per-matrix,
  per-stream key array (reproducible and identical across noise levels).
"""
from __future__ import annotations

import argparse
import hashlib
from dataclasses import dataclass

import numpy as np

# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------
N_USERS = 12
N_ITEMS = 12
N_CELLS = N_USERS * N_ITEMS
N_INITIAL = 3
N_HOLDOUT = 2
N_QUERYABLE = N_ITEMS - N_INITIAL - N_HOLDOUT  # 7 per row, 84 in total
MAX_BUDGET = N_USERS * N_QUERYABLE  # 84

FEATURE_NAMES = (
    "n_row_over_3",
    "count_col_over_4",
    "row_std",
    "abs_w",
    "abs_v",
    "abs_d",
    "log1p_L",
    "U",
)
HEURISTICS = ("random", "coverage", "leverage", "uncertainty")  # table order
OBJECTIVES = ("rmse", "ari")

# SeedSequence spawn-key purpose / split codes (explicit numeric keys).
PURPOSE_DATA = 1
PURPOSE_ACTION = 2
PURPOSE_TIES = 3
PURPOSE_BOOTSTRAP = 4
SPLIT_TRAIN = 0
SPLIT_VALIDATION = 1
SPLIT_TEST = 2
PHASE_SCREEN = 0
PHASE_FINAL = 1

TIE_TOL = 1e-12


# --------------------------------------------------------------------------
# Simulator
# --------------------------------------------------------------------------
def standardize(x: np.ndarray) -> np.ndarray:
    """Center and divide by the population (ddof=0) standard deviation."""
    x = x - x.mean()
    return x / x.std()


def case_seedseq(root: int, split: int, matrix_id: int, extra: tuple = ()) -> np.random.SeedSequence:
    return np.random.SeedSequence(root, spawn_key=(PURPOSE_DATA, split, *extra, int(matrix_id)))


def generate_case(seedseq: np.random.SeedSequence, user_sd: float = 1.2) -> dict:
    """Draw one matrix's latent quantities and masks (noise level is applied later)."""
    rng = np.random.default_rng(seedseq)
    a = rng.normal(0.0, user_sd, N_USERS)
    z = rng.permutation(np.repeat(np.array([1, -1], dtype=np.int8), N_USERS // 2))
    b = standardize(rng.standard_normal(N_ITEMS))
    eps = rng.standard_normal((N_USERS, N_ITEMS))
    perms = rng.permuted(np.tile(np.arange(N_ITEMS), (N_USERS, 1)), axis=1)
    init = np.zeros((N_USERS, N_ITEMS), dtype=bool)
    hold = np.zeros((N_USERS, N_ITEMS), dtype=bool)
    rows = np.arange(N_USERS)[:, None]
    init[rows, perms[:, :N_INITIAL]] = True
    hold[rows, perms[:, N_INITIAL:N_INITIAL + N_HOLDOUT]] = True
    # Nuisance draws come last so they never change the draws above.
    u = rng.standard_normal(N_USERS)
    c = standardize(rng.standard_normal(N_ITEMS))
    return dict(a=a, z=z, b=b, eps=eps, init=init, hold=hold, u=u, c=c)


def make_bank(root: int, split: int, ids, extra: tuple = (), user_sd: float = 1.2) -> dict:
    """Stack independently seeded cases.  Matrix ``id`` always yields the same case."""
    ids = np.asarray(list(ids), dtype=np.int64)
    cases = [generate_case(case_seedseq(root, split, i, extra), user_sd) for i in ids]
    bank = {k: np.stack([cs[k] for cs in cases]) for k in cases[0]}
    bank["ids"] = ids
    return bank


def ratings(bank: dict, sigma: float, strength: float = 0.8, nuisance: float = 0.0) -> np.ndarray:
    """Complete rating matrices for a bank at the requested noise / signal setting."""
    X = (bank["a"][:, :, None]
         + strength * bank["z"][:, :, None].astype(np.float64) * bank["b"][:, None, :]
         + sigma * bank["eps"])
    if nuisance:
        X = X + nuisance * bank["u"][:, :, None] * bank["c"][:, None, :]
    return X


def bank_fingerprint(bank: dict) -> str:
    h = hashlib.sha256()
    for k in sorted(bank):
        arr = np.ascontiguousarray(bank[k])
        h.update(k.encode())
        h.update(str(arr.dtype).encode())
        h.update(str(arr.shape).encode())
        h.update(arr.tobytes())
    return h.hexdigest()


def validate_budget(budget) -> int:
    if isinstance(budget, bool) or not isinstance(budget, (int, np.integer)):
        raise ValueError(f"budget must be an integer, got {budget!r}")
    if not 0 <= int(budget) <= MAX_BUDGET:
        raise ValueError(f"budget must be in [0, {MAX_BUDGET}], got {budget}")
    return int(budget)


# --------------------------------------------------------------------------
# Estimator
# --------------------------------------------------------------------------
@dataclass
class EstimatorFit:
    n: np.ndarray        # (N, 12) observed count per user
    count: np.ndarray    # (N, 12) observed count per item
    mu: np.ndarray       # (N, 12)
    row_std: np.ndarray  # (N, 12)
    v: np.ndarray        # (N, 12) item direction, scaled to norm sqrt(12)
    d: np.ndarray        # (N, 12, 12)
    D: np.ndarray        # (N, 12)
    w: np.ndarray        # (N, 12)
    Xhat: np.ndarray     # (N, 12, 12)
    zhat: np.ndarray     # (N, 12) in {0, 1}
    L: np.ndarray        # (N, 12, 12)
    U: np.ndarray        # (N, 12, 12)


def fit_estimator(Xobs: np.ndarray, M: np.ndarray, ridge: float = 1.0) -> EstimatorFit:
    """Fit the shared estimator from observed entries only.

    ``Xobs`` must equal ``where(M, X, 0)``; non-zero unobserved entries raise.
    """
    Xobs = np.asarray(Xobs, dtype=np.float64)
    M = np.asarray(M, dtype=bool)
    if Xobs.shape != M.shape or Xobs.ndim != 3:
        raise ValueError("Xobs and M must both have shape (N, 12, 12)")
    if np.any(Xobs[~M] != 0.0):
        raise ValueError("estimator received non-zero values outside the observed mask")
    Mf = M.astype(np.float64)
    N = Xobs.shape[0]
    n = Mf.sum(axis=2)
    if np.any(n == 0):
        raise ValueError("every user needs at least one observation")
    count = Mf.sum(axis=1)
    mu = Xobs.sum(axis=2) / n
    R = (Xobs - mu[:, :, None]) * Mf
    row_std = np.sqrt((R ** 2).sum(axis=2) / n)
    C = np.einsum("kij,kil->kjl", R, R)
    _, vecs = np.linalg.eigh(C)
    v = vecs[:, :, -1]
    pivot = np.argmax(np.abs(v), axis=1)
    sign = np.sign(v[np.arange(N), pivot])
    sign[sign == 0] = 1.0
    v = v * sign[:, None] * np.sqrt(N_ITEMS)
    vbar = (Mf * v[:, None, :]).sum(axis=2) / n
    d = v[:, None, :] - vbar[:, :, None]
    D = ridge + (Mf * d ** 2).sum(axis=2)
    w = (R * d).sum(axis=2) / D
    Xhat = mu[:, :, None] + w[:, :, None] * d
    zhat = (w >= 0).astype(np.int8)
    L = 1.0 / n[:, :, None] + d ** 2 / D[:, :, None]
    U = np.abs(d) / (1.0 + np.abs(w) * np.sqrt(D))[:, :, None]
    return EstimatorFit(n, count, mu, row_std, v, d, D, w, Xhat, zhat, L, U)


def build_features(fit: EstimatorFit, feature_idx=None) -> np.ndarray:
    """Candidate features, shape (N, 144, F), in FEATURE_NAMES order."""
    N = fit.n.shape[0]
    shape = (N, N_USERS, N_ITEMS)
    cols = [
        np.broadcast_to((fit.n / 3.0)[:, :, None], shape),
        np.broadcast_to((fit.count / 4.0)[:, None, :], shape),
        np.broadcast_to(fit.row_std[:, :, None], shape),
        np.broadcast_to(np.abs(fit.w)[:, :, None], shape),
        np.broadcast_to(np.abs(fit.v)[:, None, :], shape),
        np.abs(fit.d),
        np.log1p(fit.L),
        fit.U,
    ]
    if feature_idx is not None:
        cols = [cols[i] for i in feature_idx]
    return np.stack(cols, axis=-1).reshape(N, N_CELLS, len(cols))


def feature_indices(names) -> list[int]:
    return [FEATURE_NAMES.index(n) for n in names]


# --------------------------------------------------------------------------
# Scorers (simulator side)
# --------------------------------------------------------------------------
def rmse_holdout(Xhat: np.ndarray, X: np.ndarray, H: np.ndarray) -> np.ndarray:
    """Per-matrix RMSE over that matrix's protected holdout cells."""
    Hf = H.astype(np.float64)
    return np.sqrt(((Xhat - X) ** 2 * Hf).sum(axis=(1, 2)) / Hf.sum(axis=(1, 2)))


def _comb2(x):
    return x * (x - 1) / 2.0


def ari(pred: np.ndarray, true: np.ndarray) -> np.ndarray:
    """Adjusted Rand index between two-cluster labelings, vectorized over rows."""
    p = np.asarray(pred) > 0
    t = np.asarray(true) > 0
    n = p.shape[-1]
    n11 = (p & t).sum(-1)
    n10 = (p & ~t).sum(-1)
    n01 = (~p & t).sum(-1)
    n00 = (~p & ~t).sum(-1)
    index = _comb2(n11) + _comb2(n10) + _comb2(n01) + _comb2(n00)
    sum_p = _comb2(n11 + n10) + _comb2(n01 + n00)
    sum_t = _comb2(n11 + n01) + _comb2(n10 + n00)
    expected = sum_p * sum_t / _comb2(n)
    max_index = 0.5 * (sum_p + sum_t)
    denom = max_index - expected
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(denom == 0, 1.0, (index - expected) / np.where(denom == 0, 1.0, denom))
    return out.astype(np.float64)


# --------------------------------------------------------------------------
# Policy
# --------------------------------------------------------------------------
def masked_logits(features: np.ndarray, theta: np.ndarray, legal: np.ndarray) -> np.ndarray:
    return np.where(legal, features @ theta, -np.inf)


def masked_softmax(features: np.ndarray, theta: np.ndarray, legal: np.ndarray) -> np.ndarray:
    """Numerically stable softmax over all legal cells; illegal cells get exactly 0."""
    if not np.all(legal.any(axis=1)):
        raise ValueError("no legal action available")
    z = masked_logits(features, theta, legal)
    z = z - z.max(axis=1, keepdims=True)
    e = np.where(legal, np.exp(z), 0.0)
    return e / e.sum(axis=1, keepdims=True)


def sample_categorical(prob: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    cdf = np.cumsum(prob, axis=1)
    u = rng.random(prob.shape[0]) * cdf[:, -1]
    return np.argmax(cdf > u[:, None], axis=1)


def greedy_action(scores: np.ndarray, legal: np.ndarray) -> np.ndarray:
    """Masked argmax; ties resolve to the lowest row-major cell index."""
    return np.argmax(np.where(legal, scores, -np.inf), axis=1)


def grad_log_prob(features: np.ndarray, prob: np.ndarray, action: np.ndarray) -> np.ndarray:
    """d/dtheta log pi(a) = phi(a) - E_pi[phi]."""
    k = np.arange(features.shape[0])
    return features[k, action] - np.einsum("kc,kcf->kf", prob, features)


class LinearPolicy:
    """Linear softmax policy.  Sees only features and the legal mask."""

    def __init__(self, theta: np.ndarray):
        self.theta = np.asarray(theta, dtype=np.float64)

    def probs(self, features, legal):
        return masked_softmax(features, self.theta, legal)

    def greedy(self, features, legal):
        return greedy_action(features @ self.theta, legal)

    def scores(self, features):
        return features @ self.theta


# --------------------------------------------------------------------------
# Episodes
# --------------------------------------------------------------------------
@dataclass
class Trajectory:
    rmse: np.ndarray     # (B+1, N)
    ari: np.ndarray      # (B+1, N)
    queries: np.ndarray  # (B, N) flat row-major cell ids
    final_mask: np.ndarray


def rollout(X, H, M0, z, budget, chooser, ridge=1.0, on_step=None) -> Trajectory:
    """Run ``budget`` reveals on private copies of the masks.

    ``chooser(t, fit, legal) -> flat action`` sees only estimator outputs (derived
    from observed entries) and the legal mask.  ``on_step(t, fit)`` is called
    after each refit, t = 0..B (used to record training utilities).
    """
    budget = validate_budget(budget)
    N = X.shape[0]
    M = np.array(M0, dtype=bool, copy=True)
    H = np.asarray(H, dtype=bool)
    if np.any(M & H):
        raise ValueError("initial and holdout masks overlap")
    if budget > int((~M & ~H).sum(axis=(1, 2)).min()):
        raise ValueError("budget exceeds the number of eligible cells")
    rm = np.empty((budget + 1, N))
    ar = np.empty((budget + 1, N))
    queries = np.empty((budget, N), dtype=np.int16)
    k = np.arange(N)
    fit = fit_estimator(np.where(M, X, 0.0), M, ridge)
    rm[0], ar[0] = rmse_holdout(fit.Xhat, X, H), ari(fit.zhat, z)
    if on_step:
        on_step(0, fit)
    for t in range(budget):
        legal = (~M & ~H).reshape(N, N_CELLS)
        a = np.asarray(chooser(t, fit, legal))
        if not np.all(legal[k, a]):
            raise RuntimeError("chooser selected an illegal cell")
        M.reshape(N, N_CELLS)[k, a] = True
        queries[t] = a
        fit = fit_estimator(np.where(M, X, 0.0), M, ridge)
        rm[t + 1], ar[t + 1] = rmse_holdout(fit.Xhat, X, H), ari(fit.zhat, z)
        if on_step:
            on_step(t + 1, fit)
    return Trajectory(rm, ar, queries, M)


def utility(objective: str, traj_rmse, traj_ari):
    if objective == "rmse":
        return -traj_rmse
    if objective == "ari":
        return traj_ari
    raise ValueError(objective)


def rewards(objective: str, traj: Trajectory) -> np.ndarray:
    """Per-step rewards (B, N): RMSE(t)-RMSE(t+1) or ARI(t+1)-ARI(t)."""
    u = utility(objective, traj.rmse, traj.ari)
    return np.diff(u, axis=0)


# --------------------------------------------------------------------------
# Choosers
# --------------------------------------------------------------------------
def adaptive_chooser(theta, feature_idx):
    policy = LinearPolicy(theta)

    def choose(t, fit, legal):
        return policy.greedy(build_features(fit, feature_idx), legal)
    return choose


def fixed_order_chooser(theta, feature_idx):
    """Freeze learned scores at t = 0; afterwards skip unavailable cells."""
    policy = LinearPolicy(theta)
    frozen = {}

    def choose(t, fit, legal):
        if "scores" not in frozen:
            frozen["scores"] = policy.scores(build_features(fit, feature_idx))
        return greedy_action(frozen["scores"], legal)
    return choose


def heuristic_scores(name: str, fit: EstimatorFit) -> np.ndarray:
    N = fit.n.shape[0]
    if name == "random":
        return np.zeros((N, N_CELLS))
    if name == "coverage":
        return -(fit.n[:, :, None] + fit.count[:, None, :]).reshape(N, N_CELLS)
    if name == "leverage":
        return fit.L.reshape(N, N_CELLS)
    if name == "uncertainty":
        return fit.U.reshape(N, N_CELLS)
    raise ValueError(name)


def tie_keys(root: int, split: int, stream: int, ids, max_budget: int) -> np.ndarray:
    """Uniform tie-break keys (B, N, 144), fixed per (split, stream, matrix id)."""
    out = np.empty((max_budget, len(ids), N_CELLS))
    for j, mid in enumerate(ids):
        ss = np.random.SeedSequence(root, spawn_key=(PURPOSE_TIES, split, int(stream), int(mid)))
        out[:, j] = np.random.default_rng(ss).random((max_budget, N_CELLS))
    return out


def heuristic_chooser(name: str, keys: np.ndarray):
    def choose(t, fit, legal):
        s = np.where(legal, heuristic_scores(name, fit), -np.inf)
        best = s.max(axis=1, keepdims=True)
        tied = legal & (s >= best - TIE_TOL * (1.0 + np.abs(best)))
        return np.argmax(np.where(tied, keys[t], -1.0), axis=1)
    return choose


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------
@dataclass
class TrainSpec:
    objective: str
    budget: int
    lr: float
    phase: int
    replicate: int
    updates: int
    episodes: int
    root_seed: int
    sigma: float = 0.4
    strength: float = 0.8
    user_sd: float = 1.2
    ridge: float = 1.0
    feature_idx: tuple = tuple(range(len(FEATURE_NAMES)))
    beta1: float = 0.9
    beta2: float = 0.999
    adam_eps: float = 1e-8


def training_bank(spec: TrainSpec, update: int) -> dict:
    """Training cases depend only on (phase, replicate, update): shared across
    objectives, learning rates, budgets and ablation variants."""
    return make_bank(spec.root_seed, SPLIT_TRAIN, range(spec.episodes),
                     extra=(spec.phase, spec.replicate, update), user_sd=spec.user_sd)


def action_rng(spec: TrainSpec, update: int) -> np.random.Generator:
    ss = np.random.SeedSequence(spec.root_seed,
                                spawn_key=(PURPOSE_ACTION, spec.phase, spec.replicate, update))
    return np.random.default_rng(ss)


def reinforce_gradient(utilities: np.ndarray, grad_logp: np.ndarray) -> np.ndarray:
    """utilities (B+1, K), grad_logp (B, K, F) -> ascent direction (F,)."""
    K = utilities.shape[1]
    if K < 2:
        raise ValueError("need K >= 2 episodes for the leave-one-out baseline")
    G = utilities[-1] - utilities[:-1]
    baseline = (G.sum(axis=1, keepdims=True) - G) / (K - 1)
    return np.einsum("tk,tkf->f", G - baseline, grad_logp) / K


@dataclass
class OptimizerState:
    """Everything needed to continue training exactly.

    Training data and action sampling are re-derived from (root, phase, replicate,
    update) at every update, so no generator state has to be carried: the next
    update index fully determines both streams.
    """
    theta: np.ndarray
    m1: np.ndarray
    m2: np.ndarray
    step: int  # number of completed updates

    def copy(self) -> "OptimizerState":
        return OptimizerState(self.theta.copy(), self.m1.copy(), self.m2.copy(), int(self.step))


def train_policy(spec: TrainSpec, log_every: int = 1, init_state: OptimizerState | None = None,
                 on_update=None):
    """REINFORCE with Adam ascent.  Returns (theta, log dict of arrays).

    ``init_state`` continues an earlier trajectory from ``init_state.step`` up to
    ``spec.updates`` total updates (logs then cover only the new updates).
    ``on_update(n_done, state, logs)`` is called after every update with a copy of
    the optimizer state and of this session's per-update logs; it never alters
    training.  With the defaults this function
    is bit-identical to the version used for ``runs/full``.
    """
    if spec.objective not in OBJECTIVES:
        raise ValueError(spec.objective)
    B = validate_budget(spec.budget)
    if B < 1:
        raise ValueError("training needs budget >= 1")
    F = len(spec.feature_idx)
    fidx = list(spec.feature_idx)
    if init_state is None:
        theta = np.zeros(F)
        m1 = np.zeros(F)
        m2 = np.zeros(F)
        start = 0
    else:
        if init_state.theta.shape != (F,):
            raise ValueError("init_state does not match the feature set")
        theta, m1, m2 = init_state.theta.copy(), init_state.m1.copy(), init_state.m2.copy()
        start = int(init_state.step)
        if start > spec.updates:
            raise ValueError("init_state is beyond spec.updates")
    logs = {k: [] for k in ("update", "mean_return", "initial_rmse", "final_rmse",
                            "initial_ari", "final_ari", "grad_norm", "weight_norm")}
    for upd in range(start, spec.updates):
        bank = training_bank(spec, upd)
        X = ratings(bank, spec.sigma, spec.strength)
        rng = action_rng(spec, upd)
        K = X.shape[0]
        glp = np.empty((B, K, F))
        policy = LinearPolicy(theta)

        def choose(t, fit, legal):
            feats = build_features(fit, fidx)
            prob = policy.probs(feats, legal)
            a = sample_categorical(prob, rng)
            glp[t] = grad_log_prob(feats, prob, a)
            return a

        traj = rollout(X, bank["hold"], bank["init"], bank["z"], B, choose, spec.ridge)
        util = utility(spec.objective, traj.rmse, traj.ari)
        grad = reinforce_gradient(util, glp)
        if not np.all(np.isfinite(grad)):
            raise FloatingPointError(f"non-finite gradient at update {upd}")
        m1 = spec.beta1 * m1 + (1 - spec.beta1) * grad
        m2 = spec.beta2 * m2 + (1 - spec.beta2) * grad ** 2
        mhat = m1 / (1 - spec.beta1 ** (upd + 1))
        vhat = m2 / (1 - spec.beta2 ** (upd + 1))
        theta = theta + spec.lr * mhat / (np.sqrt(vhat) + spec.adam_eps)  # ascent
        logs["update"].append(upd)
        logs["mean_return"].append(float((util[-1] - util[0]).mean()))
        logs["initial_rmse"].append(float(traj.rmse[0].mean()))
        logs["final_rmse"].append(float(traj.rmse[-1].mean()))
        logs["initial_ari"].append(float(traj.ari[0].mean()))
        logs["final_ari"].append(float(traj.ari[-1].mean()))
        logs["grad_norm"].append(float(np.linalg.norm(grad)))
        logs["weight_norm"].append(float(np.linalg.norm(theta)))
        if on_update is not None:
            on_update(upd + 1, OptimizerState(theta.copy(), m1.copy(), m2.copy(), upd + 1),
                      {k: list(v) for k, v in logs.items()})
    return theta, {k: np.asarray(v) for k, v in logs.items()}


# --------------------------------------------------------------------------
# Evaluation helpers
# --------------------------------------------------------------------------
def evaluate_learned(theta, feature_idx, mode, bank, budget, sigma, strength=0.8,
                     nuisance=0.0, ridge=1.0) -> Trajectory:
    theta = np.array(theta, dtype=np.float64, copy=True)
    before = theta.copy()
    chooser = (adaptive_chooser if mode == "adaptive" else fixed_order_chooser)(theta, list(feature_idx))
    X = ratings(bank, sigma, strength, nuisance)
    traj = rollout(X, bank["hold"], bank["init"], bank["z"], budget, chooser, ridge)
    assert np.array_equal(theta, before), "evaluation must not change weights"
    return traj


def evaluate_heuristic(name, bank, budget, sigma, keys, strength=0.8, nuisance=0.0,
                       ridge=1.0) -> Trajectory:
    X = ratings(bank, sigma, strength, nuisance)
    return rollout(X, bank["hold"], bank["init"], bank["z"], budget,
                   heuristic_chooser(name, keys), ridge)


# --------------------------------------------------------------------------
# Minimal CLI (single demonstration fit; the full study is run by study.py)
# --------------------------------------------------------------------------
def _main():
    ap = argparse.ArgumentParser(description="Train and evaluate one pair of policies (demo).")
    ap.add_argument("--budget", type=int, default=12)
    ap.add_argument("--updates", type=int, default=30)
    ap.add_argument("--episodes", type=int, default=32)
    ap.add_argument("--lr", type=float, default=0.04)
    ap.add_argument("--test", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20261214)
    args = ap.parse_args()
    bank = make_bank(args.seed, SPLIT_TEST, range(args.test))
    for obj in OBJECTIVES:
        spec = TrainSpec(obj, args.budget, args.lr, PHASE_FINAL, 0, args.updates,
                         args.episodes, args.seed)
        theta, _ = train_policy(spec)
        for sigma in (0.4, 0.8):
            tr = evaluate_learned(theta, spec.feature_idx, "adaptive", bank, args.budget, sigma)
            print(f"{obj:>4} policy sigma={sigma}: RMSE={tr.rmse[-1].mean():.4f} "
                  f"ARI={tr.ari[-1].mean():.4f}")


if __name__ == "__main__":
    _main()

"""Analysis of a completed study run (reads saved arrays only; never retrains).

    python analyze.py runs/full            # summary.csv, contrasts.csv, behavior.csv, results.md

Crossed bootstrap: each draw resamples training-pair IDs and test-matrix IDs
independently with replacement; the same sampled IDs are used for every
contrast, objective and noise condition.  The statistic of a draw is the mean
of ``contrast[np.ix_(seed_ids, matrix_ids)]`` (duplicates included), computed
equivalently and faster from resampling counts.
"""
from __future__ import annotations

import argparse
import csv
import json
from itertools import combinations
from pathlib import Path

import numpy as np

import experiment as E

LEARNED_POLICIES = ("rl_rmse", "rl_ari", "fixed_rmse", "fixed_ari")
POLICY_LABEL = {"rl_rmse": "P (adaptive RMSE policy)", "rl_ari": "G (adaptive ARI policy)",
                "fixed_rmse": "fixed-order P", "fixed_ari": "fixed-order G",
                "random": "random", "coverage": "coverage", "leverage": "leverage",
                "uncertainty": "uncertainty"}
PILOT = {  # historical three-fit averages after 12 queries (reference only)
    "sigma0.4": {"rmse_P": 0.7445, "rmse_G": 0.7927, "ari_P": 0.9773, "ari_G": 0.9775},
    "sigma0.8": {"rmse_P": 1.1989, "rmse_G": 1.1989, "ari_P": 0.7091, "ari_G": 0.7748},
}


# --------------------------------------------------------------------------
# Bootstrap and contrasts
# --------------------------------------------------------------------------
def crossed_bootstrap_ids(n_seeds: int, n_matrices: int, draws: int, root: int, key: int = 0):
    ss = np.random.SeedSequence(root, spawn_key=(E.PURPOSE_BOOTSTRAP, key, n_seeds, n_matrices))
    rng = np.random.default_rng(ss)
    return rng.integers(0, n_seeds, (draws, n_seeds)), rng.integers(0, n_matrices, (draws, n_matrices))


def crossed_bootstrap_means(contrast: np.ndarray, seed_ids: np.ndarray, matrix_ids: np.ndarray,
                            method: str = "counts") -> np.ndarray:
    """Bootstrap distribution of the mean of contrast[np.ix_(seed_ids[d], matrix_ids[d])]."""
    c = np.asarray(contrast, dtype=np.float64)
    if c.ndim != 2:
        raise ValueError("contrast must be (seeds, matrices)")
    R, N = c.shape
    if method == "ix":
        return np.array([c[np.ix_(s, m)].mean() for s, m in zip(seed_ids, matrix_ids)])
    ws = np.stack([np.bincount(s, minlength=R) for s in seed_ids]).astype(np.float64)
    wm = np.stack([np.bincount(m, minlength=N) for m in matrix_ids]).astype(np.float64)
    return np.einsum("dr,rn,dn->d", ws, c, wm) / (seed_ids.shape[1] * matrix_ids.shape[1])


class Bootstrapper:
    """Shares one set of resampled IDs across all contrasts with the same shape."""

    def __init__(self, draws: int, root: int):
        self.draws, self.root = draws, root
        self._ids = {}

    def ids(self, R, N):
        if (R, N) not in self._ids:
            self._ids[(R, N)] = crossed_bootstrap_ids(R, N, self.draws, self.root)
        return self._ids[(R, N)]

    def interval(self, contrast, level):
        c = np.asarray(contrast, dtype=np.float64)
        c = c[~np.isnan(c).any(axis=1)]  # drop replicates from failed fits (paired)
        est = float(c.mean())
        sid, mid = self.ids(*c.shape)
        dist = crossed_bootstrap_means(c, sid, mid)
        a = (1 - level) / 2 * 100
        lo, hi = np.percentile(dist, [a, 100 - a])
        return est, float(lo), float(hi), c


def h1_contrast(rmse_G_04, rmse_P_04):
    return rmse_G_04 - rmse_P_04


def h2_contrast(ari_G_08, ari_P_08, ari_G_04, ari_P_04):
    return (ari_G_08 - ari_P_08) - (ari_G_04 - ari_P_04)


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------
class Run:
    def __init__(self, run_dir):
        self.dir = Path(run_dir)
        self.manifest = json.loads((self.dir / "manifest.json").read_text(encoding="utf-8"))
        self.cfg = self.manifest["config"]
        self.selection = json.loads((self.dir / "selection.json").read_text(encoding="utf-8"))
        self.schema = json.loads((self.dir / "schema.json").read_text(encoding="utf-8"))
        self.entries = {e["key"]: e for e in self.schema["entries"]}
        z = np.load(self.dir / "scores.npz")
        self.scores = {k: z[k] for k in z.files}
        q = np.load(self.dir / "queries.npz")
        self.queries = {k: q[k] for k in q.files}
        self.test_ids = self.scores["test_ids"]
        self.primary = int(self.cfg["primary_budget"])
        self.budgets = [int(b) for b in self.cfg["budgets"]]
        self.label = self.cfg["label"]

    def key(self, sc, variant, B, policy):
        if variant == "noU" and policy in E.HEURISTICS:
            variant = "main"  # estimator unchanged by dropping a policy feature
        return f"{sc}__{variant}__B{B}__{policy}"

    def has(self, sc, variant, B, policy):
        return self.key(sc, variant, B, policy) + "__rmse" in self.scores

    def traj(self, sc, variant, B, policy, metric):
        """(axis0, B+1, N); heuristics averaged over tie streams -> (1, B+1, N)."""
        a = self.scores[self.key(sc, variant, B, policy) + f"__{metric}"]
        if policy in E.HEURISTICS:
            a = a.mean(axis=0, keepdims=True)
        return a

    def end(self, sc, variant, B, policy, metric):
        return self.traj(sc, variant, B, policy, metric)[:, B, :]


# --------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------
def _fmt_seeds(c):
    return ";".join(f"{x:.5f}" for x in np.nanmean(c, axis=1))


def build_contrasts(run: Run, boot: Bootstrapper):
    cfg, P = run.cfg, run.primary
    lvl_p, lvl_e = float(cfg["primary_interval"]), float(cfg["exploratory_interval"])
    rows, per_seed = [], []

    def add(name, family, c, level, metric, positive_means, scenario, variant="main", budget=P, note=""):
        est, lo, hi, cc = boot.interval(c, level)
        seeds = np.nanmean(cc, axis=1)
        rows.append(dict(
            name=name, family=family, scenario=scenario, variant=variant, budget=budget, metric=metric,
            estimate=est, ci_level=level, ci_lo=lo, ci_hi=hi,
            excludes_zero=bool(lo > 0 or hi < 0), positive_means=positive_means,
            n_seeds=cc.shape[0], n_matrices=cc.shape[1],
            seeds_positive=int((seeds > 0).sum()), seeds_negative=int((seeds < 0).sum()),
            per_seed_means=_fmt_seeds(cc), note=note))
        if family == "primary":
            for r, v in enumerate(seeds):
                per_seed.append(dict(name=name, variant=variant, budget=budget, replicate=r, mean=float(v)))

    s04, s08 = "sigma0.4", "sigma0.8"
    # ---- primary ----
    for variant in ["main"]:
        add("H1", "primary",
            h1_contrast(run.end(s04, variant, P, "rl_ari", "rmse"), run.end(s04, variant, P, "rl_rmse", "rmse")),
            lvl_p, "rmse", "favours prediction policy P (lower RMSE)", s04)
        add("H2", "primary",
            h2_contrast(run.end(s08, variant, P, "rl_ari", "ari"), run.end(s08, variant, P, "rl_rmse", "ari"),
                        run.end(s04, variant, P, "rl_ari", "ari"), run.end(s04, variant, P, "rl_rmse", "ari")),
            lvl_p, "ari", "noise increases G's relative ARI advantage", f"{s08} vs {s04}")

    # ---- exploratory: objective contrasts at every budget ----
    for B in run.budgets:
        for sc in (s04, s08):
            for metric in ("rmse", "ari"):
                pm = "P better" if metric == "rmse" else "G better"
                add(f"G_minus_P[{metric}]", "exploratory",
                    run.end(sc, "main", B, "rl_ari", metric) - run.end(sc, "main", B, "rl_rmse", metric),
                    lvl_e, metric, pm, sc, budget=B)
                add(f"fixedG_minus_fixedP[{metric}]", "exploratory",
                    run.end(sc, "main", B, "fixed_ari", metric) - run.end(sc, "main", B, "fixed_rmse", metric),
                    lvl_e, metric, pm, sc, budget=B)
        add("H2_at_budget", "exploratory",
            h2_contrast(run.end(s08, "main", B, "rl_ari", "ari"), run.end(s08, "main", B, "rl_rmse", "ari"),
                        run.end(s04, "main", B, "rl_ari", "ari"), run.end(s04, "main", B, "rl_rmse", "ari")),
            lvl_e, "ari", "noise increases G's relative ARI advantage", f"{s08} vs {s04}", budget=B)

    # ---- learned vs selected heuristic and vs fixed order ----
    for B in run.budgets:
        for obj, pol in (("rmse", "rl_rmse"), ("ari", "rl_ari")):
            h = run.selection["heuristics"][str(B)][obj]
            for sc in (s04, s08):
                for metric in ("rmse", "ari"):
                    pm = "learned worse" if metric == "rmse" else "learned better"
                    add(f"{pol}_minus_{h}[{metric}]", "exploratory",
                        run.end(sc, "main", B, pol, metric) - run.end(sc, "main", B, h, metric),
                        lvl_e, metric, pm, sc, budget=B,
                        note=f"validation-selected heuristic for {obj}")
                    pm2 = "adaptive worse" if metric == "rmse" else "adaptive better"
                    add(f"{pol}_minus_fixed_{obj}[{metric}]", "exploratory",
                        run.end(sc, "main", B, pol, metric) - run.end(sc, "main", B, f"fixed_{obj}", metric),
                        lvl_e, metric, pm2, sc, budget=B)

    # ---- ablations ----
    for variant in cfg["ablations"]:
        if not run.has(s04, variant, P, "rl_rmse"):
            continue
        add("H1", "ablation",
            h1_contrast(run.end(s04, variant, P, "rl_ari", "rmse"), run.end(s04, variant, P, "rl_rmse", "rmse")),
            lvl_e, "rmse", "favours prediction policy P", s04, variant=variant)
        add("H2", "ablation",
            h2_contrast(run.end(s08, variant, P, "rl_ari", "ari"), run.end(s08, variant, P, "rl_rmse", "ari"),
                        run.end(s04, variant, P, "rl_ari", "ari"), run.end(s04, variant, P, "rl_rmse", "ari")),
            lvl_e, "ari", "noise increases G's relative ARI advantage", f"{s08} vs {s04}", variant=variant)
        for sc in (s04, s08):
            for pol in ("rl_rmse", "rl_ari"):
                for metric in ("rmse", "ari"):
                    add(f"{pol}_{variant}_minus_main[{metric}]", "ablation",
                        run.end(sc, variant, P, pol, metric) - run.end(sc, "main", P, pol, metric),
                        lvl_e, metric, "variant higher", sc, variant=variant)
            for obj, pol in (("rmse", "rl_rmse"), ("ari", "rl_ari")):
                h = run.selection["heuristics"][str(P)][obj]
                for metric in ("rmse", "ari"):
                    add(f"{pol}_minus_{h}[{metric}]", "ablation",
                        run.end(sc, variant, P, pol, metric) - run.end(sc, variant, P, h, metric),
                        lvl_e, metric, "learned higher", sc, variant=variant,
                        note="heuristic recomputed with this variant's estimator")

    # ---- exploratory controls ----
    for ctrl in cfg["controls"]:
        sc = f"control_{ctrl}"
        for metric in ("rmse", "ari"):
            add(f"G_minus_P[{metric}]", "control",
                run.end(sc, "main", P, "rl_ari", metric) - run.end(sc, "main", P, "rl_rmse", metric),
                lvl_e, metric, "G higher", sc)
        for pol in ("rl_rmse", "rl_ari"):
            add(f"{pol}_control_minus_sigma0.4[ari]", "control",
                run.end(sc, "main", P, pol, "ari") - run.end(s04, "main", P, pol, "ari"),
                lvl_e, "ari", "control higher", sc)
    return rows, per_seed


def build_summary(run: Run, boot: Bootstrapper):
    rows = []
    lvl = float(run.cfg["exploratory_interval"])
    for e in run.schema["entries"]:
        sc, var, B, pol = e["scenario"], e["variant"], e["budget"], e["policy"]
        for metric in ("rmse", "ari"):
            raw = run.scores[f"{e['key']}__{metric}"]
            endp = run.end(sc, var, B, pol, metric)
            est, lo, hi, cc = boot.interval(endp, lvl)
            rep_means = np.nanmean(raw[:, B, :], axis=1)
            rows.append(dict(
                scenario=sc, variant=var, budget=B, policy=pol, kind=e["kind"], metric=metric,
                sigma=e["sigma"], strength=e["strength"], nuisance=e["nuisance"], ridge=e["ridge"],
                learning_rate=e.get("learning_rate", ""), mean_t0=float(np.nanmean(raw[:, 0, :])),
                mean_end=est, ci95_lo=lo, ci95_hi=hi,
                sd_between_axis0=float(np.nanstd(rep_means, ddof=1)) if len(rep_means) > 1 else 0.0,
                axis0=e["axis0"], n_axis0=int(raw.shape[0]),
                n_failed=int(np.isnan(raw[:, B, :]).any(axis=1).sum()), n_matrices=int(raw.shape[2]),
                axis0_means=";".join(f"{x:.5f}" for x in rep_means)))
    return rows


def onehot_queries(q):
    R, B, N = q.shape
    oh = np.zeros((R, N, E.N_CELLS), dtype=bool)
    if B == 0:
        return oh
    rr, tt, nn = np.meshgrid(np.arange(R), np.arange(B), np.arange(N), indexing="ij")
    valid = q >= 0
    oh[rr[valid], nn[valid], q[valid]] = True
    return oh


def jaccard(a, b):
    inter = (a & b).sum(-1)
    union = (a | b).sum(-1)
    return np.where(union == 0, 1.0, inter / np.maximum(union, 1))


def query_stats(q):
    """Per rollout distinct users/items and query-validity checks. q (R, B, N)."""
    R, B, N = q.shape
    cu = np.zeros((R, N, E.N_USERS), dtype=np.int64)
    ci = np.zeros((R, N, E.N_ITEMS), dtype=np.int64)
    cc = np.zeros((R, N, E.N_CELLS), dtype=np.int64)
    rr, nn = np.meshgrid(np.arange(R), np.arange(N), indexing="ij")
    for t in range(B):
        cu[rr, nn, q[:, t, :] // E.N_ITEMS] += 1
        ci[rr, nn, q[:, t, :] % E.N_ITEMS] += 1
        cc[rr, nn, q[:, t, :]] += 1
    du = (cu > 0).sum(-1)
    di = (ci > 0).sum(-1)
    uniq = (cc <= 1).all(-1)
    maxu = cu.max(-1)
    return du, di, uniq, maxu


def build_behavior(run: Run):
    rows = []
    groups = {}
    for e in run.schema["entries"]:
        groups.setdefault((e["scenario"], e["variant"], e["budget"]), []).append(e)
    for (sc, var, B), ents in groups.items():
        oh = {}
        for e in ents:
            q = run.queries[f"{e['key']}__queries"].astype(np.int64)
            ok = (q >= 0).all(axis=(1, 2))
            qv = q[ok]
            du, di, uniq, maxu = query_stats(qv)
            oh[e["policy"]] = onehot_queries(q)
            row = dict(scenario=sc, variant=var, budget=B, policy=e["policy"], kind=e["kind"],
                       n_axis0=int(q.shape[0]), n_failed=int((~ok).sum()),
                       mean_distinct_users=float(du.mean()), mean_distinct_items=float(di.mean()),
                       mean_max_queries_per_user=float(maxu.mean()),
                       all_queries_unique=bool(uniq.all()),
                       queries_per_rollout=B)
            R = oh[e["policy"]].shape[0]
            if R > 1:
                pairs = [jaccard(oh[e["policy"]][i], oh[e["policy"]][j]) for i, j in combinations(range(R), 2)
                         if ok[i] and ok[j]]
                row["jaccard_within_policy_across_axis0"] = float(np.mean(pairs)) if pairs else np.nan
            rows.append(row)
        for a, b in (("rl_rmse", "rl_ari"), ("fixed_rmse", "fixed_ari"),
                     ("rl_rmse", "fixed_rmse"), ("rl_ari", "fixed_ari")):
            if a in oh and b in oh:
                j = jaccard(oh[a], oh[b])  # same replicate, same matrix
                rows.append(dict(scenario=sc, variant=var, budget=B, policy=f"{a}|{b}", kind="pair_same_replicate",
                                 n_axis0=int(j.shape[0]), jaccard_pair_same_replicate=float(j.mean()),
                                 jaccard_pair_per_replicate=";".join(f"{x:.4f}" for x in j.mean(axis=1)),
                                 queries_per_rollout=B))
    return rows


def write_csv(path, rows):
    cols = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, cols)
        w.writeheader()
        w.writerows(rows)


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def analyze_run(run_dir):
    run = Run(run_dir)
    boot = Bootstrapper(int(run.cfg["bootstrap_draws"]), int(run.cfg["root_seed"]))
    contrasts, per_seed = build_contrasts(run, boot)
    write_csv(run.dir / "contrasts.csv", contrasts)
    write_csv(run.dir / "contrasts_per_seed.csv", per_seed)
    write_csv(run.dir / "summary.csv", build_summary(run, boot))
    write_csv(run.dir / "behavior.csv", build_behavior(run))
    return run


# --------------------------------------------------------------------------
# results.md
# --------------------------------------------------------------------------
def _f(x, d=4):
    return f"{float(x):.{d}f}"


def _ci(r, d=4):
    return f"{_f(r['estimate'], d)} [{_f(r['ci_lo'], d)}, {_f(r['ci_hi'], d)}]"


def write_results_md(run_dir):
    run = Run(run_dir)
    d = run.dir
    con = read_csv(d / "contrasts.csv")
    summ = read_csv(d / "summary.csv")
    beh = read_csv(d / "behavior.csv")
    cfg, P = run.cfg, run.primary
    sel = run.selection

    def C(name, family, scenario=None, variant="main", budget=None):
        for r in con:
            if (r["name"] == name and r["family"] == family and r["variant"] == variant
                    and (scenario is None or r["scenario"] == scenario)
                    and (budget is None or int(r["budget"]) == budget)):
                return r
        return None

    def S(sc, var, B, pol, metric):
        for r in summ:
            if (r["scenario"], r["variant"], int(r["budget"]), r["policy"], r["metric"]) == (sc, var, B, pol, metric):
                return r
        return None

    def Bh(sc, var, B, pol):
        for r in beh:
            if (r["scenario"], r["variant"], int(r["budget"]), r["policy"]) == (sc, var, B, pol):
                return r
        return None

    L = []
    smoke = cfg["profile"] != "full"
    L.append(f"# Results: task-aware active matrix completion ({cfg['label']})\n")
    if smoke:
        L.append("> **This is a smoke-test run.** It only verifies that the pipeline executes end to "
                 "end. Its numbers are not study results and must not be interpreted.\n")
    L.append(f"Run directory: `{d.name}`; configuration hash `{run.manifest['config_hash']}`; "
             f"test scoring `{run.manifest.get('stages', {}).get('test_scoring', {}).get('status')}`; "
             f"failed fits {len(run.manifest.get('failures', []))}; protocol frozen at "
             f"{run.manifest.get('protocol_frozen_at')}; selection frozen at {sel.get('frozen_at')}.\n")
    L.append(f"Settings: 12 x 12 matrices, s = {cfg['simulator']['group_strength']}, training sigma = "
             f"{cfg['simulator']['sigma_train']}, budgets {run.budgets} (primary B = {P}), "
             f"{cfg['final_seeds']} final training pairs x {cfg['updates']} updates x "
             f"{cfg['episodes_per_update']} episodes, {cfg['validation_matrices']} validation and "
             f"{len(run.test_ids)} test matrices, {cfg['heuristic_streams']} heuristic tie streams, "
             f"{cfg['bootstrap_draws']} crossed-bootstrap draws.\n")

    L.append("## Frozen validation choices\n")
    L.append("| Budget | LR (RMSE policy) | LR (ARI policy) | Best heuristic for RMSE | Best heuristic for ARI |")
    L.append("|---:|---:|---:|---|---|")
    for B in run.budgets:
        r, h = sel["rates"][str(B)], sel["heuristics"][str(B)]
        L.append(f"| {B} | {r['rmse']} | {r['ari']} | {h['rmse']} | {h['ari']} |")
    L.append("")

    h1 = C("H1", "primary")
    h2 = C("H2", "primary")
    L.append(f"## Primary contrasts (B = {P}, two-sided {float(cfg['primary_interval'])*100:.1f}% crossed-bootstrap "
             "percentile intervals, Bonferroni for two tests)\n")
    L.append("| Contrast | Estimate [97.5% CI] | Excludes 0 | Seeds > 0 | Meaning of a positive value |")
    L.append("|---|---|---|---|---|")
    for r in (h1, h2):
        L.append(f"| {r['name']} | {_ci(r)} | {r['excludes_zero']} | {r['seeds_positive']}/{r['n_seeds']} | "
                 f"{r['positive_means']} |")
    L.append("")

    def verdict_h1(r):
        if r["excludes_zero"] == "True":
            return ("The interval excludes zero: the group policy's holdout RMSE is "
                    f"{'higher' if float(r['estimate']) > 0 else 'lower'} than the prediction policy's, "
                    f"so the best queries for prediction differ from the best queries for grouping "
                    f"{'in the expected direction' if float(r['estimate']) > 0 else 'in the unexpected direction'}.")
        return ("The interval includes zero: at this precision the two policies' prediction errors "
                "are not distinguishable.")

    def verdict_h2(r):
        if r["excludes_zero"] == "True":
            return ("The interval excludes zero: doubling the noise "
                    f"{'widens' if float(r['estimate']) > 0 else 'narrows'} the group policy's ARI "
                    "advantage over the prediction policy.")
        return ("The interval includes zero: there is no reliable evidence that doubling the noise "
                "changes the ARI gap between the two policies.")

    L.append(f"**H1.** {verdict_h1(h1)}\n")
    L.append(f"**H2.** {verdict_h2(h2)}\n")
    L.append("Per-seed means (training pair 0..n-1):\n")
    L.append(f"- H1: {h1['per_seed_means']}")
    L.append(f"- H2: {h2['per_seed_means']}\n")
    L.append(f"Only {h1['n_seeds']} independent training pairs exist, so the seed dimension of the "
             "bootstrap is coarse; the intervals describe variation over these fits and these test "
             "matrices, not over all possible training runs.\n")

    L.append(f"## Endpoints at B = {P} (test bank, mean over matrices; 95% crossed-bootstrap CI)\n")
    L.append("| Policy | RMSE sigma=0.4 | RMSE sigma=0.8 | ARI sigma=0.4 | ARI sigma=0.8 |")
    L.append("|---|---|---|---|---|")
    pols = ["rl_rmse", "rl_ari", "fixed_rmse", "fixed_ari", *E.HEURISTICS]
    for pol in pols:
        cells = []
        for metric in ("rmse", "ari"):
            for sc in ("sigma0.4", "sigma0.8"):
                s = S(sc, "main", P, pol, metric)
                cells.append(f"{_f(s['mean_end'])} [{_f(s['ci95_lo'])}, {_f(s['ci95_hi'])}]")
        L.append(f"| {POLICY_LABEL[pol]} | " + " | ".join(cells) + " |")
    s0 = S("sigma0.4", "main", P, "random", "rmse")
    L.append(f"\nBefore any query (t = 0) the shared estimator gives RMSE {_f(s0['mean_t0'])} and ARI "
             f"{_f(S('sigma0.4', 'main', P, 'random', 'ari')['mean_t0'])} at sigma = 0.4, and RMSE "
             f"{_f(S('sigma0.8', 'main', P, 'random', 'rmse')['mean_t0'])} / ARI "
             f"{_f(S('sigma0.8', 'main', P, 'random', 'ari')['mean_t0'])} at sigma = 0.8.\n")

    L.append("## Objective contrasts across budgets (exploratory, 95%)\n")
    L.append("| B | sigma | RMSE(G) - RMSE(P) | ARI(G) - ARI(P) | H2 at this budget |")
    L.append("|---:|---|---|---|---|")
    for B in run.budgets:
        for sc in ("sigma0.4", "sigma0.8"):
            a = C("G_minus_P[rmse]", "exploratory", sc, budget=B)
            b = C("G_minus_P[ari]", "exploratory", sc, budget=B)
            h = C("H2_at_budget", "exploratory", budget=B) if sc == "sigma0.8" else None
            L.append(f"| {B} | {sc[5:]} | {_ci(a)} | {_ci(b)} | {_ci(h) if h else ''} |")
    L.append("")

    L.append("## Learned policies versus validation-selected heuristics and fixed order (exploratory, 95%)\n")
    L.append("Negative RMSE differences and positive ARI differences favour the learned adaptive policy.\n")
    L.append("| B | sigma | Comparison | RMSE difference | ARI difference |")
    L.append("|---:|---|---|---|---|")
    for B in run.budgets:
        for sc in ("sigma0.4", "sigma0.8"):
            for obj, pol in (("rmse", "rl_rmse"), ("ari", "rl_ari")):
                h = sel["heuristics"][str(B)][obj]
                a = C(f"{pol}_minus_{h}[rmse]", "exploratory", sc, budget=B)
                b = C(f"{pol}_minus_{h}[ari]", "exploratory", sc, budget=B)
                L.append(f"| {B} | {sc[5:]} | {pol} - {h} | {_ci(a)} | {_ci(b)} |")
                a = C(f"{pol}_minus_fixed_{obj}[rmse]", "exploratory", sc, budget=B)
                b = C(f"{pol}_minus_fixed_{obj}[ari]", "exploratory", sc, budget=B)
                L.append(f"| {B} | {sc[5:]} | {pol} - fixed_{obj} | {_ci(a)} | {_ci(b)} |")
    L.append("")

    L.append(f"## Ablations at B = {P} (exploratory, 95%)\n")
    L.append("| Variant | H1 | H2 | RMSE(P) variant - main, sigma 0.4 | ARI(G) variant - main, sigma 0.4 |")
    L.append("|---|---|---|---|---|")
    L.append(f"| main | {_ci(h1)} | {_ci(h2)} | - | - |")
    for v in cfg["ablations"]:
        a, b = C("H1", "ablation", variant=v), C("H2", "ablation", variant=v)
        c = C("rl_rmse_" + v + "_minus_main[rmse]", "ablation", "sigma0.4", variant=v)
        e = C("rl_ari_" + v + "_minus_main[ari]", "ablation", "sigma0.4", variant=v)
        if a:
            L.append(f"| {v} | {_ci(a)} | {_ci(b)} | {_ci(c)} | {_ci(e)} |")
    L.append("")

    L.append(f"## Exploratory controls at B = {P}, sigma = 0.4\n")
    L.append("| Control | ARI(P) | ARI(G) | RMSE(P) | RMSE(G) | ARI(G) - ARI(P) | best-heuristic ARI |")
    L.append("|---|---|---|---|---|---|---|")
    for ctrl in cfg["controls"]:
        sc = f"control_{ctrl}"
        hA = sel["heuristics"][str(P)]["ari"]
        g = C("G_minus_P[ari]", "control", sc)
        L.append(f"| {ctrl} | {_f(S(sc, 'main', P, 'rl_rmse', 'ari')['mean_end'])} | "
                 f"{_f(S(sc, 'main', P, 'rl_ari', 'ari')['mean_end'])} | "
                 f"{_f(S(sc, 'main', P, 'rl_rmse', 'rmse')['mean_end'])} | "
                 f"{_f(S(sc, 'main', P, 'rl_ari', 'rmse')['mean_end'])} | {_ci(g)} | "
                 f"{_f(S(sc, 'main', P, hA, 'ari')['mean_end'])} ({hA}) |")
    L.append("\nWith s = 0 there is no group signal, so ARI should sit near 0 (chance). Values "
             "far from 0 would indicate leakage or a scoring error.\n")

    L.append(f"## Query behaviour at B = {P}\n")
    L.append("| sigma | Policy | Distinct users | Distinct items | Max queries / user | Jaccard across seeds |")
    L.append("|---|---|---|---|---|---|")
    for sc in ("sigma0.4", "sigma0.8"):
        for pol in pols:
            r = Bh(sc, "main", P, pol)
            jac = r.get("jaccard_within_policy_across_axis0", "")
            L.append(f"| {sc[5:]} | {POLICY_LABEL[pol]} | {_f(r['mean_distinct_users'], 2)} | "
                     f"{_f(r['mean_distinct_items'], 2)} | {_f(r['mean_max_queries_per_user'], 2)} | "
                     f"{_f(jac, 3) if jac not in ('', 'nan') else ''} |")
    L.append("")
    for sc in ("sigma0.4", "sigma0.8"):
        r = Bh(sc, "main", P, "rl_rmse|rl_ari")
        L.append(f"- Jaccard overlap of P and G query sets (same training pair, same matrix), sigma "
                 f"{sc[5:]}: {_f(r['jaccard_pair_same_replicate'], 3)} (per pair: {r['jaccard_pair_per_replicate']}).")
    L.append("\n(Heuristic 'across seeds' overlap is across tie-break streams.)\n")

    L.append("## Pilot comparison (historical reference only)\n")
    L.append("The starter archive with the pilot arrays was not available, so the pilot could not be "
             "re-run or inspected. The historical three-fit averages are listed only for orientation; "
             "they used different matrices across noise levels and intervals that resampled matrices only.\n")
    L.append("| Condition | Pilot RMSE P | Pilot RMSE G | Pilot ARI P | Pilot ARI G | This run RMSE P | RMSE G | ARI P | ARI G |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    if 12 in run.budgets:
        for sc in ("sigma0.4", "sigma0.8"):
            p = PILOT[sc]
            L.append(f"| {sc} | {p['rmse_P']} | {p['rmse_G']} | {p['ari_P']} | {p['ari_G']} | "
                     f"{_f(S(sc, 'main', 12, 'rl_rmse', 'rmse')['mean_end'])} | "
                     f"{_f(S(sc, 'main', 12, 'rl_ari', 'rmse')['mean_end'])} | "
                     f"{_f(S(sc, 'main', 12, 'rl_rmse', 'ari')['mean_end'])} | "
                     f"{_f(S(sc, 'main', 12, 'rl_ari', 'ari')['mean_end'])} |")
    L.append("")

    fails = run.manifest.get("failures", [])
    L.append("## Failures and runtime\n")
    L.append(f"Failed fits: {len(fails)}." + ("" if not fails else " " + "; ".join(f["tag"] for f in fails)))
    rt = run.manifest.get("fit_runtime_seconds", {})
    if rt:
        L.append(f" Total recorded training time {sum(rt.values())/60:.1f} min over {len(rt)} fits.\n")

    L.append("## Limitations\n")
    L.append("- Synthetic 12 x 12 matrices with exactly two balanced groups and one shared item direction; "
             "the estimator assumes this structure, so results speak to this simulator only.")
    L.append(f"- {cfg['final_seeds']} independent training pairs: seed-level uncertainty is estimated from few fits.")
    L.append("- Linear policies over eight hand-built features; a richer policy class could separate the objectives more.")
    L.append("- ARI over 12 users is coarse (a single misassigned user changes it by a fixed step), so "
             "ARI rewards are sparse and the ARI policy's gradient signal is noisy.")
    L.append("- Exploratory comparisons use unadjusted 95% intervals and many of them are reported.\n")

    L.append("## Regenerate from saved arrays (no retraining)\n")
    L.append("```bash")
    L.append(f"python analyze.py {d.as_posix() if not d.is_absolute() else 'runs/' + d.name}")
    L.append(f"python figures.py {d.as_posix() if not d.is_absolute() else 'runs/' + d.name}")
    L.append("```\n")
    L.append("Figures: `figures/` (training curves, performance versus queries, endpoints by budget, "
             "paired effects, query maps, screening).\n")
    (d / "results.md").write_text("\n".join(L), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description="Analyse a saved run without retraining.")
    ap.add_argument("run_dir")
    ap.add_argument("--no-results-md", action="store_true")
    args = ap.parse_args()
    analyze_run(args.run_dir)
    if not args.no_results_md:
        write_results_md(args.run_dir)
    print(f"wrote summary.csv, contrasts.csv, contrasts_per_seed.csv, behavior.csv"
          f"{'' if args.no_results_md else ', results.md'} in {args.run_dir}")


if __name__ == "__main__":
    main()

"""Tables, intervals and figures for a convergence follow-up run (no training).

Reads ``<run>/manifest.json``, ``scores.npz``, ``checkpoints/`` and
``lr_check_validation.csv`` plus the (read-only) source run, and writes
``checkpoint_endpoints.csv``, ``checkpoint_differences.csv``,
``contrasts_by_checkpoint.csv``, ``behavior_by_checkpoint.csv``,
``validation_trajectories.csv``, ``lr_check_summary.csv``, ``replay.json``,
``results.md`` and ``figures/*.png``.

Usage:  python convergence_analysis.py runs/convergence_v1
"""
from __future__ import annotations

import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

import analyze as A
import experiment as E

P_COLOR, G_COLOR = "#257de0", "#f47230"
POL = {"rmse": "P", "ari": "G"}


class Conv:
    def __init__(self, run_dir):
        self.dir = Path(run_dir)
        self.manifest = json.loads((self.dir / "manifest.json").read_text(encoding="utf-8"))
        self.cfg = self.manifest["config"]
        src = Path(self.manifest["source_run"])
        if not src.is_absolute():
            src = Path(__file__).resolve().parent / src
        self.src_dir = src
        self.src_manifest = json.loads((src / "manifest.json").read_text(encoding="utf-8"))
        with np.load(self.dir / "scores.npz") as z:
            self.scores = {k: z[k] for k in z.files}
        self.ckpts = sorted(int(c) for c in self.cfg["checkpoints"])
        self.budgets = [int(b) for b in self.cfg["budgets"]]
        self.R = int(self.cfg["final_seeds"])
        self.boot = A.Bootstrapper(int(self.cfg["bootstrap_draws"]), int(self.src_manifest["config"]["root_seed"]))
        self.level = float(self.cfg["interval"])

    def end(self, sc, B, obj, c, metric):
        return self.scores[f"{sc}__B{B}__rl_{obj}__u{c}__{metric}"][:, B, :]

    def queries(self, sc, B, obj, c):
        return self.scores[f"{sc}__B{B}__rl_{obj}__u{c}__queries"].astype(np.int64)


def ckpt_file(run_dir: Path, tag: str, c: int) -> Path:
    return run_dir / "checkpoints" / f"{tag}__u{c:04d}.npz"


def _interval(conv, c, level=None):
    est, lo, hi, cc = conv.boot.interval(c, conv.level if level is None else level)
    return est, lo, hi, cc


def build_endpoints(conv):
    rows = []
    for B in conv.budgets:
        for obj in E.OBJECTIVES:
            for c in conv.ckpts:
                for sc in conv.cfg["test_scenarios"]:
                    for metric in ("rmse", "ari"):
                        x = conv.end(sc, B, obj, c, metric)
                        est, lo, hi, _ = _interval(conv, x)
                        rows.append(dict(budget=B, policy=POL[obj], objective=obj, checkpoint=c, scenario=sc,
                                         metric=metric, mean=est, ci_lo=lo, ci_hi=hi,
                                         per_seed=";".join(f"{v:.5f}" for v in x.mean(axis=1))))
    return rows


def build_differences(conv):
    rows = []
    for B in conv.budgets:
        for obj in E.OBJECTIVES:
            for c1, c2 in combinations(conv.ckpts, 2):
                for sc in conv.cfg["test_scenarios"]:
                    for metric in ("rmse", "ari"):
                        d = conv.end(sc, B, obj, c2, metric) - conv.end(sc, B, obj, c1, metric)
                        est, lo, hi, _ = _interval(conv, d)
                        ps = d.mean(axis=1)
                        improve = (ps < 0) if metric == "rmse" else (ps > 0)
                        rows.append(dict(budget=B, policy=POL[obj], objective=obj, comparison=f"{c2}-{c1}",
                                         scenario=sc, metric=metric, estimate=est, ci_lo=lo, ci_hi=hi,
                                         excludes_zero=bool(lo > 0 or hi < 0),
                                         direction=("improvement" if (est < 0) == (metric == "rmse") else "worse"),
                                         seeds_improving=int(improve.sum()), n_seeds=len(ps),
                                         per_seed=";".join(f"{v:.5f}" for v in ps)))
    return rows


def _h(conv, B, c):
    h1 = conv.end("sigma0.4", B, "ari", c, "rmse") - conv.end("sigma0.4", B, "rmse", c, "rmse")
    h2 = A.h2_contrast(conv.end("sigma0.8", B, "ari", c, "ari"), conv.end("sigma0.8", B, "rmse", c, "ari"),
                       conv.end("sigma0.4", B, "ari", c, "ari"), conv.end("sigma0.4", B, "rmse", c, "ari"))
    gap08 = conv.end("sigma0.8", B, "ari", c, "ari") - conv.end("sigma0.8", B, "rmse", c, "ari")
    rgap08 = conv.end("sigma0.8", B, "ari", c, "rmse") - conv.end("sigma0.8", B, "rmse", c, "rmse")
    gap04 = conv.end("sigma0.4", B, "ari", c, "ari") - conv.end("sigma0.4", B, "rmse", c, "ari")
    return {"H1": h1, "H2": h2, "ARI gap sigma0.4": gap04, "ARI gap sigma0.8": gap08,
            "RMSE(G)-RMSE(P) sigma0.8": rgap08}


def build_contrasts(conv):
    rows = []
    for B in conv.budgets:
        per = {c: _h(conv, B, c) for c in conv.ckpts}
        for name in per[conv.ckpts[0]]:
            for c in conv.ckpts:
                x = per[c][name]
                est, lo, hi, _ = _interval(conv, x)
                ps = x.mean(axis=1)
                rows.append(dict(budget=B, contrast=name, checkpoint=str(c), estimate=est, ci_lo=lo, ci_hi=hi,
                                 ci_level=conv.level, excludes_zero=bool(lo > 0 or hi < 0),
                                 seeds_positive=int((ps > 0).sum()), n_seeds=len(ps),
                                 per_seed=";".join(f"{v:.5f}" for v in ps)))
            for c1, c2 in combinations(conv.ckpts, 2):
                x = per[c2][name] - per[c1][name]
                est, lo, hi, _ = _interval(conv, x)
                ps = x.mean(axis=1)
                rows.append(dict(budget=B, contrast=name, checkpoint=f"change {c2}-{c1}", estimate=est, ci_lo=lo,
                                 ci_hi=hi, ci_level=conv.level, excludes_zero=bool(lo > 0 or hi < 0),
                                 seeds_positive=int((ps > 0).sum()), n_seeds=len(ps),
                                 per_seed=";".join(f"{v:.5f}" for v in ps)))
    return rows


def build_behavior(conv):
    rows = []
    for B in conv.budgets:
        for sc in conv.cfg["test_scenarios"]:
            for c in conv.ckpts:
                oh = {}
                for obj in E.OBJECTIVES:
                    q = np.transpose(conv.queries(sc, B, obj, c), (0, 1, 2))  # (R, B, N)
                    du, di, uniq, maxu = A.query_stats(q)
                    oh[obj] = A.onehot_queries(q)
                    R = q.shape[0]
                    within = np.mean([A.jaccard(oh[obj][i], oh[obj][j]).mean() for i, j in combinations(range(R), 2)])
                    rows.append(dict(budget=B, scenario=sc, checkpoint=c, policy=POL[obj],
                                     mean_distinct_users=float(du.mean()), mean_distinct_items=float(di.mean()),
                                     mean_max_queries_per_user=float(maxu.mean()),
                                     all_queries_unique=bool(uniq.all()),
                                     jaccard_across_seeds=float(within)))
                j = A.jaccard(oh["rmse"], oh["ari"])
                rows.append(dict(budget=B, scenario=sc, checkpoint=c, policy="P|G same seed pair",
                                 jaccard_P_G=float(j.mean()),
                                 jaccard_P_G_per_seed=";".join(f"{v:.4f}" for v in j.mean(axis=1))))
    return rows


def build_validation(conv):
    rows = []
    last = conv.ckpts[-1]
    for m in conv.manifest["seed_mapping"]:
        p = ckpt_file(conv.dir, m["tag"], last)
        with np.load(p) as z:
            vl = z["val_log"]
        for upd, vr, va in vl:
            rows.append(dict(kind=m["kind"], budget=m["budget"], objective=m["objective"], policy=POL[m["objective"]],
                             lr=m["lr"], replicate=m["replicate"], update=int(upd), val_rmse=vr, val_ari=va))
    return rows


def build_replay(conv):
    """Checkpoint at the source run's update count versus the source weights and scores."""
    src_updates = int(conv.src_manifest["config"]["updates"])
    out = {"source_updates": src_updates, "applicable": src_updates in conv.ckpts and
           int(conv.cfg["episodes_per_update"]) == int(conv.src_manifest["config"]["episodes_per_update"])}
    if not out["applicable"]:
        out["note"] = "checkpoint list or episodes differ from the source run; replay comparison not applicable"
        return out
    with np.load(conv.src_dir / "weights.npz") as w:
        sw = {k: w[k] for k in w.files}
    with np.load(conv.src_dir / "scores.npz") as z:
        ss = {k: z[k] for k in z.files if "__main__" in k and "__rl_" in k}
    fits, max_w, n_equal = [], 0.0, 0
    for m in conv.manifest["seed_mapping"]:
        if m["source_weight_key"] not in sw:
            continue
        with np.load(ckpt_file(conv.dir, m["tag"], src_updates)) as z:
            th = z["theta"]
        diff = float(np.max(np.abs(th - sw[m["source_weight_key"]])))
        eq = bool(np.array_equal(th, sw[m["source_weight_key"]]))
        n_equal += eq
        max_w = max(max_w, diff)
        fits.append(dict(tag=m["tag"], max_abs_weight_diff=diff, bit_identical=eq))
    out["weights"] = {"compared": len(fits), "bit_identical": n_equal, "max_abs_diff": max_w, "fits": fits}
    sdiff = {}
    for B in conv.budgets:
        for obj in E.OBJECTIVES:
            for sc in conv.cfg["test_scenarios"]:
                for metric in ("rmse", "ari", "queries"):
                    src_key = f"{sc}__main__B{B}__rl_{obj}__{metric}"
                    if metric == "queries":
                        with np.load(conv.src_dir / "queries.npz") as q:
                            a = q[src_key] if src_key in q.files else None
                    else:
                        a = ss.get(src_key)
                    if a is None:
                        continue
                    b = conv.scores[f"{sc}__B{B}__rl_{obj}__u{src_updates}__{metric}"]
                    n = b.shape[-1]
                    sdiff[src_key] = float(np.max(np.abs(a[..., :n].astype(np.float64) - b.astype(np.float64))))
    out["test_scores_max_abs_diff"] = sdiff
    out["test_scores_identical"] = all(v == 0 for v in sdiff.values())
    return out


def build_lr_check(conv):
    rows = A.read_csv(conv.dir / "lr_check_validation.csv")
    lc = conv.cfg["lr_check"]
    rates = sorted(float(r) for r in lc["rates"])
    summ = []
    metric = "val_rmse" if lc["objective"] == "rmse" else "val_ari"
    for c in conv.ckpts:
        means = {}
        for lr in rates:
            vals = [float(r[metric]) for r in rows if float(r["lr"]) == lr and int(r["checkpoint"]) == c]
            means[lr] = float(np.mean(vals))
            summ.append(dict(checkpoint=c, lr=lr, metric=metric, mean_over_seeds=means[lr],
                             per_seed=";".join(f"{v:.5f}" for v in vals),
                             val_ari_mean=float(np.mean([float(r["val_ari"]) for r in rows
                                                         if float(r["lr"]) == lr and int(r["checkpoint"]) == c]))))
        best = (min if lc["objective"] == "rmse" else max)(means, key=means.get)
        for r in summ:
            if r["checkpoint"] == c:
                r["best_at_checkpoint"] = best
                r["best_on_lower_boundary"] = best == rates[0]
                r["best_on_upper_boundary"] = best == rates[-1]
    return summ


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------
def make_figures(conv, val_rows, endpoint_rows, contrast_rows, beh_rows, lr_rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figdir = conv.dir / "figures"
    figdir.mkdir(exist_ok=True)
    label = conv.cfg["label"]
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e6e6e6"})

    # 1. validation trajectories
    fig, axes = plt.subplots(len(conv.budgets), 2, figsize=(11, 3.6 * len(conv.budgets)), squeeze=False)
    for i, B in enumerate(conv.budgets):
        for j, metric in enumerate(("val_rmse", "val_ari")):
            ax = axes[i, j]
            for obj, col in (("rmse", P_COLOR), ("ari", G_COLOR)):
                rs = [r for r in val_rows if r["kind"] == "final" and r["budget"] == B and r["objective"] == obj]
                reps = sorted({r["replicate"] for r in rs})
                curves = []
                for rep in reps:
                    pts = sorted((r["update"], r[metric]) for r in rs if r["replicate"] == rep)
                    x, y = zip(*pts)
                    ax.plot(x, y, color=col, alpha=0.18, lw=0.8)
                    curves.append(y)
                ax.plot(x, np.mean(curves, axis=0), color=col, lw=2.2,
                        label=f"{POL[obj]} (mean of {len(reps)} seeds)")
            for c in conv.ckpts[:-1]:
                ax.axvline(c, color="#999", ls=":", lw=1)
            ax.set_title(f"B = {B}: greedy validation {'RMSE (lower is better)' if metric == 'val_rmse' else 'ARI (higher is better)'}")
            ax.set_xlabel("training update")
            if i == 0 and j == 0:
                ax.legend(frameon=False)
    fig.suptitle(f"Validation trajectories (sigma = 0.4, fixed validation bank)\n{label}", fontsize=11)
    fig.tight_layout()
    fig.savefig(figdir / "validation_trajectories.png", dpi=130)
    plt.close(fig)

    # 2. checkpoint endpoints
    scs = list(conv.cfg["test_scenarios"])
    fig, axes = plt.subplots(len(conv.budgets), 4, figsize=(15, 3.5 * len(conv.budgets)), squeeze=False)
    for i, B in enumerate(conv.budgets):
        for j, (metric, sc) in enumerate([(m, s) for m in ("rmse", "ari") for s in scs]):
            ax = axes[i, j]
            for k, (obj, col) in enumerate((("rmse", P_COLOR), ("ari", G_COLOR))):
                rs = sorted([r for r in endpoint_rows if r["budget"] == B and r["objective"] == obj
                             and r["scenario"] == sc and r["metric"] == metric], key=lambda r: r["checkpoint"])
                x = np.arange(len(rs)) + (k - 0.5) * 0.12
                y = [r["mean"] for r in rs]
                ax.vlines(x, [r["ci_lo"] for r in rs], [r["ci_hi"] for r in rs], color=col, lw=2)
                ax.plot(x, y, "o-", color=col, label=POL[obj])
            ax.set_xticks(range(len(conv.ckpts)), [str(c) for c in conv.ckpts])
            ax.set_xlabel("checkpoint (updates)")
            ax.set_title(f"B = {B}: {metric.upper()} at {sc.replace('sigma', 'sigma = ')}")
            if i == 0 and j == 0:
                ax.legend(frameon=False)
    fig.suptitle(f"Test endpoints by checkpoint (mean, 95% crossed-bootstrap CI)\n{label}", fontsize=11)
    fig.tight_layout()
    fig.savefig(figdir / "checkpoint_endpoints.png", dpi=130)
    plt.close(fig)

    # 3. H1 / H2 by checkpoint
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, name in zip(axes, ("H1", "H2")):
        for k, B in enumerate(conv.budgets):
            rs = [r for r in contrast_rows if r["budget"] == B and r["contrast"] == name
                  and not str(r["checkpoint"]).startswith("change")]
            rs = sorted(rs, key=lambda r: int(r["checkpoint"]))
            x = np.arange(len(rs)) + (k - 0.5) * 0.15
            ax.vlines(x, [r["ci_lo"] for r in rs], [r["ci_hi"] for r in rs], color=["#14213d", "#7a8aa8"][k % 2], lw=2)
            ax.plot(x, [r["estimate"] for r in rs], "o-", color=["#14213d", "#7a8aa8"][k % 2], label=f"B = {B}")
        ax.axhline(0, color="#999", lw=1)
        ax.set_xticks(range(len(conv.ckpts)), [str(c) for c in conv.ckpts])
        ax.set_xlabel("checkpoint (updates, equal for P and G)")
        ax.set_title(f"{name} by checkpoint (95% CI)")
        ax.legend(frameon=False)
    fig.suptitle(f"Headline contrasts at equal training duration\n{label}", fontsize=11)
    fig.tight_layout()
    fig.savefig(figdir / "contrasts_by_checkpoint.png", dpi=130)
    plt.close(fig)

    # 4. behaviour
    fig, axes = plt.subplots(len(conv.budgets), 3, figsize=(13, 3.3 * len(conv.budgets)), squeeze=False)
    for i, B in enumerate(conv.budgets):
        for j, (field, title) in enumerate((("mean_distinct_users", "distinct users queried"),
                                            ("mean_distinct_items", "distinct items queried"),
                                            ("jaccard_P_G", "P-G query overlap (Jaccard)"))):
            ax = axes[i, j]
            for sc, ls in zip(scs, ("-", "--")):
                if field == "jaccard_P_G":
                    rs = sorted([r for r in beh_rows if r["budget"] == B and r["scenario"] == sc
                                 and r["policy"].startswith("P|G")], key=lambda r: r["checkpoint"])
                    ax.plot([str(r["checkpoint"]) for r in rs], [r[field] for r in rs], "o" + ls, color="#14213d",
                            label=sc)
                else:
                    for pol, col in (("P", P_COLOR), ("G", G_COLOR)):
                        rs = sorted([r for r in beh_rows if r["budget"] == B and r["scenario"] == sc
                                     and r["policy"] == pol], key=lambda r: r["checkpoint"])
                        ax.plot([str(r["checkpoint"]) for r in rs], [r[field] for r in rs], "o" + ls, color=col,
                                label=f"{pol} {sc}")
            ax.set_title(f"B = {B}: {title}")
            ax.set_xlabel("checkpoint (updates)")
            if i == 0:
                ax.legend(frameon=False, fontsize=8)
    fig.suptitle(f"Query behaviour by checkpoint (test bank)\n{label}", fontsize=11)
    fig.tight_layout()
    fig.savefig(figdir / "behavior_by_checkpoint.png", dpi=130)
    plt.close(fig)

    # 5. learning-rate check (validation only)
    lc = conv.cfg["lr_check"]
    fig, ax = plt.subplots(figsize=(7.5, 4))
    rs = [r for r in val_rows if r["kind"] == "lr_check"]
    metric = "val_rmse" if lc["objective"] == "rmse" else "val_ari"
    palette = ["#14213d", "#257de0", "#f47230", "#7a8aa8", "#2a9d8f"]
    rates = sorted({r["lr"] for r in rs})
    for k, lr in enumerate(rates):
        col = palette[k % len(palette)]
        curves = []
        for rep in sorted({r["replicate"] for r in rs}):
            pts = sorted((r["update"], r[metric]) for r in rs if r["lr"] == lr and r["replicate"] == rep)
            x, y = zip(*pts)
            curves.append(y)
            ax.plot(x, y, color=col, alpha=0.25, lw=0.8)
        ax.plot(x, np.mean(curves, axis=0), color=col, lw=2.2, label=f"lr = {lr} (mean of {len(curves)} seeds)")
    for c in conv.ckpts[:-1]:
        ax.axvline(c, color="#999", ls=":", lw=1)
    ax.set_xlabel("training update")
    ax.set_ylabel(metric.replace("_", " "))
    ax.set_title(f"Learning-rate check, {POL[lc['objective']]} at B = {lc['budget']} (validation only, screening seeds)")
    ax.legend(frameon=False)
    fig.suptitle(label, fontsize=10)
    fig.tight_layout()
    fig.savefig(figdir / "lr_check.png", dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------
# results.md
# --------------------------------------------------------------------------
def _ci(r, d=4):
    return f"{r['estimate']:.{d}f} [{r['ci_lo']:.{d}f}, {r['ci_hi']:.{d}f}]"


def write_md(conv, endpoints, diffs, contrasts, beh, replay, lr_rows):
    cfg = conv.cfg
    L = [f"# Convergence follow-up: {cfg['label']}", "",
         "**Exploratory.** A follow-up on previously analysed data: the same test bank was used by the "
         "original study (`runs/full`), whose results stay the primary analysis and are not replaced.", "",
         f"Config hash `{conv.manifest['config_hash']}`; source run `{conv.manifest['source_run']}` (config hash "
         f"`{conv.manifest['source_config_hash']}`); protocol and analysis plan frozen at "
         f"{conv.manifest['protocol_frozen_at']}, before any checkpoint was scored on test.", "",
         f"Design: budgets {conv.budgets}; P and G each trained for {cfg['updates']} updates × "
         f"{cfg['episodes_per_update']} episodes at sigma = 0.4 for the source run's {conv.R} final seed pairs, at the "
         f"source run's frozen learning rates; checkpoints {conv.ckpts} from the same trajectory (complete Adam state "
         f"saved); greedy validation metrics logged every {cfg['validation_every']} updates; every checkpoint scored "
         f"on {len(conv.scores['test_ids'])} test matrices at sigma 0.4 and 0.8. Intervals: {int(conv.level * 100)}% "
         f"paired crossed bootstrap over seed pairs and matrices, {cfg['bootstrap_draws']} draws.", ""]
    # replay
    L += ["## Replay of the original 150-update fits", ""]
    if replay.get("applicable"):
        w = replay["weights"]
        L += [f"- Weights at checkpoint {replay['source_updates']} versus the source run's saved weights: "
              f"{w['bit_identical']} of {w['compared']} fits bit-identical (max abs difference {w['max_abs_diff']:.1e}).",
              f"- Test scores and query traces at that checkpoint versus the source run's saved arrays: identical = "
              f"{replay['test_scores_identical']} (largest abs difference "
              f"{max(replay['test_scores_max_abs_diff'].values()):.1e}).",
              "- Changing the configured update count did not change data seeds, action seeds or the (constant) "
              "learning rate: training cases and action draws depend only on (phase, replicate, update index).", ""]
    else:
        L += [f"- {replay.get('note')}", ""]
    # endpoints
    L += ["## Test endpoints by checkpoint (mean [95% CI])", "",
          "| B | Policy | Checkpoint | RMSE σ0.4 | RMSE σ0.8 | ARI σ0.4 | ARI σ0.8 |", "|---:|---|---:|---|---|---|---|"]
    for B in conv.budgets:
        for obj in E.OBJECTIVES:
            for c in conv.ckpts:
                cells = []
                for metric in ("rmse", "ari"):
                    for sc in ("sigma0.4", "sigma0.8"):
                        r = next(r for r in endpoints if r["budget"] == B and r["objective"] == obj
                                 and r["checkpoint"] == c and r["scenario"] == sc and r["metric"] == metric)
                        cells.append(f"{r['mean']:.4f} [{r['ci_lo']:.4f}, {r['ci_hi']:.4f}]")
                L.append(f"| {B} | {POL[obj]} | {c} | " + " | ".join(cells) + " |")
    # differences
    L += ["", "## Changes between checkpoints (95% CI; negative RMSE / positive ARI = improvement)", "",
          "| B | Policy | Change | Noise | ΔRMSE | ΔARI | Seeds improving (RMSE / ARI) |",
          "|---:|---|---|---|---|---|---|"]
    for B in conv.budgets:
        for obj in E.OBJECTIVES:
            for comp in [f"{b}-{a}" for a, b in combinations(conv.ckpts, 2)]:
                for sc in ("sigma0.4", "sigma0.8"):
                    rr = next(r for r in diffs if r["budget"] == B and r["objective"] == obj and r["comparison"] == comp
                              and r["scenario"] == sc and r["metric"] == "rmse")
                    ra = next(r for r in diffs if r["budget"] == B and r["objective"] == obj and r["comparison"] == comp
                              and r["scenario"] == sc and r["metric"] == "ari")
                    L.append(f"| {B} | {POL[obj]} | {comp} | {sc} | {_ci(rr)} | {_ci(ra)} | "
                             f"{rr['seeds_improving']}/{rr['n_seeds']} / {ra['seeds_improving']}/{ra['n_seeds']} |")
    # contrasts
    L += ["", "## H1 and H2 at equal training duration (95% CI)", "",
          "H1 = RMSE(G, 0.4) − RMSE(P, 0.4); H2 = gap(0.8) − gap(0.4) with gap = ARI(G) − ARI(P). "
          "The original primary analysis (150 updates, 97.5% intervals) is unchanged; these are exploratory.", "",
          "| B | Contrast | Checkpoint | Estimate [95% CI] | Seeds > 0 |", "|---:|---|---|---|---:|"]
    for r in contrasts:
        L.append(f"| {r['budget']} | {r['contrast']} | {r['checkpoint']} | {_ci(r)} | {r['seeds_positive']}/{r['n_seeds']} |")
    # behaviour
    L += ["", "## Query behaviour by checkpoint (sigma 0.4)", "",
          "| B | Checkpoint | P users / items | G users / items | P–G Jaccard |", "|---:|---:|---|---|---:|"]
    for B in conv.budgets:
        for c in conv.ckpts:
            get = lambda pol: next(r for r in beh if r["budget"] == B and r["scenario"] == "sigma0.4"
                                   and r["checkpoint"] == c and r["policy"] == pol)
            p, g, j = get("P"), get("G"), get("P|G same seed pair")
            L.append(f"| {B} | {c} | {p['mean_distinct_users']:.2f} / {p['mean_distinct_items']:.2f} | "
                     f"{g['mean_distinct_users']:.2f} / {g['mean_distinct_items']:.2f} | {j['jaccard_P_G']:.3f} |")
    # lr check
    lc = cfg["lr_check"]
    L += ["", f"## Learning-rate check: {POL[lc['objective']]} at B = {lc['budget']} (validation only)", "",
          f"Screening seeds 0–{int(lc['screening_seeds']) - 1}, {cfg['episodes_per_update']} episodes per update, "
          f"rates {lc['rates']}, compared at equal durations on the validation bank. Not used to select anything "
          "for the test analyses.", "",
          "| Checkpoint | lr | Mean validation " + ("RMSE" if lc["objective"] == "rmse" else "ARI") +
          " | Mean validation ARI | Per seed | Best at this checkpoint | Best on lower boundary |",
          "|---:|---:|---:|---:|---|---:|---|"]
    for r in lr_rows:
        L.append(f"| {r['checkpoint']} | {r['lr']} | {r['mean_over_seeds']:.4f} | {r['val_ari_mean']:.4f} | "
                 f"{r['per_seed']} | {r['best_at_checkpoint']} | {r['best_on_lower_boundary']} |")
    L += ["", "## Files", "",
          "`checkpoint_endpoints.csv`, `checkpoint_differences.csv`, `contrasts_by_checkpoint.csv`, "
          "`behavior_by_checkpoint.csv`, `validation_trajectories.csv`, `lr_check_validation.csv`, "
          "`lr_check_summary.csv`, `replay.json`, `scores.npz` (keys `{scenario}__B{B}__rl_{obj}__u{checkpoint}__"
          "{rmse|ari|queries}`), `checkpoints/*.npz` (theta, Adam moments, step, logs, validation log), "
          "`figures/`.", ""]
    (conv.dir / "results.md").write_text("\n".join(L), encoding="utf-8")


def analyze(run_dir):
    conv = Conv(run_dir)
    endpoints = build_endpoints(conv)
    diffs = build_differences(conv)
    contrasts = build_contrasts(conv)
    beh = build_behavior(conv)
    val_rows = build_validation(conv)
    replay = build_replay(conv)
    lr_rows = build_lr_check(conv)
    for name, rows in (("checkpoint_endpoints.csv", endpoints), ("checkpoint_differences.csv", diffs),
                       ("contrasts_by_checkpoint.csv", contrasts), ("behavior_by_checkpoint.csv", beh),
                       ("validation_trajectories.csv", val_rows), ("lr_check_summary.csv", lr_rows)):
        A.write_csv(conv.dir / name, rows)
    (conv.dir / "replay.json").write_text(json.dumps(replay, indent=1), encoding="utf-8")
    make_figures(conv, val_rows, endpoints, contrasts, beh, lr_rows)
    write_md(conv, endpoints, diffs, contrasts, beh, replay, lr_rows)
    return conv


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    analyze(sys.argv[1])
    print(f"analysis written to {sys.argv[1]}")

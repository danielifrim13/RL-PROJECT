"""Figures for a saved run.  Labels, budgets and settings are read from the run.

    python figures.py runs/full
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import experiment as E  # noqa: E402

# Validated reference categorical order (light mode); identity follows the policy.
COLORS = {"rl_rmse": "#257de0", "rl_ari": "#f47230", "fixed_rmse": "#257de0", "fixed_ari": "#f47230",
          "random": "#666666", "coverage": "#00b894", "leverage": "#6a4ce2", "uncertainty": "#008a17"}
STYLE = {"rl_rmse": "-", "rl_ari": "-", "fixed_rmse": "--", "fixed_ari": "--",
         "random": ":", "coverage": "-.", "leverage": "-.", "uncertainty": "-."}
MARK = {"rl_rmse": "o", "rl_ari": "s", "fixed_rmse": "o", "fixed_ari": "s",
        "random": "", "coverage": "^", "leverage": "v", "uncertainty": "D"}
NAMES = {"rl_rmse": "P: adaptive RMSE policy", "rl_ari": "G: adaptive ARI policy",
         "fixed_rmse": "P fixed order", "fixed_ari": "G fixed order", "random": "random",
         "coverage": "coverage", "leverage": "leverage", "uncertainty": "uncertainty"}
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
POLICIES = ("rl_rmse", "rl_ari", "fixed_rmse", "fixed_ari", *E.HEURISTICS)


def _style():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 9,
        "axes.edgecolor": "#c2c2c2", "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
        "axes.spines.right": False, "axes.titlesize": 10, "axes.titlecolor": INK,
        "legend.frameon": False, "savefig.dpi": 200, "figure.dpi": 100, "lines.linewidth": 1.6})


def _load(run_dir):
    d = Path(run_dir)
    man = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    sel = json.loads((d / "selection.json").read_text(encoding="utf-8"))
    sc = np.load(d / "scores.npz")
    return d, man, man["config"], sel, sc


def _read_csv(p):
    with open(p, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _key(sc, var, B, pol):
    if var == "noU" and pol in E.HEURISTICS:
        var = "main"
    return f"{sc}__{var}__B{B}__{pol}"


def _traj(scores, sc, var, B, pol, metric):
    a = scores[_key(sc, var, B, pol) + f"__{metric}"]
    return a.mean(axis=0, keepdims=True) if pol in E.HEURISTICS else a


def _suptitle(fig, cfg, text):
    fig.suptitle(f"{text}\n{cfg['label']}", color=INK, fontsize=11)


def _sigma_label(cfg, sc):
    p = cfg["test_scenarios"].get(sc) or cfg["controls"].get(sc.replace("control_", ""))
    return f"sigma = {p['sigma']}, s = {p['strength']}" + (f", nuisance {p['nuisance']}" if p["nuisance"] else "")


def fig_training(d, cfg, sel):
    rows = [r for r in _read_csv(d / "training.csv") if r["phase"] == "final" and r["variant"] == "main"]
    budgets = [int(b) for b in cfg["budgets"]]
    fig, axes = plt.subplots(2, len(budgets), figsize=(3.6 * len(budgets), 5.4), squeeze=False)
    for j, B in enumerate(budgets):
        for i, metric in enumerate(("final_rmse", "final_ari")):
            ax = axes[i, j]
            for obj, pol in (("rmse", "rl_rmse"), ("ari", "rl_ari")):
                sub = [r for r in rows if int(r["budget"]) == B and r["objective"] == obj]
                reps = sorted({int(r["replicate"]) for r in sub})
                U = max(int(r["update"]) for r in sub) + 1
                arr = np.full((len(reps), U), np.nan)
                for r in sub:
                    arr[reps.index(int(r["replicate"])), int(r["update"])] = float(r[metric])
                m = np.nanmean(arr, 0)
                k = max(1, U // 15)
                sm = np.convolve(m, np.ones(k) / k, mode="valid")
                x = np.arange(len(sm)) + (k - 1) / 2
                lo, hi = np.nanpercentile(arr, [10, 90], axis=0)
                ax.fill_between(np.arange(U), lo, hi, color=COLORS[pol], alpha=0.12, lw=0)
                ax.plot(x, sm, color=COLORS[pol], label=NAMES[pol])
            r = sel["rates"][str(B)]
            ax.set_title(f"B = {B} (lr: P {r['rmse']}, G {r['ari']})")
            ax.set_xlabel("update")
            ax.set_ylabel("training RMSE after B queries" if metric == "final_rmse" else "training ARI after B queries")
            if i == 0 and j == 0:
                ax.legend(fontsize=7)
    _suptitle(fig, cfg, f"Training curves (final fits; mean over {cfg['final_seeds']} seeds, "
                        f"moving average; band = 10-90% of seeds; {cfg['episodes_per_update']} episodes/update)")
    fig.tight_layout()
    fig.savefig(d / "figures" / "training_curves.png")
    plt.close(fig)


def fig_vs_queries(d, cfg, sel, scores, B=None):
    B = B or int(cfg["primary_budget"])
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.2))
    for j, sc in enumerate(("sigma0.4", "sigma0.8")):
        for i, metric in enumerate(("rmse", "ari")):
            ax = axes[i, j]
            for pol in POLICIES:
                tr = _traj(scores, sc, "main", B, pol, metric)
                m = np.nanmean(tr, axis=(0, 2))
                ax.plot(np.arange(B + 1), m, STYLE[pol], color=COLORS[pol], marker=MARK[pol] or None,
                        markersize=4, markevery=max(1, B // 6), label=NAMES[pol])
            ax.set_title(_sigma_label(cfg, sc))
            ax.set_xlabel("queries made (t)")
            ax.set_ylabel("holdout RMSE (lower is better)" if metric == "rmse" else "ARI (higher is better)")
    axes[0, 0].legend(fontsize=7, ncol=2)
    _suptitle(fig, cfg, f"Performance versus queries, policies trained for B = {B} "
                        f"({len(scores['test_ids'])} test matrices; learned: mean over {cfg['final_seeds']} seeds)")
    fig.tight_layout()
    fig.savefig(d / "figures" / f"performance_vs_queries_B{B}.png")
    plt.close(fig)


def fig_endpoints(d, cfg, scores):
    budgets = [int(b) for b in cfg["budgets"]]
    summ = _read_csv(d / "summary.csv")
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.2))
    for j, sc in enumerate(("sigma0.4", "sigma0.8")):
        for i, metric in enumerate(("rmse", "ari")):
            ax = axes[i, j]
            for k, pol in enumerate(POLICIES):
                rows = [next(r for r in summ if r["scenario"] == sc and r["variant"] == "main"
                             and int(r["budget"]) == B and r["policy"] == pol and r["metric"] == metric)
                        for B in budgets]
                m = np.array([float(r["mean_end"]) for r in rows])
                lo = np.array([float(r["ci95_lo"]) for r in rows])
                hi = np.array([float(r["ci95_hi"]) for r in rows])
                x = np.array(budgets) * (1 + 0.012 * (k - 3.5))
                ax.vlines(x, lo, hi, color=COLORS[pol], lw=1.0)
                ax.plot(x, m, STYLE[pol], color=COLORS[pol], marker=MARK[pol] or ".", markersize=5,
                        lw=1.2, label=NAMES[pol])
            ax.set_xscale("log", base=2)
            ax.set_xticks(budgets, [str(b) for b in budgets])
            ax.minorticks_off()
            ax.set_title(_sigma_label(cfg, sc))
            ax.set_xlabel("query budget B (each learned point is a separate fit)")
            ax.set_ylabel("RMSE at t = B" if metric == "rmse" else "ARI at t = B")
    axes[0, 0].legend(fontsize=7, ncol=2)
    _suptitle(fig, cfg, "Endpoints across budgets (95% crossed-bootstrap intervals)")
    fig.tight_layout()
    fig.savefig(d / "figures" / "endpoints_by_budget.png")
    plt.close(fig)


def fig_effects(d, cfg):
    con = _read_csv(d / "contrasts.csv")
    P = int(cfg["primary_budget"])
    items = []
    for r in con:
        if r["family"] == "primary":
            items.append((f"{r['name']} (primary, {float(r['ci_level'])*100:.1f}%)", r))
    for B in cfg["budgets"]:
        for r in con:
            if r["family"] == "exploratory" and int(r["budget"]) == int(B) and r["name"] in (
                    "G_minus_P[rmse]", "G_minus_P[ari]") and True:
                items.append((f"B={B} {r['scenario']}: {r['name']}", r))
            if r["family"] == "exploratory" and int(r["budget"]) == int(B) and r["name"] == "H2_at_budget":
                items.append((f"B={B}: H2", r))
    for r in con:
        if r["family"] == "ablation" and r["name"] in ("H1", "H2"):
            items.append((f"{r['variant']}: {r['name']}", r))
        if r["family"] == "control" and r["name"].startswith("G_minus_P"):
            items.append((f"{r['scenario']}: {r['name']}", r))
    fig, axes = plt.subplots(1, 2, figsize=(11, 0.32 * len(items) + 1.6), sharey=True)
    for ax, metric in zip(axes, ("rmse", "ari")):
        for y, (lab, r) in enumerate(items):
            if r["metric"] != metric:
                continue
            est, lo, hi = float(r["estimate"]), float(r["ci_lo"]), float(r["ci_hi"])
            prim = r["family"] == "primary"
            col = "#191919" if prim else ("#257de0" if metric == "rmse" else "#f47230")
            ax.plot([lo, hi], [y, y], color=col, lw=2.2 if prim else 1.4)
            ax.plot(est, y, "o", color=col, markersize=6 if prim else 4.5)
        ax.axvline(0, color="#c2c2c2", lw=1)
        ax.set_title("RMSE contrasts (positive: G has higher error)" if metric == "rmse"
                     else "ARI contrasts (positive: G higher / gap widens)")
    axes[0].set_yticks(range(len(items)), [lab for lab, _ in items], fontsize=7)
    axes[0].invert_yaxis()
    _suptitle(fig, cfg, f"Paired effects, crossed bootstrap over seeds and matrices (primary B = {P}; "
                        "black = primary 97.5% CI, coloured = exploratory 95% CI)")
    fig.tight_layout()
    fig.savefig(d / "figures" / "paired_effects.png")
    plt.close(fig)


def fig_query_maps(d, cfg, B=None, matrix_index=0, replicate=0):
    B = B or int(cfg["primary_budget"])
    cases = np.load(d / "cases.npz")
    q = np.load(d / "queries.npz")
    init, hold = cases["test_init"][matrix_index], cases["test_hold"][matrix_index]
    z = cases["test_z"][matrix_index]
    mid = int(cases["test_ids"][matrix_index])
    order = np.argsort(-z, kind="stable")  # group +1 users first
    fig, axes = plt.subplots(2, 2, figsize=(9.4, 9.6))
    for i, sc in enumerate(("sigma0.4", "sigma0.8")):
        for j, pol in enumerate(("rl_rmse", "rl_ari")):
            ax = axes[i, j]
            qq = q[f"{sc}__main__B{B}__{pol}__queries"][replicate, :, matrix_index]
            img = np.ones((12, 12, 3))
            img[init] = (0.80, 0.80, 0.80)
            img[hold] = (0.20, 0.20, 0.20)
            ax.imshow(img[order], interpolation="nearest")
            col = COLORS[pol]
            for t, cell in enumerate(qq):
                u, it = divmod(int(cell), 12)
                r = int(np.where(order == u)[0][0])
                ax.add_patch(plt.Rectangle((it - 0.45, r - 0.45), 0.9, 0.9, color=col, alpha=0.85))
                ax.text(it, r, str(t + 1), ha="center", va="center", color="white", fontsize=7, weight="bold")
            ax.axhline(5.5, color="#ec4647", lw=1.2)
            ax.set_xticks(range(12))
            ax.set_yticks(range(12), [f"u{u} ({'+' if z[u] > 0 else '-'})" for u in order], fontsize=7)
            ax.set_xlabel("item")
            ax.grid(False)
            ax.set_title(f"{NAMES[pol]}\n{_sigma_label(cfg, sc)}", fontsize=9)
    handles = [plt.Rectangle((0, 0), 1, 1, color=(0.8, 0.8, 0.8)), plt.Rectangle((0, 0), 1, 1, color=(0.2, 0.2, 0.2)),
               plt.Rectangle((0, 0), 1, 1, color=COLORS["rl_rmse"]), plt.Rectangle((0, 0), 1, 1, color=COLORS["rl_ari"])]
    fig.legend(handles, ["initial observation", "protected holdout", "P query (number = order)",
                         "G query (number = order)"], loc="lower center", ncol=4, fontsize=8)
    _suptitle(fig, cfg, f"Query maps, test matrix id {mid}, training replicate {replicate}, B = {B} "
                        "(users sorted by true group; red line separates groups)")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(d / "figures" / f"query_maps_B{B}_matrix{mid}_rep{replicate}.png")
    plt.close(fig)


def fig_screening(d, cfg, sel):
    rows = [r for r in _read_csv(d / "validation.csv") if r["kind"] == "learned_screen" and r["failed"] == "False"]
    budgets = [int(b) for b in cfg["budgets"]]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, obj in zip(axes, ("rmse", "ari")):
        pol = f"rl_{obj}"
        for k, B in enumerate(budgets):
            lrs = sorted({float(r["lr"]) for r in rows})
            vals = [[float(r[f"val_{obj}"]) for r in rows if int(r["budget"]) == B and r["objective_or_policy"] == obj
                     and float(r["lr"]) == lr] for lr in lrs]
            m = [np.mean(v) for v in vals]
            ax.plot(lrs, m, marker="o", color=["#257de0", "#f47230", "#00b894"][k % 3], label=f"B = {B}")
            for lr, v in zip(lrs, vals):
                ax.plot([lr] * len(v), v, ".", color=["#257de0", "#f47230", "#00b894"][k % 3], alpha=0.4)
            s = float(sel["rates"][str(B)][obj])
            ax.plot([s], [m[lrs.index(s)]], marker="*", markersize=12, color=INK, ls="none")
        ax.set_xscale("log")
        ax.set_xticks(lrs, [str(x) for x in lrs])
        ax.minorticks_off()
        ax.set_xlabel("learning rate")
        ax.set_ylabel(f"validation {obj.upper()} at t = B ({'lower' if obj == 'rmse' else 'higher'} is better)")
        ax.set_title(f"{NAMES[pol]} screening (star = selected)")
        ax.legend(fontsize=7)
    _suptitle(fig, cfg, f"Learning-rate screening on {cfg['validation_matrices']} validation matrices, "
                        f"sigma = {cfg['simulator']['sigma_train']}, {cfg['screening_seeds']} seeds per rate")
    fig.tight_layout()
    fig.savefig(d / "figures" / "screening.png")
    plt.close(fig)


def make_figures(run_dir):
    _style()
    d, man, cfg, sel, scores = _load(run_dir)
    (d / "figures").mkdir(exist_ok=True)
    fig_training(d, cfg, sel)
    for B in cfg["budgets"]:
        fig_vs_queries(d, cfg, sel, scores, int(B))
    fig_endpoints(d, cfg, scores)
    fig_effects(d, cfg)
    fig_query_maps(d, cfg)
    fig_screening(d, cfg, sel)
    return sorted(p.name for p in (d / "figures").glob("*.png"))


def main():
    ap = argparse.ArgumentParser(description="Make figures for a saved run.")
    ap.add_argument("run_dir")
    args = ap.parse_args()
    print("\n".join(make_figures(args.run_dir)))


if __name__ == "__main__":
    main()

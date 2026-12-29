"""Redraw the report's figures from saved results (no training; only reads ``runs/``).

Usage, from the project root:  python tools/report_figures.py [--out docs/report_figures]
"""
import argparse
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiment import ari  # noqa: E402

FULL, CONV = ROOT / "runs/full", ROOT / "runs/convergence_v1"
P, G, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#555555", "#e7e7e7"
OTHER = {"uncertainty": ("#008a17", "D", "-."), "leverage": ("#6a4ce2", "v", "-."),
         "coverage": ("#00a583", "^", "-."), "random": ("#666666", None, ":")}
WIDTH = 6.5  # text width in inches, so font sizes below are the printed sizes

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 9,
    "axes.titlesize": 9.5, "axes.labelsize": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5, "legend.frameon": False, "axes.edgecolor": "#c2c2c2",
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
    "grid.color": GRID, "axes.axisbelow": True, "axes.spines.top": False,
    "axes.spines.right": False, "savefig.dpi": 300})


def rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def save(fig, out, name):
    fig.savefig(out / f"{name}.png")
    plt.close(fig)


def screening(out):
    data = [r for r in rows(FULL / "validation.csv") if r["kind"] == "learned_screen"]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.7), layout="constrained")
    for ax, obj, col, lab, title in ((axes[0], "rmse", "val_rmse", "validation RMSE (lower is better)", "P (prediction)"),
                                     (axes[1], "ari", "val_ari", "validation ARI (higher is better)", "G (grouping)")):
        for B, c, m in ((6, "#9aa3ad", "o"), (12, INK, "s"), (24, "#6a4ce2", "^")):
            d = {}
            for r in data:
                if int(r["budget"]) == B and r["objective_or_policy"] == obj:
                    d.setdefault(float(r["lr"]), []).append(float(r[col]))
            lrs = sorted(d)
            mean = [np.mean(d[x]) for x in lrs]
            ax.plot(range(len(lrs)), mean, color=c, marker=m, ms=5, label=f"{B} queries")
            i = int(np.argmin(mean) if obj == "rmse" else np.argmax(mean))
            ax.plot(i, mean[i], "o", ms=12, mfc="none", mec="#d62839", mew=1.6, clip_on=False,
                    label="selected" if B == 24 else None)
        ax.set_xticks(range(len(lrs)), [f"{x:g}" for x in lrs])
        ax.set(xlabel="learning rate", ylabel=lab, title=title)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=4)
    save(fig, out, "screening")


def training(out):
    data = [r for r in rows(FULL / "training.csv")
            if r["phase"] == "final" and r["variant"] == "main" and r["budget"] == "12"]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.6), layout="constrained")
    for ax, col, lab in ((axes[0], "final_rmse", "training RMSE after 12 queries"),
                         (axes[1], "final_ari", "training ARI after 12 queries")):
        for obj, c, name in (("rmse", P, "P (prediction)"), ("ari", G, "G (grouping)")):
            a = np.full((10, 150), np.nan)
            for r in data:
                if r["objective"] == obj:
                    a[int(r["replicate"]), int(r["update"])] = float(r[col])
            assert np.isfinite(a).all()
            sm = np.stack([np.convolve(x, np.ones(10) / 10, "valid") for x in a])
            x = np.arange(10, 151)
            ax.fill_between(x, sm.min(0), sm.max(0), color=c, alpha=0.15, lw=0)
            ax.plot(x, sm.mean(0), color=c, lw=1.8, label=name)
        ax.set(xlabel="training update", ylabel=lab)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=2)
    save(fig, out, "training")


def primary(out):
    c = {r["name"]: r for r in rows(FULL / "contrasts.csv") if r["family"] == "primary"}
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.7), layout="constrained")
    for ax, h, title in ((axes[0], "H1", "H1: RMSE of G minus RMSE of P"),
                         (axes[1], "H2", "H2: growth of G's ARI lead")):
        r = c[h]
        seeds = [float(x) for x in r["per_seed_means"].split(";")]
        ax.axhline(0, color="#8a8a8a", lw=1)
        ax.plot(range(1, 11), seeds, "o", color="#7f8a96", ms=6)
        e, lo, hi = (float(r[k]) for k in ("estimate", "ci_lo", "ci_hi"))
        ax.errorbar(12, e, yerr=[[e - lo], [hi - e]], fmt="s", color=INK, ms=7, capsize=4, lw=2)
        ax.set_xticks([1, 5, 10, 12], ["1", "5", "10", "mean"])
        ax.set(xlabel="training seed", title=title, ylabel="difference")
        ax.set_xlim(0.2, 13)
    save(fig, out, "primary")


def vs_queries(out, scores):
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 4.3), layout="constrained", sharex=True)
    for j, (sc, name) in enumerate((("sigma0.4", "training noise (σ = 0.4)"), ("sigma0.8", "doubled noise (σ = 0.8)"))):
        for i, (m, lab) in enumerate((("rmse", "RMSE (lower is better)"), ("ari", "ARI (higher is better)"))):
            ax = axes[i, j]
            for h, (c, mk, ls) in OTHER.items():
                key = next(k for k in scores.files if k.startswith(f"{sc}__main__") and k.endswith(f"__{h}__{m}")
                           and scores[k].shape[1] >= 13)
                y = scores[key].mean(axis=(0, 2))[:13]
                ax.plot(range(13), y, color=c, marker=mk, ls=ls, lw=1.3, ms=4, markevery=2, label=h)
            for pol, c, mk, lb in (("rl_rmse", P, "o", "P (prediction)"), ("rl_ari", G, "s", "G (grouping)")):
                y = scores[f"{sc}__main__B12__{pol}__{m}"].mean(axis=(0, 2))
                ax.plot(range(13), y, color=c, marker=mk, lw=2, ms=4.5, markevery=2, label=lb)
            if i == 0:
                ax.set_title(name)
            else:
                ax.set_xlabel("queries made")
            if j == 0:
                ax.set_ylabel(lab)
            ax.set_xticks(range(0, 13, 2))
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h[4:] + h[:4], l[4:] + l[:4], loc="outside lower center", ncol=6, columnspacing=1.2, handlelength=2.2)
    save(fig, out, "vs_queries")


def budgets(out):
    c = [r for r in rows(FULL / "contrasts.csv") if r["variant"] == "main" and r["name"].startswith("G_minus_P")
         and r["scenario"] in ("sigma0.4", "sigma0.8")]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.7), layout="constrained")
    for ax, m, t in ((axes[0], "rmse", "RMSE of G minus RMSE of P\n(above zero: P predicts better)"),
                     (axes[1], "ari", "ARI of G minus ARI of P\n(above zero: G groups better)")):
        ax.axhline(0, color="#8a8a8a", lw=1)
        for sc, col, mk, dx, lab in (("sigma0.4", INK, "o", -0.08, "training noise (σ = 0.4)"),
                                     ("sigma0.8", "#b5179e", "s", 0.08, "doubled noise (σ = 0.8)")):
            r = sorted((r for r in c if r["metric"] == m and r["scenario"] == sc), key=lambda r: int(r["budget"]))
            assert [int(x["budget"]) for x in r] == [6, 12, 24]
            e, lo, hi = (np.array([float(x[k]) for x in r]) for k in ("estimate", "ci_lo", "ci_hi"))
            ax.errorbar(np.arange(3) + dx, e, yerr=[e - lo, hi - e], fmt=mk, color=col, ms=6, capsize=3, lw=1.6, label=lab)
        ax.set_xticks(range(3), ["6", "12", "24"])
        ax.set(xlabel="query budget", title=t)
        ax.set_xlim(-0.5, 2.5)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=2)
    save(fig, out, "budgets")


def query_maps(out):
    q, c = np.load(FULL / "queries.npz"), np.load(FULL / "cases.npz")
    z, init, hold = c["test_z"][0], c["test_init"][0], c["test_hold"][0]
    order = np.concatenate([np.flatnonzero(z > 0), np.flatnonzero(z < 0)])
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.75), layout="constrained")
    sets = []
    for ax, pol, col, t in ((axes[0], "rl_rmse", P, "P (prediction)"), (axes[1], "rl_ari", G, "G (grouping)")):
        img = np.ones((12, 12, 3))
        img[init[order]] = matplotlib.colors.to_rgb("#c9c9c9")
        img[hold[order]] = matplotlib.colors.to_rgb("#333333")
        cells = q[f"sigma0.4__main__B12__{pol}__queries"][0, :, 0]
        sets.append(set(cells.tolist()))
        for t_, cell in enumerate(cells):
            r, k = int(np.flatnonzero(order == cell // 12)[0]), int(cell % 12)
            img[r, k] = matplotlib.colors.to_rgb(col)
            ax.text(k, r, str(t_ + 1), ha="center", va="center", fontsize=8, weight="bold",
                    color="white" if col == P else INK)
        ax.imshow(img)
        ax.grid(False)
        ax.set_xticks(np.arange(-0.5, 12), minor=True)
        ax.set_yticks(np.arange(-0.5, 12), minor=True)
        ax.grid(True, which="minor", color="#dddddd", lw=0.6)
        ax.tick_params(which="minor", length=0)
        ax.axhline(5.5, color="#d62839", lw=1.8)
        ax.set_xticks(range(12), range(1, 13))
        ax.set_yticks(range(12), [str(u + 1) for u in order])
        ax.set(xlabel="item", title=t)
    axes[0].set_ylabel("user (sorted by true group)")
    fig.legend(handles=[Patch(fc="#c9c9c9", label="known at the start"), Patch(fc="#333333", label="holdout"),
                        Patch(fc=P, label="queried by P"), Patch(fc=G, label="queried by G"),
                        Patch(fc="white", ec="#bbbbbb", label="not queried")],
               loc="outside lower center", ncol=5, columnspacing=1.2, handlelength=1.2)
    save(fig, out, "query_maps")
    a, b = sets
    print("example matrix: shared cells", len(a & b), "Jaccard", round(len(a & b) / len(a | b), 3))
    for n, s in zip("PG", sets):
        u, it = np.bincount([x // 12 for x in s], minlength=12), np.bincount([x % 12 for x in s], minlength=12)
        print(n, "per user", {i + 1: int(v) for i, v in enumerate(u) if v}, "per item", {i + 1: int(v) for i, v in enumerate(it) if v})


def weights(out):
    w = np.load(FULL / "weights.npz")
    names = ["ratings known for user", "ratings known for item", "user's rating spread", "|user score|",
             "|item direction|", "|centred item direction|", "leverage", "uncertainty"]
    fig, ax = plt.subplots(figsize=(WIDTH, 3.1), layout="constrained")
    ax.axvline(0, color="#8a8a8a", lw=1)
    for obj, c, mk, dy, lab in (("rmse", P, "o", -0.16, "P (prediction)"), ("ari", G, "s", 0.16, "G (grouping)")):
        a = np.stack([w[f"main__B12__{obj}__r{i}"] for i in range(10)])
        ax.errorbar(a.mean(0), np.arange(8) + dy, xerr=a.std(0, ddof=1), fmt=mk, color=c, ms=6, capsize=3, lw=1.5, label=lab)
        print(obj, "weights mean", a.mean(0).round(2), "sd", a.std(0, ddof=1).round(2))
    ax.set_yticks(range(8), names)
    ax.invert_yaxis()
    ax.set_xlabel("learned weight (mean and standard deviation over 10 seeds)")
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncol=2)
    save(fig, out, "weights")


def followup(out):
    c = rows(CONV / "contrasts_by_checkpoint.csv")
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.6), layout="constrained")
    for ax, h, t in ((axes[0], "H1", "H1: RMSE of G minus RMSE of P"), (axes[1], "H2", "H2: growth of G's ARI lead")):
        ax.axhline(0, color="#8a8a8a", lw=1)
        for B, col, mk, dx in ((12, INK, "s", -0.07), (24, "#6a4ce2", "^", 0.07)):
            r = [next(x for x in c if x["contrast"] == h and int(x["budget"]) == B and x["checkpoint"] == k)
                 for k in ("150", "300", "500")]
            e, lo, hi = (np.array([float(x[k]) for x in r]) for k in ("estimate", "ci_lo", "ci_hi"))
            ax.errorbar(np.arange(3) + dx, e, yerr=[e - lo, hi - e], fmt=mk + "-", color=col, ms=6, capsize=3, lw=1.5, label=f"{B} queries")
        ax.set_xticks(range(3), ["150", "300", "500"])
        ax.set(xlabel="training updates", title=t)
        ax.set_ylim(bottom=-0.008)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=2)
    save(fig, out, "followup")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "docs/report_figures"))
    out = Path(ap.parse_args().out)
    if (ROOT / "runs").resolve() in (out.resolve(), *out.resolve().parents):
        raise SystemExit("refusing to write inside runs/")
    out.mkdir(parents=True, exist_ok=True)
    screening(out), training(out), primary(out), budgets(out), query_maps(out), weights(out), followup(out)
    vs_queries(out, np.load(FULL / "scores.npz"))
    t = np.array([[1] * 6 + [0] * 6])
    p = t.copy(); p[0, 6] = 1
    print("ARI with one misplaced user:", round(float(ari(p, t)[0]), 3))


if __name__ == "__main__":
    main()

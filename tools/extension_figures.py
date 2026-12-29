"""Draw the report's figure for the neural network extension (only reads ``runs/``).

Usage, from the project root:  python tools/extension_figures.py [--run runs/extension_v1] [--out docs/report_figures]
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
P, G, INK, INK2 = "#257de0", "#f47230", "#191919", "#555555"
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 9, "axes.titlesize": 9.5,
    "axes.labelsize": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "axes.edgecolor": "#c2c2c2", "axes.grid": True,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "grid.color": "#e7e7e7", "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300})


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", default=str(ROOT / "runs/extension_v1"))
    ap.add_argument("--out", default=str(ROOT / "docs/report_figures"))
    args = ap.parse_args()
    out = Path(args.out)
    if (ROOT / "runs").resolve() in (out.resolve(), *out.resolve().parents):
        raise SystemExit("refusing to write inside runs/")
    a = np.load(Path(args.run) / "scores.npz")
    fig, axes = plt.subplots(1, 4, figsize=(6.5, 2.75), layout="constrained")
    panels = [("rmse", 0.4, P, "P: RMSE, σ = 0.4"), ("rmse", 0.8, P, "P: RMSE, σ = 0.8"),
              ("ari", 0.4, G, "G: ARI, σ = 0.4"), ("ari", 0.8, G, "G: ARI, σ = 0.8")]
    for ax, (m, sg, col, title) in zip(axes, panels):
        rule = a[f"uncertainty__{sg}__{m}"].mean()
        ax.axhline(rule, color=INK, lw=1.2, ls="--", label="uncertainty rule")
        for i, c in enumerate(("original", "linear", "mlp")):
            runs = a[f"{c}_{m}__{sg}__{m}"].mean(axis=1)
            ax.plot(i + np.linspace(-0.2, 0.2, len(runs)), runs, "o", color=col, alpha=0.35, ms=4, mew=0)
            ax.plot([i - 0.3, i + 0.3], [runs.mean()] * 2, color=col, lw=2.6)
        ax.set_xticks(range(3), ["linear,\noriginal", "linear,\nretuned", "neural\nnetwork"], rotation=90)
        ax.set_title(title)
        ax.set_xlim(-0.5, 2.5)
        ax.grid(False, axis="x")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", frameon=False, fontsize=8.5)
    fig.savefig(out / "extension.png")


if __name__ == "__main__":
    main()

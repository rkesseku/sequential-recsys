"""Build the brief's figures from docs/results/metrics.json, plus an architecture diagram."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"], "savefig.dpi": 300,
                     "axes.titlecolor": "black"})
from matplotlib.patches import FancyBboxPatch  # noqa: E402

HERE = Path(__file__).parent
FIG = HERE / "figures"
RESULTS = HERE.parent / "results"


ORDER = ["Popularity", "ItemKNN", "EASE", "SASRec", "Reranker"]
COLORS = {"Popularity": "#9aa5b1", "ItemKNN": "#7fa7d9", "EASE": "#3f73c4",
          "SASRec": "#1f4e9e", "Reranker": "#d9822b"}


def accuracy_bars(m: dict, path: Path) -> None:
    """Brief version of the accuracy plot: larger type and value labels on each bar."""
    names = [n for n in ORDER if n in m["models"]]
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.0))
    for ax, key, label in ((axes[0], "ndcg10", "NDCG@10"), (axes[1], "hr10", "HR@10")):
        vals = [m["models"][n][key] for n in names]
        mean = [v["mean"] for v in vals]
        err = [[v["mean"] - v["lo"] for v in vals], [v["hi"] - v["mean"] for v in vals]]
        ax.bar(names, mean, yerr=err, capsize=3, color=[COLORS[n] for n in names])
        for i, v in enumerate(vals):
            ax.text(i, v["hi"] + max(mean) * 0.02, f"{v['mean']:.3f}", ha="center", fontsize=8.5)
        ax.set_ylim(0, max(v["hi"] for v in vals) * 1.15)
        ax.set_title(f"{label} (test, 95% bootstrap CI)", fontsize=10.5, loc="left")
        ax.tick_params(axis="x", labelsize=8.5, rotation=20)
        plt.setp(ax.get_xticklabels(), ha="right", rotation_mode="anchor")
        ax.tick_params(axis="y", labelsize=9)
        ax.grid(axis="y", alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def popularity_and_training(m: dict, path: Path) -> None:
    """Accuracy against popularity concentration (left) and SASRec early stopping (right)."""
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(8, 3.3))
    offsets = {"Popularity": (-10, -4, "right"), "ItemKNN": (-8, -13, "right"),
               "EASE": (-8, 4, "right"), "SASRec": (8, -12, "left"), "Reranker": (8, 2, "left")}
    for n in [k for k in ORDER if k in m["models"]]:
        d = m["models"][n]
        x, y = d["head_share10"], d["ndcg10"]["mean"]
        ax.scatter(x, y, s=60, color=COLORS[n], zorder=3)
        dx, dy, ha = offsets[n]
        ax.annotate(f"{n} (cov. {d['coverage10']:.0%})", (x, y), textcoords="offset points",
                    xytext=(dx, dy), fontsize=8.5, ha=ha)
    ax.set_xlim(0.35, 1.08)
    ax.set_ylim(0, 0.205)
    ax.set_xlabel("share of top-10 slots given to the 10% most popular films", fontsize=9)
    ax.set_ylabel("test NDCG@10", fontsize=9.5)
    ax.set_title("Accuracy vs. popularity concentration", fontsize=10.5, loc="left")
    seed_colors = ["#1f4e9e", "#d9822b", "#2e7d32"]
    for (seed, curve), c in zip(m["sasrec_curves"].items(), seed_colors, strict=False):
        pts = [(e["epoch"], e["val_ndcg10"]) for e in curve if "val_ndcg10" in e]
        if pts:
            bx.plot(*zip(*pts, strict=True), marker=".", ms=4, lw=1.2, color=c,
                    label=f"seed {seed}")
    ease = m["tuning"]["ease_lambda_val_ndcg10"][str(m["tuning"]["ease_best_lambda"])]
    bx.axhline(ease, ls="--", color=COLORS["EASE"], label="EASE")
    bx.set_xlabel("epoch", fontsize=9.5)
    bx.set_ylabel("validation NDCG@10", fontsize=9.5)
    bx.set_title("SASRec early stopping", fontsize=10.5, loc="left")
    bx.legend(fontsize=8.5, loc="center right", frameon=False)
    for a in (ax, bx):
        a.grid(alpha=0.3)
        a.tick_params(labelsize=9)
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def recall_curve(m: dict, path: Path) -> None:
    """Recall@K for every model, redrawn in the brief's serif style."""
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    for n in [k for k in ORDER if k in m["models"]]:
        rc = m["models"][n]["recall_curve"]
        ks = sorted(int(k) for k in rc)
        ax.plot(ks, [rc[str(k)] for k in ks], marker="o", ms=3.5, lw=1.4, color=COLORS[n], label=n)
    ax.set_xscale("log")
    ax.set_xticks([1, 5, 10, 20, 50, 100])
    ax.set_xticklabels(["1", "5", "10", "20", "50", "100"])
    ax.set_xlabel("K (log scale)", fontsize=9)
    ax.set_ylabel("Recall@K (test)", fontsize=9)
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    ax.grid(alpha=0.3)
    ax.tick_params(labelsize=8.5)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def box(ax, x, y, w, h, text, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.03",
                                fc=color, ec="#1f4e9e", lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.2)


def arrow(ax, x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops={"arrowstyle": "->", "color": "#333", "lw": 1.1})


def architecture(path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.set_xlim(0, 10)
    ax.set_ylim(-0.15, 4)
    ax.axis("off")
    box(ax, 0.1, 1.5, 1.7, 1.0, "MovieLens-1M\n1.0M ratings\n6,040 users", "#eef3fb")
    box(ax, 2.2, 1.5, 1.8, 1.0, "Chronological\nleave-last-out\ntrain | val | test", "#eef3fb")
    # Every retriever is scored on test (dashed frame -> evaluation), and ItemKNN scores and
    # ranks are re-ranker features (rerank.FEATURES), so the baseline box also feeds the merge.
    ax.add_patch(FancyBboxPatch((4.37, 1.0), 2.26, 2.92,
                                boxstyle="round,pad=0.0,rounding_size=0.05",
                                fc="none", ec="#7f8fa6", lw=1.0, ls="--"))
    box(ax, 4.45, 3.1, 2.1, 0.7, "Popularity, ItemKNN\n(baselines)", "#f4f6f8")
    box(ax, 4.45, 2.1, 2.1, 0.7, "EASE\n(closed-form, tuned on val)", "#dbe6f7")
    box(ax, 4.45, 1.1, 2.1, 0.7, "SASRec transformer\n(3 seeds, early stop)", "#dbe6f7")
    box(ax, 7.0, 1.4, 1.35, 1.2, "Merge top-100\ncandidates\n+ 10 features", "#fdf0e3")
    box(ax, 8.6, 1.4, 1.3, 1.2, "LightGBM\nLambdaRank\n(trained on val)", "#fdf0e3")
    box(ax, 2.2, -0.1, 7.7, 0.7,
        "Full-catalog evaluation on the held-out last item: HR@10, NDCG@10, Recall@K,\n"
        "catalog coverage, popularity share, bootstrap CIs over users", "#eef7ee")
    arrow(ax, 1.8, 2.0, 2.2, 2.0)
    for y in (3.45, 2.45, 1.45):
        arrow(ax, 4.0, 2.0, 4.45, y)
    arrow(ax, 6.55, 3.45, 7.0, 2.5)
    arrow(ax, 6.55, 2.45, 7.0, 2.2)
    arrow(ax, 6.55, 1.45, 7.0, 1.8)
    arrow(ax, 5.5, 1.0, 5.5, 0.62)
    arrow(ax, 8.35, 2.0, 8.6, 2.0)
    arrow(ax, 9.25, 1.4, 9.25, 0.62)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def main() -> None:
    FIG.mkdir(exist_ok=True)
    architecture(FIG / "architecture.png")
    metrics = RESULTS / "metrics.json"
    if metrics.exists():
        m = json.loads(metrics.read_text())
        accuracy_bars(m, FIG / "accuracy.png")
        popularity_and_training(m, FIG / "popularity_training.png")
        recall_curve(m, FIG / "recall_curve.png")


if __name__ == "__main__":
    main()

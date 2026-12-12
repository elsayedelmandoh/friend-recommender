"""Draw the result figures from results/metrics.json.

    python -m src.plots --metrics results/metrics.json --out docs/images
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

MODEL_LABELS = {
    "popularity": "Popularity",
    "jaccard": "Jaccard",
    "cosine": "Cosine KNN",
    "knn_cf": "KNN-CF",
    "kmeans_knn": "K-means + KNN",
    "als": "ALS (MF)",
    "hybrid": "Hybrid",
}
COLORS = ["#8c8c8c", "#4c72b0", "#55a868", "#c44e52", "#8172b2", "#937860", "#dd8452"]


def _style() -> None:
    plt.rcParams.update({
        "figure.dpi": 160,
        "savefig.dpi": 160,
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
    })


def comparison(payload: dict, out: Path) -> Path:
    names = list(payload["models"])
    labels = [MODEL_LABELS.get(n, n) for n in names]
    metric_specs = [("recall@10", "Recall@10"), ("map@10", "MAP@10"), ("auc", "AUC")]

    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.2), sharey=True)
    y = np.arange(len(names))
    for ax, (key, title) in zip(axes, metric_specs):
        values = [payload["models"][n]["metrics"][key] for n in names]
        ax.barh(y, values, color=COLORS[: len(names)], height=0.62)
        ax.set_yticks(y, labels)
        ax.invert_yaxis()
        ax.set_title(title)
        for yi, value in zip(y, values):
            ax.text(value, yi, f" {value:.3f}", va="center", fontsize=7.5)
        ax.set_xlim(0, max(values) * 1.28)
    axes[0].set_xlabel("score")
    split = payload["split"]
    dataset = payload["dataset"]
    fig.suptitle(
        f"Friend recommendation on Last.fm Asia: {split['test_edges']:,} held-out friendships, "
        f"each of {split['eval_users']:,} users ranked against all {dataset['n_users']:,} candidates",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    path = out / "model_comparison.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def recall_curve(payload: dict, out: Path) -> Path:
    ks = payload["k_list"]
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    for color, (name, entry) in zip(COLORS, payload["models"].items()):
        values = [entry["metrics"][f"recall@{k}"] for k in ks]
        ax.plot(ks, values, marker="o", markersize=4, linewidth=1.6, color=color,
                label=MODEL_LABELS.get(name, name))
    ax.set_xlabel("k (recommendations per user)")
    ax.set_ylabel("Recall@k")
    ax.set_xticks(ks)
    ax.set_title("How many held-out friendships land in the top k")
    ax.legend(frameon=False, fontsize=8, ncol=2)
    fig.tight_layout()
    path = out / "recall_at_k.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def degree_strata(payload: dict, out: Path) -> Path:
    strata = payload["degree_strata_recall@10"]
    chosen = [n for n in ("popularity", "cosine", "knn_cf", "als", "hybrid") if n in strata]
    buckets = list(next(iter(strata.values())).keys())
    x = np.arange(len(buckets))
    width = 0.8 / len(chosen)

    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    for i, name in enumerate(chosen):
        values = [strata[name].get(b, np.nan) for b in buckets]
        ax.bar(x + (i - (len(chosen) - 1) / 2) * width, values, width,
               label=MODEL_LABELS.get(name, name), color=COLORS[list(payload["models"]).index(name)]
               if name in payload["models"] else "#444444")
    ax.set_xticks(x, buckets)
    ax.set_xlabel("friends in the training graph")
    ax.set_ylabel("Recall@10")
    ax.set_title("Recall@10 by how connected the user is")
    ax.legend(frameon=False, fontsize=8, ncol=3)
    fig.tight_layout()
    path = out / "degree_strata.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", default="results/metrics.json")
    parser.add_argument("--out", default="docs/images")
    args = parser.parse_args()

    payload = json.loads(Path(args.metrics).read_text(encoding="utf-8"))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    _style()
    for path in (comparison(payload, out), recall_curve(payload, out), degree_strata(payload, out)):
        print(f"wrote {path}")


if __name__ == "__main__":
    main()

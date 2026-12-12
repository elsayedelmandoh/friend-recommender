"""Train every recommender, tune the hybrid on validation data, evaluate on test data.

    python -m src.train --data-dir data/lastfm_asia --out results/metrics.json

The run is seeded, so the numbers written to ``results/metrics.json`` are the
numbers a rerun with the same seed reproduces.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .data import load_lastfm, split_edges
from .evaluate import evaluate_model, tune_alpha
from .models import (
    ALSRecommender,
    CosineRecommender,
    HybridRecommender,
    JaccardRecommender,
    KMeansKnnRecommender,
    KnnCFRecommender,
    PopularityRecommender,
)

K_LIST = (1, 5, 10, 20, 50)


def build_models(seed: int) -> dict[str, object]:
    return {
        "popularity": PopularityRecommender(),
        "jaccard": JaccardRecommender(),
        "cosine": CosineRecommender(),
        "knn_cf": KnnCFRecommender(n_neighbors=50),
        "kmeans_knn": KMeansKnnRecommender(n_clusters=50, seed=seed),
        "als": ALSRecommender(n_factors=32, regularization=0.1, confidence=10.0,
                              n_iter=15, seed=seed),
    }


def degree_strata(degrees: np.ndarray, per_user: np.ndarray) -> dict[str, float]:
    """Mean metric inside training-degree buckets, for models that care about popularity."""
    buckets = {"1-2": (1, 2), "3-5": (3, 5), "6-10": (6, 10), "11+": (11, np.inf)}
    out = {}
    for label, (low, high) in buckets.items():
        mask = (degrees >= low) & (degrees <= high)
        if mask.any():
            out[label] = float(per_user[mask].mean())
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data/lastfm_asia")
    parser.add_argument("--out", default="results/metrics.json")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--models", nargs="*", default=None,
                        help="subset of model names to run (default: all)")
    args = parser.parse_args()

    dataset = load_lastfm(args.data_dir)
    split = split_edges(dataset, seed=args.seed, val_fraction=args.val_fraction,
                        test_fraction=args.test_fraction)
    print(f"users={dataset.n_users} artists={dataset.n_artists} edges={dataset.n_edges}")
    print(f"train={len(split.train_edges)} val={len(split.val_edges)} test={len(split.test_edges)}")
    print(f"users with a test friendship: {len(split.test_pos)}")

    models = build_models(args.seed)
    if args.models:
        models = {name: model for name, model in models.items() if name in args.models}

    fitted: dict[str, object] = {}
    fit_seconds: dict[str, float] = {}
    for name, model in models.items():
        started = time.perf_counter()
        model.fit(dataset, split)
        fit_seconds[name] = time.perf_counter() - started
        fitted[name] = model
        print(f"fitted {name} in {fit_seconds[name]:.1f}s")

    results: dict[str, dict] = {}
    per_user: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name, model in fitted.items():
        started = time.perf_counter()
        result = evaluate_model(model, split.test_pos, split.train_adj, dataset.n_users, K_LIST)
        results[name] = {
            "metrics": result.metrics,
            "coverage": result.coverage,
            "n_eval_users": int(result.users.size),
            "eval_seconds": round(time.perf_counter() - started, 2),
            "fit_seconds": round(fit_seconds[name], 2),
        }
        per_user[name] = (result.users, result.per_user["recall@10"])
        print(f"{name:12s} recall@10={result.metrics['recall@10']:.4f} "
              f"map@10={result.metrics['map@10']:.4f} auc={result.metrics['auc']:.4f}")

    if {"cosine", "als"} <= set(fitted):
        alpha, val_metrics, alpha_grid = tune_alpha(
            fitted["cosine"], fitted["als"], split.val_pos, split.train_adj,
            dataset.n_users, k=10,
        )
        hybrid = HybridRecommender(fitted["cosine"], fitted["als"], alpha=alpha)
        hybrid.n_users = dataset.n_users
        started = time.perf_counter()
        result = evaluate_model(hybrid, split.test_pos, split.train_adj, dataset.n_users, K_LIST)
        results["hybrid"] = {
            "metrics": result.metrics,
            "coverage": result.coverage,
            "n_eval_users": int(result.users.size),
            "eval_seconds": round(time.perf_counter() - started, 2),
            "fit_seconds": 0.0,
            "alpha": alpha,
            "val_metrics": val_metrics,
            "alpha_grid_val_map@10": alpha_grid,
        }
        per_user["hybrid"] = (result.users, result.per_user["recall@10"])
        print(f"{'hybrid':12s} recall@10={result.metrics['recall@10']:.4f} "
              f"map@10={result.metrics['map@10']:.4f} auc={result.metrics['auc']:.4f} "
              f"(alpha={alpha})")
    else:
        print("skipping the hybrid: it needs both the cosine and als models")

    train_degree = np.asarray(split.train_adj.sum(axis=1)).ravel()
    strata = {
        name: degree_strata(train_degree[users], values)
        for name, (users, values) in per_user.items()
    }

    payload = {
        "dataset": {
            "name": "Last.fm Asia (SNAP, Rozemberczki & Sarkar 2020)",
            "n_users": dataset.n_users,
            "n_artists": dataset.n_artists,
            "n_edges": dataset.n_edges,
            "mean_degree": float(dataset.degree.mean()),
        },
        "split": {
            "seed": args.seed,
            "val_fraction": args.val_fraction,
            "test_fraction": args.test_fraction,
            "train_edges": int(len(split.train_edges)),
            "val_edges": int(len(split.val_edges)),
            "test_edges": int(len(split.test_edges)),
            "eval_users": int(len(split.test_pos)),
        },
        "k_list": list(K_LIST),
        "models": results,
        "degree_strata_recall@10": strata,
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

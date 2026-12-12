"""Ranking metrics for friend recommendation.

Each evaluated user is ranked against every other user in the graph, with the
user's training friends and the user themself removed from the candidate list, so
the metrics measure how well a model surfaces friendships it never saw.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp


@dataclass
class RankingResult:
    """Per-user ranking metrics plus the aggregate means."""

    metrics: dict[str, float]
    per_user: dict[str, np.ndarray]
    users: np.ndarray
    coverage: dict[str, float]


def _dcg(hits: np.ndarray) -> float:
    if hits.size == 0:
        return 0.0
    discounts = 1.0 / np.log2(np.arange(2, hits.size + 2))
    return float((hits * discounts).sum())


def evaluate_model(
    model,
    positives: dict[int, np.ndarray],
    train_adj: sp.csr_matrix,
    n_users: int,
    k_list: tuple[int, ...] = (1, 5, 10, 20, 50),
    batch_size: int = 256,
) -> RankingResult:
    """Rank every evaluated user's candidates with ``model`` and compute top-k metrics."""
    max_k = max(k_list)
    users = np.array(sorted(positives), dtype=np.int64)
    if users.size == 0:
        raise ValueError("no users with held-out edges to evaluate")

    records: dict[str, list[float]] = {}
    for k in k_list:
        for name in ("recall", "precision", "map", "ndcg"):
            records[f"{name}@{k}"] = []
    records["auc"] = []
    recommended: dict[int, set[int]] = {k: set() for k in k_list}

    for start in range(0, users.size, batch_size):
        batch = users[start:start + batch_size]
        scores = np.asarray(model.score_batch(batch), dtype=np.float64)
        for row, user in enumerate(batch):
            row_scores = scores[row].copy()
            row_scores[user] = -np.inf
            row_scores[train_adj.indices[train_adj.indptr[user]:train_adj.indptr[user + 1]]] = -np.inf
            if not np.isfinite(row_scores).any():
                continue
            truth = positives[int(user)]
            truth = truth[np.isfinite(row_scores[truth])]
            if truth.size == 0:
                continue

            order = np.argsort(-row_scores, kind="stable")
            top = order[:max_k]
            for k in k_list:
                recommended[k].update(int(v) for v in top[:k] if np.isfinite(row_scores[v]))

            finite = np.isfinite(row_scores)
            n_candidates = int(finite.sum())
            n_negatives = n_candidates - truth.size
            if n_negatives > 0:
                negatives = row_scores[finite & ~np.isin(np.arange(row_scores.size), truth)]
                wins = 0.0
                for value in row_scores[truth]:
                    wins += float((negatives < value).sum()) + 0.5 * float((negatives == value).sum())
                records["auc"].append(wins / (truth.size * n_negatives))

            for k in k_list:
                hits = np.isin(top[:k], truth)
                n_hits = int(hits.sum())
                records[f"recall@{k}"].append(n_hits / truth.size)
                records[f"precision@{k}"].append(n_hits / k)
                if n_hits:
                    precision_at_hit = np.cumsum(hits)[hits] / (np.flatnonzero(hits) + 1)
                    records[f"map@{k}"].append(float(precision_at_hit.sum() / min(truth.size, k)))
                    ideal = np.ones(min(truth.size, k))
                    records[f"ndcg@{k}"].append(_dcg(hits.astype(float)) / _dcg(ideal))
                else:
                    records[f"map@{k}"].append(0.0)
                    records[f"ndcg@{k}"].append(0.0)

    per_user = {name: np.asarray(values, dtype=np.float64) for name, values in records.items()}
    metrics = {name: float(values.mean()) for name, values in per_user.items() if values.size}
    coverage = {f"coverage@{k}": len(recommended[k]) / n_users for k in k_list}
    return RankingResult(metrics=metrics, per_user=per_user, users=users, coverage=coverage)


def tune_alpha(
    content_model,
    collaborative_model,
    positives: dict[int, np.ndarray],
    train_adj: sp.csr_matrix,
    n_users: int,
    alphas: tuple[float, ...] = (0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0),
    k: int = 10,
) -> tuple[float, dict[str, float], dict[str, float]]:
    """Pick the blend weight that maximises validation MAP@k for the hybrid model.

    Returns the winning alpha, the validation metrics at that alpha, and the whole
    grid of validation MAP@k values, so the choice can be inspected.
    """
    from .models import HybridRecommender

    best_alpha, best_score, best_metrics = None, -1.0, {}
    grid: dict[str, float] = {}
    for alpha in alphas:
        model = HybridRecommender(content_model, collaborative_model, alpha=alpha)
        model.n_users = n_users
        result = evaluate_model(model, positives, train_adj, n_users, k_list=(k,))
        score = result.metrics[f"map@{k}"]
        grid[f"{alpha:.1f}"] = score
        if score > best_score:
            best_alpha, best_score, best_metrics = alpha, score, result.metrics
    assert best_alpha is not None
    return best_alpha, best_metrics, grid

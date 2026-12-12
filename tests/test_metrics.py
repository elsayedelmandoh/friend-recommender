"""The ranking metrics, checked against hand-computed values."""
import numpy as np
import scipy.sparse as sp

from src.evaluate import evaluate_model


class FixedModel:
    """Returns a fixed score row for every requested user."""

    def __init__(self, scores: np.ndarray) -> None:
        self.scores = np.asarray(scores, dtype=float)

    def score_batch(self, users):
        return np.tile(self.scores, (len(users), 1))


def empty_adj(n: int) -> sp.csr_matrix:
    return sp.csr_matrix((n, n), dtype=np.float32)


def test_perfect_ranking_scores_one():
    scores = np.array([0.0, 0.9, 0.8, 0.1, 0.0])
    model = FixedModel(scores)
    result = evaluate_model(model, {0: np.array([1])}, empty_adj(5), 5, k_list=(1, 2))
    assert result.metrics["recall@1"] == 1.0
    assert result.metrics["precision@1"] == 1.0
    assert result.metrics["map@1"] == 1.0
    assert result.metrics["ndcg@1"] == 1.0
    assert result.metrics["auc"] == 1.0


def test_rank_two_hit_gives_half_precision():
    scores = np.array([0.0, 0.9, 0.8, 0.1, 0.0])
    model = FixedModel(scores)
    result = evaluate_model(model, {0: np.array([2])}, empty_adj(5), 5, k_list=(1, 2))
    assert result.metrics["recall@1"] == 0.0
    assert result.metrics["precision@2"] == 0.5
    assert result.metrics["map@2"] == 0.5
    assert abs(result.metrics["ndcg@2"] - 1 / np.log2(3)) < 1e-12


def test_auc_matches_hand_count():
    # user 0's held-out friend (user 1) sits above two of three candidates
    scores = np.array([0.0, 0.5, 0.4, 0.6, 0.1])
    model = FixedModel(scores)
    result = evaluate_model(model, {0: np.array([1])}, empty_adj(5), 5, k_list=(1,))
    assert abs(result.metrics["auc"] - 2 / 3) < 1e-12


def test_existing_friends_are_not_candidates():
    scores = np.array([0.0, 0.9, 0.8, 0.1, 0.0])
    adj = sp.csr_matrix((np.array([1.0]), (np.array([0]), np.array([1]))), shape=(5, 5))
    model = FixedModel(scores)
    result = evaluate_model(model, {0: np.array([2])}, adj, 5, k_list=(1,))
    assert result.metrics["recall@1"] == 1.0

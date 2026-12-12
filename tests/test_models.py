"""Model and split behaviour on a tiny synthetic graph."""
import numpy as np
import scipy.sparse as sp

from src.data import Dataset, split_edges
from src.models import JaccardRecommender, PopularityRecommender


def toy_dataset() -> Dataset:
    # user 0 and user 1 like the same artists; user 2 likes different ones
    rows = [0, 0, 1, 1, 2]
    cols = [0, 1, 0, 1, 2]
    features = sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(3, 3))
    edges = np.array([[0, 2], [1, 2]], dtype=np.int64)
    degree = np.array([1, 1, 2], dtype=np.int64)
    return Dataset(n_users=3, n_artists=3, features=features, edges=edges, degree=degree)


def test_jaccard_is_one_for_identical_profiles():
    dataset = toy_dataset()
    split = split_edges(dataset, seed=0, val_fraction=0.0, test_fraction=0.0)
    model = JaccardRecommender().fit(dataset, split)
    scores = model.score_batch(np.array([0, 1]))
    assert abs(scores[0, 1] - 1.0) < 1e-6
    assert scores[0, 2] == 0.0


def test_popularity_ranks_by_training_degree():
    dataset = toy_dataset()
    split = split_edges(dataset, seed=0, val_fraction=0.0, test_fraction=0.0)
    model = PopularityRecommender().fit(dataset, split)
    scores = model.score_batch(np.array([0]))[0]
    assert scores[2] > scores[1]


def test_split_has_no_overlapping_edges():
    dataset = toy_dataset()
    split = split_edges(dataset, seed=1, val_fraction=0.2, test_fraction=0.4)
    train = {tuple(sorted(edge)) for edge in split.train_edges}
    held_out = {tuple(sorted(edge)) for edge in np.vstack([split.val_edges, split.test_edges])}
    assert train.isdisjoint(held_out)


def test_split_is_reproducible():
    dataset = toy_dataset()
    first = split_edges(dataset, seed=7)
    second = split_edges(dataset, seed=7)
    assert np.array_equal(first.train_edges, second.train_edges)
    assert np.array_equal(first.test_edges, second.test_edges)

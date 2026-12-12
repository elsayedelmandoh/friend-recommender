"""Data loading and splitting for the Last.fm Asia friend-recommendation benchmark.

The dataset (Rozemberczki & Sarkar, 2020) is a public snapshot of Last.fm users
from Asian countries: nodes are users, edges are mutual follow relationships, and
each user carries the set of artists they liked. It is downloaded by
``scripts/download_data.py``.
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import scipy.sparse as sp

FEATURES_FILE = "lastfm_asia_features.json"
EDGES_FILE = "lastfm_asia_edges.csv"


@dataclass
class Split:
    """Train/validation/test edge split of one undirected social graph."""

    n_users: int
    train_edges: np.ndarray
    val_edges: np.ndarray
    test_edges: np.ndarray
    train_adj: sp.csr_matrix
    val_pos: dict[int, np.ndarray] = field(default_factory=dict)
    test_pos: dict[int, np.ndarray] = field(default_factory=dict)


@dataclass
class Dataset:
    """Users, liked-artist features and the friendship graph."""

    n_users: int
    n_artists: int
    features: sp.csr_matrix  # users x artists, binary
    edges: np.ndarray  # (n_edges, 2) undirected pairs, u < v
    degree: np.ndarray

    @property
    def n_edges(self) -> int:
        return int(self.edges.shape[0])


def load_lastfm(data_dir: str | Path) -> Dataset:
    """Load the Last.fm Asia graph and artist features from ``data_dir``."""
    data_dir = Path(data_dir)
    feats_path = data_dir / FEATURES_FILE
    edges_path = data_dir / EDGES_FILE
    for path in (feats_path, edges_path):
        if not path.exists():
            raise FileNotFoundError(
                f"{path} is missing. Run `python scripts/download_data.py` first."
            )

    with open(feats_path, encoding="utf-8") as handle:
        raw = json.load(handle)

    user_ids = sorted(int(uid) for uid in raw)
    index = {uid: i for i, uid in enumerate(user_ids)}
    n_users = len(user_ids)

    rows: list[int] = []
    cols: list[int] = []
    for uid in user_ids:
        for artist in raw[str(uid)]:
            rows.append(index[uid])
            cols.append(int(artist))
    n_artists = max(cols) + 1 if cols else 0
    data = np.ones(len(rows), dtype=np.float32)
    features = sp.csr_matrix((data, (rows, cols)), shape=(n_users, n_artists))
    features.sum_duplicates()
    features.data[:] = 1.0  # binary: artist liked or not

    pairs = set()
    with open(edges_path, encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            u, v = index[int(row["node_1"])], index[int(row["node_2"])]
            if u != v:
                pairs.add((min(u, v), max(u, v)))
    edges = np.array(sorted(pairs), dtype=np.int64)

    degree = np.bincount(edges.ravel(), minlength=n_users).astype(np.int64)
    return Dataset(n_users=n_users, n_artists=n_artists, features=features,
                   edges=edges, degree=degree)


def _to_adjacency(edges: np.ndarray, n_users: int) -> sp.csr_matrix:
    if edges.size == 0:
        return sp.csr_matrix((n_users, n_users), dtype=np.float32)
    rows = np.concatenate([edges[:, 0], edges[:, 1]])
    cols = np.concatenate([edges[:, 1], edges[:, 0]])
    data = np.ones(rows.shape[0], dtype=np.float32)
    adj = sp.csr_matrix((data, (rows, cols)), shape=(n_users, n_users))
    adj.sort_indices()
    return adj


def _positives(edges: np.ndarray, n_users: int) -> dict[int, np.ndarray]:
    out: dict[int, list[int]] = {}
    for u, v in edges:
        out.setdefault(int(u), []).append(int(v))
        out.setdefault(int(v), []).append(int(u))
    return {u: np.array(sorted(vs), dtype=np.int64) for u, vs in out.items()}


def split_edges(
    dataset: Dataset,
    seed: int = 42,
    val_fraction: float = 0.1,
    test_fraction: float = 0.2,
) -> Split:
    """Split edges into train/validation/test, keeping at least one train edge per user.

    The split is over edges rather than user stubs so that an edge never appears on
    both sides of the split. After the random assignment, every user who would be
    left with no train edge gets one of their held-out edges moved back to train.
    """
    rng = np.random.default_rng(seed)
    edges = dataset.edges.copy()
    order = rng.permutation(edges.shape[0])
    edges = edges[order]

    n_edges = edges.shape[0]
    n_test = int(round(test_fraction * n_edges))
    n_val = int(round(val_fraction * n_edges))
    test_edges = edges[:n_test]
    val_edges = edges[n_test:n_test + n_val]
    train_edges = edges[n_test + n_val:]

    train_deg = np.bincount(train_edges.ravel(), minlength=dataset.n_users)

    def repair(pool: np.ndarray) -> np.ndarray:
        """Move edges whose endpoints have no train edge back into the train set."""
        nonlocal train_edges, train_deg
        kept = []
        for i, (u, v) in enumerate(pool):
            if train_deg[u] == 0 or train_deg[v] == 0:
                train_edges = np.vstack([train_edges, pool[i:i + 1]])
                train_deg[u] += 1
                train_deg[v] += 1
                continue
            kept.append(i)
        return pool[np.array(kept, dtype=np.int64)] if kept else pool[:0]

    test_edges = repair(test_edges)
    val_edges = repair(val_edges)

    return Split(
        n_users=dataset.n_users,
        train_edges=train_edges,
        val_edges=test_edges if val_edges is None else val_edges,
        test_edges=test_edges,
        train_adj=_to_adjacency(train_edges, dataset.n_users),
        val_pos=_positives(val_edges, dataset.n_users),
        test_pos=_positives(test_edges, dataset.n_users),
    )


def tfidf(features: sp.csr_matrix) -> sp.csr_matrix:
    """L2-normalised TF-IDF weights over the artist-liked matrix.

    Users like roughly the same number of artists (median 400), so raw counts are
    nearly binary; the IDF term is what makes a rare shared artist count for more
    than a popular one.
    """
    n_users = features.shape[0]
    df = np.asarray((features > 0).sum(axis=0)).ravel()
    idf = np.log((1.0 + n_users) / (1.0 + df)) + 1.0
    weighted = features.multiply(idf).tocsr()
    norms = np.sqrt(np.asarray(weighted.multiply(weighted).sum(axis=1)).ravel())
    norms[norms == 0] = 1.0
    return sp.diags(1.0 / norms) @ weighted

"""Friend recommenders: the stages the two papers in this repository describe.

Every model implements the same interface: ``fit(dataset, split)`` then
``score_batch(users)``, which returns a dense ``(len(users), n_users)`` matrix of
friend-recommendation scores. Higher is better; the caller masks out the user's
existing friends before ranking.

The mapping to the papers:

* ``JaccardRecommender``    - similarity over what users like, Jaccard coefficient
                              (Shaikh & Khanna, 2015).
* ``CosineRecommender``     - user-profile similarity on TF-IDF weighted artist sets.
* ``KnnCFRecommender``      - K-nearest-neighbour collaborative filtering: friends of
                              the users most similar to you (Dawada & Swarndeep, 2020).
* ``KMeansKnnRecommender``  - K-means clustering, then KNN inside the cluster.
* ``ALSRecommender``        - collaborative filtering on the friendship graph itself,
                              implicit-feedback matrix factorisation.
* ``HybridRecommender``     - profile similarity blended with collaborative filtering.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from sklearn.cluster import MiniBatchKMeans

from .data import Dataset, Split, tfidf


class BaseRecommender:
    """Common interface for every recommender in this package."""

    name = "base"

    def fit(self, dataset: Dataset, split: Split) -> "BaseRecommender":
        self.n_users = dataset.n_users
        return self

    def score_batch(self, users: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class PopularityRecommender(BaseRecommender):
    """Non-personalised baseline: rank candidates by how many friends they have."""

    name = "popularity"

    def fit(self, dataset: Dataset, split: Split) -> "PopularityRecommender":
        super().fit(dataset, split)
        self.scores = np.asarray(split.train_adj.sum(axis=1)).ravel().astype(np.float32)
        return self

    def score_batch(self, users: np.ndarray) -> np.ndarray:
        return np.tile(self.scores, (len(users), 1))


class JaccardRecommender(BaseRecommender):
    """Jaccard similarity over liked-artist sets, as in the 2015 paper."""

    name = "jaccard"

    def fit(self, dataset: Dataset, split: Split) -> "JaccardRecommender":
        super().fit(dataset, split)
        self.features = dataset.features
        self.sizes = np.asarray(dataset.features.sum(axis=1)).ravel().astype(np.float32)
        return self

    def score_batch(self, users: np.ndarray) -> np.ndarray:
        block = self.features[users]
        intersection = (block @ self.features.T).toarray().astype(np.float32)
        union = self.sizes[users][:, None] + self.sizes[None, :] - intersection
        return np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)


class CosineRecommender(BaseRecommender):
    """Cosine similarity between TF-IDF weighted artist profiles."""

    name = "cosine"

    def fit(self, dataset: Dataset, split: Split) -> "CosineRecommender":
        super().fit(dataset, split)
        self.tfidf = tfidf(dataset.features)
        return self

    def score_batch(self, users: np.ndarray) -> np.ndarray:
        return (self.tfidf[users] @ self.tfidf.T).toarray().astype(np.float32)


class KnnCFRecommender(BaseRecommender):
    """KNN collaborative filtering: score a candidate by how many similar users follow them."""

    name = "knn_cf"

    def __init__(self, n_neighbors: int = 50) -> None:
        self.n_neighbors = n_neighbors

    def fit(self, dataset: Dataset, split: Split) -> "KnnCFRecommender":
        super().fit(dataset, split)
        self.tfidf = tfidf(dataset.features)
        self.adj = split.train_adj
        return self

    def score_batch(self, users: np.ndarray) -> np.ndarray:
        sim = (self.tfidf[users] @ self.tfidf.T).toarray()
        if self.n_neighbors < sim.shape[1]:
            # keep the strongest neighbours only, one row at a time
            keep = np.argpartition(-sim, self.n_neighbors - 1, axis=1)[:, : self.n_neighbors]
            masked = np.zeros_like(sim)
            rows = np.arange(sim.shape[0])[:, None]
            masked[rows, keep] = sim[rows, keep]
            sim = masked
        neighbours = sp.csr_matrix(sim)
        return (neighbours @ self.adj).toarray().astype(np.float32)


class KMeansKnnRecommender(BaseRecommender):
    """Cluster users with K-means, then rank candidates inside the user's own cluster."""

    name = "kmeans_knn"

    def __init__(self, n_clusters: int = 50, seed: int = 42) -> None:
        self.n_clusters = n_clusters
        self.seed = seed

    def fit(self, dataset: Dataset, split: Split) -> "KMeansKnnRecommender":
        super().fit(dataset, split)
        self.tfidf = tfidf(dataset.features)
        km = MiniBatchKMeans(
            n_clusters=self.n_clusters, random_state=self.seed, n_init=5, batch_size=1024
        )
        self.labels = km.fit_predict(self.tfidf)
        return self

    def score_batch(self, users: np.ndarray) -> np.ndarray:
        sim = (self.tfidf[users] @ self.tfidf.T).toarray().astype(np.float32)
        same_cluster = self.labels[None, :] == self.labels[users][:, None]
        # a candidate in the user's cluster outranks everyone outside it; cosine
        # similarity orders the candidates inside each group
        return sim + same_cluster.astype(np.float32)


class ALSRecommender(BaseRecommender):
    """Implicit-feedback matrix factorisation (Hu, Koren & Volinsky, 2008) on the friendship graph.

    The graph is symmetric, so users and items share one factor matrix. The model is
    trained on the training edges only; held-out edges are scored by the dot product
    of the two users' factors.
    """

    name = "als"

    def __init__(self, n_factors: int = 32, regularization: float = 0.1,
                 confidence: float = 10.0, n_iter: int = 15, seed: int = 42) -> None:
        self.n_factors = n_factors
        self.regularization = regularization
        self.confidence = confidence
        self.n_iter = n_iter
        self.seed = seed

    def fit(self, dataset: Dataset, split: Split) -> "ALSRecommender":
        super().fit(dataset, split)
        rng = np.random.default_rng(self.seed)
        n = dataset.n_users
        factors = rng.normal(0.0, 0.01, size=(n, self.n_factors))
        adj = split.train_adj.tocsr()
        neighbours = [adj.indices[adj.indptr[u]:adj.indptr[u + 1]] for u in range(n)]
        lam = self.regularization * np.eye(self.n_factors)
        alpha = self.confidence

        for _ in range(self.n_iter):
            yty = factors.T @ factors
            updated = np.empty_like(factors)
            for u in range(n):
                idx = neighbours[u]
                if idx.size == 0:
                    updated[u] = 0.0
                    continue
                v = factors[idx]
                a = yty + lam + alpha * (v.T @ v)
                b = (1.0 + alpha) * v.sum(axis=0)
                updated[u] = np.linalg.solve(a, b)
            factors = updated

        self.factors = factors.astype(np.float32)
        return self

    def score_batch(self, users: np.ndarray) -> np.ndarray:
        return self.factors[users] @ self.factors.T


class HybridRecommender(BaseRecommender):
    """Blend profile similarity with collaborative filtering, alpha tuned on validation data."""

    name = "hybrid"

    def __init__(self, content: BaseRecommender, collaborative: BaseRecommender,
                 alpha: float = 0.5) -> None:
        self.content = content
        self.collaborative = collaborative
        self.alpha = alpha

    def fit(self, dataset: Dataset, split: Split) -> "HybridRecommender":
        super().fit(dataset, split)
        self.content.fit(dataset, split)
        self.collaborative.fit(dataset, split)
        return self

    @staticmethod
    def _zscore(rows: np.ndarray) -> np.ndarray:
        mean = rows.mean(axis=1, keepdims=True)
        std = rows.std(axis=1, keepdims=True)
        std[std == 0] = 1.0
        return (rows - mean) / std

    def score_batch(self, users: np.ndarray) -> np.ndarray:
        content = self._zscore(self.content.score_batch(users))
        collab = self._zscore(self.collaborative.score_batch(users))
        return (self.alpha * content + (1.0 - self.alpha) * collab).astype(np.float32)

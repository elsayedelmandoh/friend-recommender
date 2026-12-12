"""Recommend friends for one user.

    python -m src.recommend --user 0 --k 10

Prints the user's existing friends in the training graph, then the ranked friend
suggestions with the number of artists they share, so a recommendation can be
explained rather than just scored.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .data import load_lastfm, split_edges
from .models import ALSRecommender, CosineRecommender, HybridRecommender


def load_alpha(path: str = "results/metrics.json", default: float = 0.6) -> float:
    metrics = Path(path)
    if metrics.exists():
        payload = json.loads(metrics.read_text(encoding="utf-8"))
        return float(payload.get("models", {}).get("hybrid", {}).get("alpha", default))
    return default


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--user", type=int, required=True)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--data-dir", default="data/lastfm_asia")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--alpha", type=float, default=None,
                        help="hybrid weight on profile similarity (default: the tuned value)")
    args = parser.parse_args()

    dataset = load_lastfm(args.data_dir)
    if not 0 <= args.user < dataset.n_users:
        raise SystemExit(f"user must be in [0, {dataset.n_users - 1}]")

    split = split_edges(dataset, seed=args.seed)
    alpha = args.alpha if args.alpha is not None else load_alpha()

    cosine = CosineRecommender().fit(dataset, split)
    als = ALSRecommender(seed=args.seed).fit(dataset, split)
    model = HybridRecommender(cosine, als, alpha=alpha)
    model.n_users = dataset.n_users

    user = np.array([args.user])
    scores = model.score_batch(user)[0]
    scores[args.user] = -np.inf
    friends = split.train_adj.indices[split.train_adj.indptr[args.user]:split.train_adj.indptr[args.user + 1]]
    scores[friends] = -np.inf

    order = np.argsort(-scores)[: args.k]
    profile = dataset.features[args.user]
    print(f"user {args.user}: {int(profile.sum())} artists liked, "
          f"{friends.size} friends in the training graph")
    print(f"hybrid blend: {alpha:.2f} x profile similarity + {1 - alpha:.2f} x collaborative filtering")
    print(f"\ntop {args.k} friend suggestions")
    for rank, candidate in enumerate(order, start=1):
        shared = dataset.features[candidate].multiply(profile).sum()
        print(f"  {rank:2d}. user {int(candidate):5d}  score {scores[candidate]:7.3f}  "
              f"shared artists {int(shared)}")


if __name__ == "__main__":
    main()

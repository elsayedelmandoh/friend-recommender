# From the papers to the code

Two papers sit in `Recommendation System/`. Neither ships code, a dataset, a fixed
split or a ranking metric, so this document records what each one proposes and exactly
where that idea lives in `src/`, including the places where the implementation had to
make a decision the papers leave open.

## Paper 1: lifestyle similarity instead of mutual friends

*Shaikh & Khanna, "Recommending Friends on Social Network with Artificial Intelligence
Approach", International Journal of Science and Research 4(12), December 2015.*

The argument: Facebook recommends people who share mutual friends, but people choose
friends by lifestyle, so recommendation should compare what users actually do and like.
The paper extracts a user's lifestyle from posts, comments and profile, measures
similarity with the Jaccard coefficient, and returns the candidates with the highest
recommendation score, using the mean similarity as a threshold.

| Paper idea | In this repository |
| --- | --- |
| Lifestyle data extracted from user-centric activity | The set of artists each user liked (`Dataset.features`), the public activity signal this dataset carries |
| Similarity between users | `JaccardRecommender` (`src/models.py`): `|A ∩ B| / |A ∪ B|` over artist sets |
| Weighted similarity where rare signals count more | `CosineRecommender` on TF-IDF weights (`src/data.py:tfidf`); an artist liked by 50 users weighs more than one liked by 5,000 |
| Ranked candidate list | `evaluate.py` ranks all non-friend candidates per user; `recommend.py` prints the top k for one user |

The paper also proposes a topic model over "life documents". That needs timestamped
activity text, which this dataset does not have, so it is not implemented. The Jaccard
and TF-IDF similarity models cover the part of the paper that this data can express.

## Paper 2: a six-stage pipeline

*Dawada & Swarndeep, "Friend Recommendation System using Machine Learning Algorithms: A
Survey Paper", IRJET 7(12), December 2020.*

The proposed system runs six stages: dataset, preprocessing, collaborative filtering,
K-means clustering, KNN, then prediction ranked by priority. The survey also compares
hierarchical clustering with K-means and mentions PCA for dimensionality reduction.

| Stage | Paper | Code |
| --- | --- | --- |
| 1. Dataset | Kaggle friend-recommendation data | Last.fm Asia from SNAP: a real social graph with real profile features, publicly downloadable without an account (`scripts/download_data.py`) |
| 2. Preprocessing | Remove extra data and empty space | `load_lastfm` builds a binary user x artist matrix, drops self-loops, deduplicates undirected edges; `tfidf` normalises profiles |
| 3. Collaborative filtering | Build a base from collaborative filtering | `ALSRecommender`: implicit-feedback ALS (Hu, Koren & Volinsky, 2008) on the training friendship graph, 32 factors, confidence 10, regularisation 0.1, 15 iterations |
| 4. K-means clustering | Cluster similar users | `KMeansKnnRecommender`: MiniBatchKMeans with 50 clusters over the artist profiles |
| 5. KNN | Check user profile for similarities | Two implementations: cosine similarity as a direct score, and `KnnCFRecommender`, which sums the similarity of the 50 nearest users who already follow the candidate |
| 6. Prediction, ranked | Sort by priority, highest first | `evaluate_model` produces a full ranking per user; `evaluate.py` turns it into Recall@k, Precision@k, MAP@k, NDCG@k and AUC |

PCA is not used: 7,842 artist dimensions over 7,624 users are cheap to multiply
sparsely, and the TF-IDF normalisation already handles the scale difference between
users who liked 40 artists and users who liked 940.

## What this repository adds

The papers stop at "the results show the recommendations reflect user preferences".
Three things were added to make the claim measurable:

1. **A hold-out protocol.** Edges are split 70/10/20 into train, validation and test.
   A user's training friends are removed from their candidate list, so a test hit is a
   friendship the model never saw. Users left with no training friend get one of their
   held-out edges moved back into training, which keeps the graph usable for everyone.
2. **Ranking metrics on the full candidate set.** No negative sampling: every evaluated
   user is ranked against all 7,624 users. Recall@k answers "how many of this user's
   held-out friendships are in the top k"; MAP@k and NDCG@k also care where inside the
   list they land; AUC summarises the whole ranking; coverage@k reports how much of the
   network a model ever recommends, because a model that recommends the same popular
   users to everyone can look good on recall alone.
3. **A hybrid.** `HybridRecommender` blends the z-scored profile similarity and the ALS
   scores, `alpha * profile + (1 - alpha) * collaborative`, with `alpha` selected on the
   validation split over a fixed grid. This is the combination the 2015 paper calls a
   hybrid approach without specifying a weighting.

## Design decisions worth knowing

- **Ties.** Ranking uses a stable sort on descending score, so equal scores keep user-id
  order. AUC is computed tie-aware (a tied negative counts as half a win), which matters
  for KNN-CF because it scores most candidates at exactly zero.
- **Clustering as ordering, not filtering.** A candidate inside the user's K-means
  cluster outranks everyone outside it, and cosine orders the candidates inside each
  group. Dropping out-of-cluster candidates entirely would make the metric depend on
  cluster luck rather than on the model.
- **One factor matrix for ALS.** The friendship graph is symmetric, so users and items
  share the same latent factors. Training uses the training edges only; test edges are
  never seen during fitting.
- **Seeds.** The edge split, K-means initialisation and ALS initialisation all take the
  `--seed` value (default 42). The run is deterministic on the same machine and library
  versions.

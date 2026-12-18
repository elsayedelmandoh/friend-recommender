# Friend recommendation on Last.fm Asia

A working friend recommender built from the two papers in this folder. It trains on a
public social network, ranks candidate friends for every user, and reports top-k quality
on friendships the model never saw. The training script is seeded, so the numbers in
[Results](#results) come back out of a rerun.

## Table of contents

- [Overview](#overview)
- [The papers](#the-papers)
- [How it works](#how-it-works)
- [Key features](#key-features)
- [Setup](#setup)
- [Usage](#usage)
- [Results](#results)
- [Demo](#demo)
- [Project structure](#project-structure)
- [Contributing](#contributing)
- [Licence](#licence)
- [Author](#author)

## Overview

The two papers describe friend recommendation from user profile data instead of the
"you share a mutual friend" rule that social networks use. This repository turns that
description into code and measures it.

- **Data:** the [LastFM Asia Social Network](https://snap.stanford.edu/data/feather-lastfm-social.html)
  graph from SNAP, published with Rozemberczki & Sarkar's
  [Characteristic Functions on Graphs](https://arxiv.org/abs/2005.07959) (CIKM 2020):
  7,624 users from Asian countries, 27,806 mutual-follow friendships, and the artists
  each user liked (7,842 distinct artists, median 400 per user).
- **Task:** for a user, rank everyone they are not already friends with. Friendships
  held out of training are the ground truth.
- **Models:** popularity, Jaccard similarity, cosine KNN, KNN collaborative filtering,
  K-means plus KNN, implicit-feedback matrix factorisation, and a hybrid of profile
  similarity with collaborative filtering.
- **Result:** the hybrid puts 28% of held-out friendships in the top 10 of 7,624
  candidates, against 3.4% for a popularity baseline.

## The papers

| Paper | File | What it proposes |
| --- | --- | --- |
| [Shaikh & Khanna, *Recommending Friends on Social Network with Artificial Intelligence Approach*](https://www.ijsr.net/archive/v4i12/NOV152104.pdf), IJSR 4(12), 2015 | `Recommendation System/NOV152104.pdf` | Discover a user's "lifestyle" from their posts, comments and profile, then compare users with a Jaccard-based similarity and recommend the highest scoring candidates |
| [Dawada & Swarndeep, *Friend Recommendation System using Machine Learning Algorithms: A Survey Paper*](https://www.irjet.net/archives/V7/i12/IRJET-V7I12113.pdf), IRJET 7(12), 2020 | `Recommendation System/IRJET-V7I12113.pdf` | A six-stage pipeline: dataset, preprocessing, collaborative filtering, K-means clustering, KNN, ranked prediction |

`info.txt` keeps the reading and data list collected while planning the project
(Facebook recommendation case study, Kaggle recruiting data, a books dataset, Python
recommender tutorials, sentiment-based product recommendation, a Figma file).

Neither paper publishes code, a fixed train/test split or a ranking metric, so nothing
here reproduces a figure from them. The pipeline follows what they describe; the
dataset and the measurements are this repository's own. See
[docs/METHOD.md](docs/METHOD.md) for the stage-by-stage mapping.

## How it works

1. **Preprocessing** - liked artists become a sparse user x artist matrix; edges are
   split 70/10/20 into train, validation and test friendships, with at least one
   training friend kept for every user.
2. **Collaborative filtering** - implicit ALS, as in
   [Hu, Koren & Volinsky (2008)](https://yifanhu.net/PUB/cf.pdf), factorises the
   training friendship graph (32 factors, confidence 10, 15 iterations) and scores a
   candidate by the dot product of the two users' factors.
3. **Profile similarity** - Jaccard over raw artist sets, and cosine over TF-IDF
   weighted artist sets. IDF matters because everyone likes a few thousand artists in
   common; a rare shared artist is the informative one.
4. **KNN** - two uses: cosine similarity as a direct score, and KNN collaborative
   filtering, which scores a candidate by the summed similarity of the 50 nearest users
   who already follow them.
5. **Clustering** - K-means with 50 clusters over the artist profiles, then candidates
   inside the user's own cluster are ranked ahead of everyone else.
6. **Ranking** - every model scores all 7,624 candidates for every evaluated user. The
   user's training friends and the user themself are removed before ranking, so a hit is
   a friendship the model had not seen.
7. **Hybrid** - z-scored cosine and ALS scores are blended as
   `alpha * profile + (1 - alpha) * collaborative`, with `alpha` chosen on the
   validation split (0.6 won).

## Key features

- Seven recommenders behind one interface (`fit` / `score_batch`), so they are compared
  on identical splits and identical candidate sets.
- Full-ranking evaluation: Recall@k, Precision@k, MAP@k, NDCG@k, AUC and catalogue
  coverage, not sampled-negative approximations.
- Deterministic split, seeds and hyperparameters; one command regenerates every number
  and every figure.
- A CLI that explains a single recommendation by the number of shared artists.
- Metric unit tests against hand-computed values.

## Setup

```bash
git clone https://github.com/elsayedelmandoh/friend-recommender.git
cd friend-recommender

python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python scripts/download_data.py          # downloads Last.fm Asia into data/lastfm_asia
```

The dataset is public: the
[LastFM Asia Social Network page](https://snap.stanford.edu/data/feather-lastfm-social.html)
on SNAP, collected by the
[FEATHER reference implementation](https://github.com/benedekrozemberczki/FEATHER).
It is not committed; `data/` is ignored by git.

## Usage

Train every model, tune the hybrid on validation data and write the metrics:

```bash
python -m src.train --data-dir data/lastfm_asia --out results/metrics.json
```

Roughly 70 seconds on a laptop CPU. `--seed 42` is the default, so the run reproduces
`results/metrics.json` exactly. Use `--models cosine als` to run a subset.

Draw the figures from a metrics file:

```bash
python -m src.plots --metrics results/metrics.json --out docs/images
```

Recommend friends for one user:

```bash
python -m src.recommend --user 29 --k 8
```

```
user 29: 591 artists liked, 6 friends in the training graph
hybrid blend: 0.60 x profile similarity + 0.40 x collaborative filtering

top 8 friend suggestions
   1. user  7579  score   7.391  shared artists 174
   2. user  4164  score   6.980  shared artists 327
   3. user  3584  score   6.368  shared artists 115
   4. user   810  score   6.187  shared artists 302
   5. user  2711  score   5.869  shared artists 67
   6. user  4104  score   5.862  shared artists 307
   7. user  7468  score   5.694  shared artists 100
   8. user  1633  score   5.682  shared artists 155
```

Run the tests:

```bash
pytest            # or: uv run pytest
```

## Results

Run: `python -m src.train --seed 42`, 20,147 training friendships, 2,583 validation
friendships, 5,076 held-out test friendships, 3,822 users with at least one held-out
friendship. Rerun from a fresh clone after `scripts/download_data.py`, this run reproduces
the Recall@10 column exactly, hybrid included at 0.279 with alpha 0.6. Each of those users is ranked against all 7,624 users in the network, minus
the friends they already had. Full run log and per-k detail:
[docs/RESULTS.md](docs/RESULTS.md).

![Model comparison: Recall@10, MAP@10 and AUC per recommender](docs/images/model_comparison.png)

| Model | Recall@1 | Recall@5 | Recall@10 | Recall@20 | Recall@50 | MAP@10 | NDCG@10 | AUC | Coverage@10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Popularity | 0.005 | 0.020 | 0.034 | 0.050 | 0.085 | 0.011 | 0.020 | 0.764 | 0.002 |
| Jaccard | 0.020 | 0.054 | 0.081 | 0.124 | 0.198 | 0.037 | 0.058 | 0.846 | 0.714 |
| Cosine KNN | 0.023 | 0.066 | 0.095 | 0.140 | 0.222 | 0.043 | 0.067 | 0.874 | 0.698 |
| KNN-CF | 0.035 | 0.101 | 0.149 | 0.217 | 0.331 | 0.070 | 0.108 | 0.767 | 0.311 |
| K-means + KNN | 0.021 | 0.061 | 0.087 | 0.129 | 0.202 | 0.040 | 0.062 | 0.805 | 0.712 |
| ALS (MF) | 0.057 | 0.163 | 0.242 | 0.337 | 0.476 | 0.121 | 0.179 | 0.906 | 0.154 |
| **Hybrid** | **0.067** | **0.189** | **0.279** | **0.382** | **0.537** | **0.140** | **0.205** | **0.951** | 0.344 |

![Recall@k for every recommender](docs/images/recall_at_k.png)

What the table says:

- Profile similarity alone (Jaccard, cosine) beats popularity but stays under 10%
  Recall@10: liking the same artists is a weak signal on its own.
- Collaborative filtering on the friendship graph is the strongest single model
  (24% Recall@10), and blending it with profile similarity adds another four points.
- The K-means stage from the survey paper did not help here: cluster-first ordering
  scored 8.7% Recall@10, below plain cosine at 9.5%. Clusters of artist profiles are
  coarse next to a 7,624-candidate ranking.
- KNN-CF has the lowest AUC of any non-trivial model (0.767) while ranking well in the
  top 10: it scores most candidates at exactly zero, so ties dominate the full ranking.

Recall@10 by how many training friends a user has:

![Recall@10 by user degree](docs/images/degree_strata.png)

Users with 11 or more training friends get 0.329 Recall@10 from the hybrid; users with
one or two get 0.229. Collaborative filtering has the most to work with when a user is
already well connected, which is the cold-start limit the papers do not address.

### Notes on the numbers

Every figure above comes from `results/metrics.json`, written by the training run in
this repository. The two papers report no metric this repository can reproduce: the
2015 paper describes its results qualitatively, and the 2020 survey quotes 86.5%
accuracy from the work it reviews, on its own dataset, for a different metric. Neither
number is used or claimed here.

## Demo

[![The recommender running: tests, a training run, recommendations for one user](docs/media/demo-poster.png)](docs/media/demo.mp4)

Also on YouTube: [friend-recommender - friend recommendation demo](https://youtu.be/jlmyk9IbHvI).

26 seconds of the project running in a terminal: the test suite, a two-model training
run with its metrics, the top 8 friend suggestions for user 29, and an ALS training run.
No narration or captions; the video shows the commands and their output as they happen.

There is no hosted demo: the commands under [Usage](#usage) are how you run it.

Kaggle notebook: [friend_recommender_lastfm](https://www.kaggle.com/code/elsayedelmandoh/friend-recommender-lastfm) - the recommender run end to end on Kaggle.

## Project structure

```
.
├── Recommendation System/       # the two reference papers
├── info.txt                     # reading and data list
├── src/
│   ├── data.py                  # dataset loading, TF-IDF features, edge splits
│   ├── models.py                # the seven recommenders
│   ├── evaluate.py              # ranking metrics and hybrid tuning
│   ├── train.py                 # train, tune, evaluate, write results/metrics.json
│   ├── recommend.py             # recommend friends for one user
│   └── plots.py                 # the figures in docs/images
├── scripts/download_data.py     # fetch Last.fm Asia from SNAP
├── tests/                       # metric and split tests
├── results/metrics.json         # every number in this README
└── docs/
    ├── METHOD.md                # papers to code, stage by stage
    ├── RESULTS.md               # run log, full metric tables, findings
    ├── images/                  # result figures
    └── media/                   # demo.mp4 and its poster frame
```

## Contributing

Issues and pull requests are welcome. Run `pytest` before opening a pull request, and
keep new models behind the `fit` / `score_batch` interface so they can be compared on
the same split.

## Licence

This repository is MIT licensed; see [LICENSE](LICENSE).

The two PDFs in `Recommendation System/` are the publishers' files of the papers this
project follows, kept here as references. The MIT licence above covers this repository's
code, data outputs and documentation, not those two papers; check the publishers' terms
before reusing them.

## Author

Developed by

* Elsayed Elmandoh - NLP/LLM Engineer - [elsayedelmandoh.github.io](https://elsayedelmandoh.github.io/)

# Run log and full metrics

Everything in `README.md` and in this file comes from one run of this repository's code.
No number is copied from a paper or from another project.

## Environment

| | |
| --- | --- |
| Command | `python -m src.train --data-dir data/lastfm_asia --out results/metrics.json` |
| Seed | 42 (default) |
| Python | 3.10.12 |
| numpy | 2.2.6 |
| scipy | 1.15.3 |
| scikit-learn | 1.7.2 |
| matplotlib | 3.10.9 |
| Wall time | 69 s (single CPU core, no GPU) |

## Data and split

| | |
| --- | --- |
| Dataset | Last.fm Asia, SNAP (Rozemberczki & Sarkar, 2020) |
| Users | 7,624 |
| Mutual-follow friendships | 27,806 |
| Mean friends per user | 7.29 |
| Distinct artists | 7,842 |
| Artists liked per user | median 400, min 0, max 944 |
| Training friendships | 20,147 |
| Validation friendships | 2,583 |
| Test friendships | 5,076 |
| Users with at least one test friendship | 3,822 |
| Candidates per ranked user | 7,624 minus existing friends |

## Run log

```
users=7624 artists=7842 edges=27806
train=20147 val=2583 test=5076
users with a test friendship: 3822
fitted popularity in 0.0s
fitted jaccard in 0.0s
fitted cosine in 0.1s
fitted knn_cf in 0.1s
fitted kmeans_knn in 3.5s
fitted als in 1.9s
popularity   recall@10=0.0339 map@10=0.0115 auc=0.7642
jaccard      recall@10=0.0812 map@10=0.0369 auc=0.8460
cosine       recall@10=0.0946 map@10=0.0432 auc=0.8738
knn_cf       recall@10=0.1487 map@10=0.0704 auc=0.7666
kmeans_knn   recall@10=0.0867 map@10=0.0397 auc=0.8047
als          recall@10=0.2419 map@10=0.1211 auc=0.9063
hybrid       recall@10=0.2790 map@10=0.1396 auc=0.9514 (alpha=0.6)
```

## Recall at every k

| Model | Recall@1 | Recall@5 | Recall@10 | Recall@20 | Recall@50 |
| --- | --- | --- | --- | --- | --- |
| Popularity | 0.005 | 0.020 | 0.034 | 0.050 | 0.085 |
| Jaccard | 0.020 | 0.054 | 0.081 | 0.124 | 0.198 |
| Cosine KNN | 0.023 | 0.066 | 0.095 | 0.140 | 0.222 |
| KNN-CF | 0.035 | 0.101 | 0.149 | 0.217 | 0.331 |
| K-means + KNN | 0.021 | 0.061 | 0.087 | 0.129 | 0.202 |
| ALS (MF) | 0.057 | 0.163 | 0.242 | 0.337 | 0.476 |
| Hybrid | 0.067 | 0.189 | 0.279 | 0.382 | 0.537 |

## Ranking quality at k = 10

| Model | Precision@10 | MAP@10 | NDCG@10 | AUC | Coverage@10 |
| --- | --- | --- | --- | --- | --- |
| Popularity | 0.007 | 0.011 | 0.020 | 0.764 | 0.002 |
| Jaccard | 0.020 | 0.037 | 0.058 | 0.846 | 0.714 |
| Cosine KNN | 0.023 | 0.043 | 0.067 | 0.874 | 0.698 |
| KNN-CF | 0.042 | 0.070 | 0.108 | 0.767 | 0.311 |
| K-means + KNN | 0.021 | 0.040 | 0.062 | 0.805 | 0.712 |
| ALS (MF) | 0.070 | 0.121 | 0.179 | 0.906 | 0.154 |
| Hybrid | 0.076 | 0.140 | 0.205 | 0.951 | 0.344 |

Coverage@10 is the share of the 7,624 users that appear in at least one top-10 list.
Popularity recommends almost the same handful of accounts to everyone; the profile
models spread their picks across the whole network.

## Hybrid weight selection

Validation MAP@10 for each blend weight (alpha weights profile similarity, 1 - alpha
weights ALS):

| alpha | 0.0 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.7 | 0.8 | 1.0 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Validation MAP@10 | 0.113 | 0.119 | 0.123 | 0.127 | 0.129 | **0.133** | 0.127 | 0.110 | 0.046 |

alpha = 0.6 wins on validation and is the value used for the test numbers above. The
curve is flat between 0.3 and 0.7, so the exact choice is not delicate; both signals
carry information.

## Recall@10 by how connected the user is

Training friends per user, hybrid model:

| Friends in training graph | Recall@10 |
| --- | --- |
| 1-2 | 0.229 |
| 3-5 | 0.250 |
| 6-10 | 0.315 |
| 11+ | 0.329 |

ALS alone shows the same gradient more sharply (0.165 to 0.316), which is expected: a
user with one friend gives collaborative filtering almost nothing to work with, while
profile similarity stays flat across the buckets (0.086 to 0.109). The hybrid inherits
a weaker cold-start penalty than ALS because the profile term carries those users.

## Findings

1. **Collaborative filtering beats profile similarity.** ALS reaches 0.242 Recall@10
   against 0.095 for cosine, even though both see the same users. Knowing who is
   already connected is worth more than knowing who likes the same music.
2. **The two signals are complementary.** The blend reaches 0.279 Recall@10 and 0.951
   AUC, better than either component at every k.
3. **The survey's clustering stage does not pay off here.** K-means plus KNN scores
   0.087 Recall@10, below plain cosine. Fifty clusters over 7,624 artist profiles are
   too coarse for a ranking where the useful neighbours are a few hundred users away.
4. **Jaccard is the weakest similarity.** Ignoring how common an artist is costs about
   1.5 points of Recall@10 against the TF-IDF cosine.
5. **KNN-CF ranks well but separates poorly.** Its Recall@10 (0.149) is the best of the
   similarity-based models, yet its AUC (0.767) is the worst outside popularity, because
   it leaves most candidates tied at zero.

## Limits of this evaluation

- The test friendships are a random 20% of edges. Real friend recommendation also cares
  about *when* a friendship forms; this dataset has no timestamps, so the split cannot
  be temporal.
- Users are ranked against every user in the graph, which includes users with no liked
  artists at all. Those candidates can only be reached by the collaborative model.
- One seed is reported. The split is deterministic for that seed, but the numbers have
  not been averaged over several splits, so differences below about one point should not
  be read as meaningful.
- The papers' own reported performance cannot be compared with these numbers: they use
  different data, and the survey's 86.5% accuracy is quoted from the work it reviews,
  not measured on a shared benchmark.

## Regenerating

```bash
python scripts/download_data.py
python -m src.train --data-dir data/lastfm_asia --out results/metrics.json
python -m src.plots --metrics results/metrics.json --out docs/images
```

`results/metrics.json` holds every number in this file, per model, plus the split
sizes, the tuned alpha, the validation grid and the degree strata.

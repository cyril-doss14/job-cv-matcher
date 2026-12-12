# Job–CV Retrieval Benchmark

A comparison of lexical, embedding and hybrid ranking under category-based relevance labels.

## Key results

<!-- KEY:START -->
| Metric | Value |
|---|---:|
| Job ads | 1,998 |
| Precision@10 | 0.699 |
| True recall@10 | 0.043 |
| NDCG@10 | 0.705 |
<!-- KEY:END -->

![Top-ten ranking metrics for the best method](results/ranking.png)

[![GitHub Actions](https://github.com/cyril-doss14/job-cv-matcher/actions/workflows/ci.yml/badge.svg)](https://github.com/cyril-doss14/job-cv-matcher/actions/workflows/ci.yml) ![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB) [![MIT licence](https://img.shields.io/badge/Licence-MIT-28704A)](LICENSE)

## Problem

Compare ranking methods on a reproducible retrieval task using weak labels.

## Data

[Resume Dataset](https://www.kaggle.com/datasets/snehaanbhawal/resume-dataset) and [LinkedIn Job Postings](https://www.kaggle.com/datasets/arshkon/linkedin-job-postings). Matching job families act as proxy labels.

## Approach

Rank CVs with TF-IDF, dense embeddings and hybrid retrieval. Precision is the relevant share of the returned list. True recall is the share of all relevant CVs retrieved. NDCG also gives more weight to higher-ranked hits.

## Results

<!-- RESULTS:START -->
1,998 job ads ranked against 1,805 CVs. A CV counts as relevant when its job family matches the ad's (weak labels, see `src/data.py`).

| method     |   precision@10 |   recall@10 |   ndcg@10 |   recall@50 |
|:-----------|---------------:|------------:|----------:|------------:|
| tfidf      |          0.644 |       0.039 |     0.651 |       0.175 |
| embeddings |          0.695 |       0.043 |     0.698 |       0.198 |
| hybrid     |          0.699 |       0.043 |     0.705 |       0.200 |

Precision divides by the returned list size, recall divides by all relevant CVs, and NDCG rewards placing relevant CVs higher.

Best method: **hybrid**. NDCG@10 by job family:

| family       |   ndcg@10 |
|:-------------|----------:|
| chef         |     0.889 |
| construction |     0.740 |
| design       |     0.767 |
| finance      |     0.760 |
| health       |     0.766 |
| hr           |     0.620 |
| it           |     0.599 |
| sales        |     0.615 |
| teaching     |     0.586 |
<!-- RESULTS:END -->

## What I'd do next

Add human-labelled retrieval pairs to test role-specific relevance and document which errors the proxy labels hide.

## How to run

Provide Kaggle credentials for `make data` or place the original `Resume.csv` and `postings.csv` under `data/raw/`.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
make setup
make data
make run
make test
```

Metrics and charts go to `results/`. Runs update the results in this README.

## What I learned

- I learned that a highly relevant top ten can still retrieve only a small share of a large relevant set.
- I use the same candidate pool to compare ranking methods.
- I treat job-family labels as an evaluation shortcut, with human judgments still needed.

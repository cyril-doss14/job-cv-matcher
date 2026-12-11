# Job and CV matching model

Ranks CVs against job ads (and the other way round) and measures how good the ranking is with **recall@k** and **NDCG@k**, comparing TF-IDF, sentence embeddings and a hybrid of both. This is the core problem behind talent-matching products.

## Data

- **CVs**: [Resume Dataset](https://www.kaggle.com/datasets/snehaanbhawal/resume-dataset), about 2,400 CVs in 24 categories.
- **Job ads**: [LinkedIn Job Postings](https://www.kaggle.com/datasets/arshkon/linkedin-job-postings), sampled to about 2,000 ads.

## Labels

There's no public set of "this CV fits this job" pairs, so relevance is built two ways:

1. **Weak labels**: CV categories and job-title keywords are mapped to shared job families (IT, finance, sales, HR, health, design, teaching, construction, chef). A CV is relevant to an ad when the families match. The rules are in `src/data.py`.
2. **Hand labels**: `make label` shows you top-ranked job–CV pairs one by one to mark relevant or not, then reports precision@5 by hand and how often the weak labels agree.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
make setup
make data    # Kaggle CLI with ~/.kaggle/kaggle.json, or download the two files into data/raw/
make run     # scores every method, writes results/ and updates this README
make label   # optional: hand-label 50 pairs
make test
```

## Results

<!-- RESULTS:START -->
### Results

1,998 job ads ranked against 1,805 CVs. A CV counts as relevant when its job family matches the ad's (weak labels, see `src/data.py`).

| method     |   recall@10 |   ndcg@10 |   recall@50 |
|:-----------|------------:|----------:|------------:|
| tfidf      |       0.039 |     0.651 |       0.175 |
| embeddings |       0.043 |     0.698 |       0.198 |
| hybrid     |       0.043 |     0.705 |       0.200 |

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

Four tests passed. Recall divides retrieved relevant CVs by all CVs in the query's labelled family. The labels are category-derived proxies for relevance. Human judgement, candidate suitability and demographic fairness were outside this run.
<!-- RESULTS:END -->

## Methods

- **TF-IDF** with unigrams and bigrams: strong on exact skills and titles.
- **Embeddings** (`all-MiniLM-L6-v2`): matches meaning when the wording differs.
- **Hybrid**: z-scored average of both, which usually beats either alone.

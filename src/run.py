import json
from pathlib import Path

import numpy as np
import pandas as pd

from .data import load
from .metrics import ndcg_at_k, precision_at_k, recall_at_k
from .rank import embed_scores, hybrid, tfidf_scores
from .readme import put_results

OUT = Path("results")


def evaluate(jobs, cvs, use_embeddings=True, write_readme=True, k=10):
    OUT.mkdir(exist_ok=True)
    rel = jobs["family"].to_numpy()[:, None] == cvs["family"].to_numpy()[None, :]
    S = {"tfidf": tfidf_scores(jobs.text, cvs.text)}
    if use_embeddings:
        S["embeddings"] = embed_scores(list(jobs.text), list(cvs.text))
        S["hybrid"] = hybrid(S["tfidf"], S["embeddings"])
    rows = []
    for name, s in S.items():
        rk = np.argsort(-s, 1)
        rows.append({"method": name, f"precision@{k}": precision_at_k(rel, rk, k), f"recall@{k}": recall_at_k(rel, rk, k), f"ndcg@{k}": ndcg_at_k(rel, rk, k),
                     "recall@50": recall_at_k(rel, rk, 50)})
    res = pd.DataFrame(rows)
    best = max(S, key=lambda n: res.set_index("method").loc[n, f"ndcg@{k}"])
    rk = np.argsort(-S[best], 1)
    fam = sorted(jobs.family.unique())
    per = pd.DataFrame([{"family": f, f"ndcg@{k}": ndcg_at_k(rel[(jobs.family == f).to_numpy()], rk[(jobs.family == f).to_numpy()], k)} for f in fam])
    res.to_csv(OUT / "scores.csv", index=False)
    per.to_csv(OUT / "per_family.csv", index=False)
    np.save(OUT / "best_ranking_top20.npy", rk[:, :20])
    (OUT / "metrics.json").write_text(json.dumps({"jobs": len(jobs), "cvs": len(cvs), "best": best, "scores": rows}, indent=2))
    rep = f"""### Results

{len(jobs):,} job ads ranked against {len(cvs):,} CVs. A CV counts as relevant when its job family matches the ad's (weak labels, see `src/data.py`).

{res.to_markdown(index=False, floatfmt='.3f')}

Precision divides by the returned list size, recall divides by all relevant CVs, and NDCG rewards placing relevant CVs higher.

Best method: **{best}**. NDCG@{k} by job family:

{per.to_markdown(index=False, floatfmt='.3f')}
"""
    (OUT / "REPORT.md").write_text(rep)
    if write_readme:
        put_results(rep)
    return res


if __name__ == "__main__":
    j, c = load()
    print(evaluate(j, c))

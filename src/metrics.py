import numpy as np


def recall_at_k(relevant: np.ndarray, ranked: np.ndarray, k: int) -> float:
    """relevant: bool matrix (queries x items); ranked: item indices per query."""
    hit = np.take_along_axis(relevant, ranked[:, :k], 1).sum(1)
    tot = relevant.sum(1)
    ok = tot > 0
    return float((hit[ok] / tot[ok]).mean())


def ndcg_at_k(relevant: np.ndarray, ranked: np.ndarray, k: int) -> float:
    k = min(k, ranked.shape[1])
    gains = np.take_along_axis(relevant, ranked[:, :k], 1).astype(float)
    disc = 1 / np.log2(np.arange(2, k + 2))
    dcg = (gains * disc).sum(1)
    ideal = np.array([disc[: min(int(r), k)].sum() for r in relevant.sum(1)])
    ok = ideal > 0
    return float((dcg[ok] / ideal[ok]).mean())

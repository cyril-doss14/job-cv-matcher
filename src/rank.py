"""Three ways to match job ads to CVs."""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


def tfidf_scores(jobs: list[str], cvs: list[str]) -> np.ndarray:
    v = TfidfVectorizer(stop_words="english", sublinear_tf=True, min_df=2, max_features=50000, ngram_range=(1, 2))
    v.fit(list(jobs) + list(cvs))
    return (v.transform(jobs) @ v.transform(cvs).T).toarray()


def embed_scores(jobs, cvs, model="sentence-transformers/all-MiniLM-L6-v2", max_chars=2000) -> np.ndarray:
    from sentence_transformers import SentenceTransformer

    m = SentenceTransformer(model)
    a = m.encode([t[:max_chars] for t in jobs], normalize_embeddings=True, batch_size=64, show_progress_bar=True)
    b = m.encode([t[:max_chars] for t in cvs], normalize_embeddings=True, batch_size=64, show_progress_bar=True)
    return a @ b.T


def hybrid(s1: np.ndarray, s2: np.ndarray, w: float = 0.5) -> np.ndarray:
    z = lambda s: (s - s.mean(1, keepdims=True)) / (s.std(1, keepdims=True) + 1e-9)
    return w * z(s1) + (1 - w) * z(s2)

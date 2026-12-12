import numpy as np
import pandas as pd

from src.data import job_family
from src.metrics import ndcg_at_k, recall_at_k


def test_job_family_rules():
    assert job_family("Junior Data Scientist") == "it"
    assert job_family("Staff Nurse") == "health"
    assert job_family("Head Chef") == "chef"
    assert job_family("Astronaut") is None


def test_metrics_perfect_and_worst():
    rel = np.array([[1, 1, 0, 0]], bool)
    good, bad = np.array([[0, 1, 2, 3]]), np.array([[2, 3, 0, 1]])
    assert recall_at_k(rel, good, 2) == 1 and recall_at_k(rel, bad, 2) == 0
    assert ndcg_at_k(rel, good, 4) == 1 and ndcg_at_k(rel, bad, 4) < 1


def test_tfidf_run(tmp_path, monkeypatch):
    from src.run import evaluate

    jobs = pd.DataFrame({"text": ["python machine learning data", "nurse ward patient care", "python data pipelines sql"] * 5,
                         "family": ["it", "health", "it"] * 5})
    cvs = pd.DataFrame({"text": ["data scientist python sql machine learning", "registered nurse patient ward"] * 6,
                        "family": ["it", "health"] * 6})
    monkeypatch.chdir(tmp_path)
    res = evaluate(jobs, cvs, use_embeddings=False, write_readme=False, k=3)
    assert res.loc[0, "ndcg@3"] > 0.9

def test_recall_uses_all_relevant_items_as_denominator():
    relevant = np.array([[1, 0, 1, 1]], dtype=bool)
    ranking = np.array([[0, 1, 2, 3]])
    assert recall_at_k(relevant, ranking, 1) == 1 / 3
    assert recall_at_k(relevant, ranking, 4) == 1


def test_precision_can_be_high_when_recall_is_low():
    from src.metrics import precision_at_k

    relevance = np.ones((1, 100), dtype=bool)
    ranking = np.arange(100)[None, :]
    assert precision_at_k(relevance, ranking, 10) == 1.0
    assert recall_at_k(relevance, ranking, 10) == 0.1
    assert ndcg_at_k(relevance, ranking, 10) == 1.0

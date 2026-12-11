"""Hand-label a sample of the best method's top matches to check the weak labels.
Writes results/hand_labels.csv; run again to continue where you stopped."""
from pathlib import Path

import numpy as np
import pandas as pd

from .data import load

OUT = Path("results/hand_labels.csv")


def main(n=50, seed=0):
    jobs, cvs = load()
    rk = np.load("results/best_ranking_top20.npy")
    r = np.random.default_rng(seed)
    done = pd.read_csv(OUT) if OUT.exists() else pd.DataFrame(columns=["job_i", "cv_i", "relevant"])
    rows = done.to_dict("records")
    while len(rows) < n:
        ji = int(r.integers(len(jobs)))
        ci = int(rk[ji, r.integers(5)])
        if any(x["job_i"] == ji and x["cv_i"] == ci for x in rows):
            continue
        print("\n" + "=" * 80 + f"\nJOB: {jobs.title[ji]}\n{jobs.description[ji][:600]}\n" + "-" * 80)
        print(f"CV ({cvs.category[ci]}): {cvs.text[ci][:600]}")
        a = input("Relevant? [y/n/q] ").strip().lower()
        if a == "q":
            break
        rows.append({"job_i": ji, "cv_i": ci, "relevant": int(a == "y"), "weak_label": int(jobs.family[ji] == cvs.family[ci])})
        pd.DataFrame(rows).to_csv(OUT, index=False)
    d = pd.DataFrame(rows)
    if len(d):
        print(f"\nPrecision@5 by hand: {d.relevant.mean():.0%}; agreement with weak labels: {(d.relevant == d.weak_label).mean():.0%}")


if __name__ == "__main__":
    main()

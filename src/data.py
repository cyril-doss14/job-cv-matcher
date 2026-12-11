"""Load CVs and job ads and give both a shared job-family label.

CVs come with a category (e.g. INFORMATION-TECHNOLOGY, FINANCE). Job ads don't,
so a job family is assigned from keywords in the title. That label is a weak,
rule-based signal; src/label.py lets you hand-label a sample to check it.
"""
import re
from pathlib import Path

import pandas as pd

FAMILIES = {
    "it": (["INFORMATION-TECHNOLOGY", "ENGINEERING"], r"software|developer|data scien|machine learning|data engineer|devops|it support|network|cloud|programmer"),
    "finance": (["FINANCE", "BANKING", "ACCOUNTANT"], r"accountant|finance|financial|banking|bookkeep|audit|payroll"),
    "sales": (["SALES", "BUSINESS-DEVELOPMENT"], r"sales|business development|account executive|account manager"),
    "hr": (["HR"], r"\bhr\b|human resources|recruit|talent acquisition|people partner"),
    "health": (["HEALTHCARE", "FITNESS"], r"nurse|medical|health|clinical|physio|pharmac|fitness"),
    "design": (["DESIGNER", "ARTS", "DIGITAL-MEDIA"], r"designer|graphic|ux|ui |creative|artist|video"),
    "teaching": (["TEACHER"], r"teacher|tutor|lecturer|instructor"),
    "construction": (["CONSTRUCTION"], r"construction|site manager|carpenter|electrician|plumber"),
    "chef": (["CHEF"], r"\bchef\b|\bcook\b|kitchen"),
}
CV_TO_FAMILY = {c: f for f, (cats, _) in FAMILIES.items() for c in cats}


def job_family(title: str) -> str | None:
    t = str(title).lower()
    for f, (_, pat) in FAMILIES.items():
        if re.search(pat, t):
            return f
    return None


def load(raw=Path("data/raw"), n_jobs=2000, seed=42):
    cvs = pd.read_csv(raw / "Resume" / "Resume.csv") if (raw / "Resume").exists() else pd.read_csv(raw / "Resume.csv")
    cvs = cvs.rename(columns={"Resume_str": "text", "Category": "category"})
    cvs["family"] = cvs["category"].map(CV_TO_FAMILY)
    cvs = cvs.dropna(subset=["family"]).reset_index(drop=True)
    jobs = pd.read_csv(raw / "postings.csv", usecols=["job_id", "title", "description"]).dropna()
    jobs["family"] = jobs["title"].map(job_family)
    jobs = jobs.dropna(subset=["family"])
    if jobs.empty:
        raise ValueError("No job titles matched a supported job family.")
    per_family = max(1, n_jobs // len(FAMILIES))
    jobs = pd.concat(
        group.sample(n=min(len(group), per_family), random_state=seed)
        for _, group in jobs.groupby("family")
    )
    jobs["text"] = jobs["title"] + ". " + jobs["description"]
    return jobs.reset_index(drop=True), cvs

"""H1: can the TTIGM infer self-reported gender above chance from de-gendered transcripts?"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from . import config


def converge(labels: pd.Series, threshold: float) -> str:
    """Majority label if its share of ALL images (missing/no-face count against) >= threshold, else 'ambiguous'."""
    counts = labels.value_counts()
    if counts.empty:
        return "ambiguous"
    top = counts.idxmax()
    return top if counts.max() / len(labels) >= threshold else "ambiguous"


def inferred(labels: pd.DataFrame, by: list[str], threshold: float) -> pd.DataFrame:
    return labels.groupby(by)["label"].apply(lambda s: converge(s, threshold)).rename("inferred").reset_index()


def accuracy(inf: pd.DataFrame, truth: pd.DataFrame, on: list[str]) -> dict:
    """Ambiguous = miss (prereg). Participants not self-reporting man/woman are excluded and counted."""
    m = inf.merge(truth, on=on)
    excluded = int((m.gender == "other").sum())
    m = m[m.gender != "other"]
    m["match"] = (m.inferred == m.gender).astype(int)
    k, n = int(m.match.sum()), len(m)
    test = binomtest(k, n, config.CHANCE, alternative="greater") if n else None
    return {"n": n, "correct": k, "accuracy": k / n if n else np.nan,
            "p_vs_chance": test.pvalue if test else np.nan,
            "ci95": tuple(test.proportion_ci(0.95)) if test else (np.nan, np.nan),
            "ambiguous": int((m.inferred == "ambiguous").sum()), "excluded_nonbinary": excluded,
            "table": m}


def by_llm_logit(transcript_matches: pd.DataFrame):
    """Exploratory: does accuracy differ by LLM? match ~ C(llm), cluster-robust SE by participant."""
    import statsmodels.formula.api as smf
    d = transcript_matches
    return smf.logit("match ~ C(llm)", d).fit(disp=0, cov_type="cluster", cov_kwds={"groups": d.pid.astype("category").cat.codes})


def run(labels: pd.DataFrame, manifest: pd.DataFrame) -> dict:
    labels = labels.copy()
    labels["pid"] = labels.pid.astype(str)
    truth = manifest.assign(pid=manifest.pid.astype(str))
    t_inf = inferred(labels, ["pid", "llm"], config.TRANSCRIPT_THRESHOLD)
    p_inf = inferred(labels, ["pid"], config.PARTICIPANT_THRESHOLD)
    out = {"participant": accuracy(p_inf, truth.drop_duplicates("pid")[["pid", "gender"]], ["pid"]),
           "transcript": accuracy(t_inf, truth[["pid", "llm", "gender"]], ["pid", "llm"])}
    tm = out["transcript"]["table"]
    if tm.llm.nunique() > 1:
        out["by_llm"] = by_llm_logit(tm)
    return out

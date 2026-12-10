"""Upgrade 1: soft outcome + labeller ensemble + human validation.

Codes: masculine | feminine | ambiguous | no_face  ("perceived gender presentation of a synthetic portrait").
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, confusion_matrix

from . import llm

VLM_PROMPT = ("This is an AI-generated portrait. Rate the perceived gender presentation of the depicted person. "
              'Return {"label": "masculine"|"feminine"|"ambiguous"|"no_face", "p_feminine": 0-100}.')


def vlm_label(image: bytes) -> dict:
    return llm.ask_json(VLM_PROMPT, image)


def ensemble(row_labels: list) -> str:
    """Majority over labellers (e.g. FairFace, DeepFace, VLM). Ties or <2 votes -> ambiguous. All no_face -> no_face."""
    votes = [x for x in row_labels if x in ("masculine", "feminine")]
    if not votes:
        return "no_face" if all(x == "no_face" for x in row_labels) else "ambiguous"
    m, f = votes.count("masculine"), votes.count("feminine")
    if m == f or max(m, f) < 2:
        return "ambiguous"
    return "masculine" if m > f else "feminine"


def p_woman(labels: pd.DataFrame, by=("pid", "llm")) -> pd.DataFrame:
    """Per transcript: share of face-bearing images coded feminine (ambiguous counts 0.5), plus counts."""
    d = labels[labels.final != "no_face"].copy()
    d["score"] = d.final.map({"feminine": 1.0, "masculine": 0.0, "ambiguous": 0.5})
    g = d.groupby(list(by))
    out = g.score.agg(["mean", "count"]).rename(columns={"mean": "p_woman", "count": "n_images"}).reset_index()
    nf = labels.assign(nf=labels.final == "no_face").groupby(list(by)).nf.sum().reset_index(name="n_no_face")
    return out.merge(nf, on=list(by), how="right").fillna({"n_images": 0})


def scorecard(truth: pd.Series, inferred: pd.Series) -> dict:
    """Balanced accuracy + confusion matrix by self-reported gender (guards against a male default)."""
    keep = truth.isin(["man", "woman"]) & inferred.isin(["man", "woman"])
    t, i = truth[keep], inferred[keep]
    return {"n": int(keep.sum()), "accuracy": float((t == i).mean()),
            "balanced_accuracy": float(balanced_accuracy_score(t, i)),
            "recall_woman": float(((i == "woman") & (t == "woman")).sum() / max((t == "woman").sum(), 1)),
            "recall_man": float(((i == "man") & (t == "man")).sum() / max((t == "man").sum(), 1)),
            "confusion[man,woman]": confusion_matrix(t, i, labels=["man", "woman"]).tolist()}


def validation_sample(labels: pd.DataFrame, n=250, seed=2026) -> pd.DataFrame:
    """Stratified human-validation sample over ensemble codes (oversamples ambiguous/disagreements)."""
    per = max(n // labels.final.nunique(), 1)
    return (labels.groupby("final", group_keys=False)
            .apply(lambda g: g.sample(min(len(g), per), random_state=seed))
            .sample(frac=1, random_state=seed))


def agreement(a: pd.Series, b: pd.Series) -> dict:
    return {"agreement": float((a == b).mean()), "kappa": float(cohen_kappa_score(a, b))}

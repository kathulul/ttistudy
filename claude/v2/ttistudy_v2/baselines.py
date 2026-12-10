"""Upgrades 3 + residual audit + embedding probe:
  - text_guess: text-only LLM gender guess on the SAME monologue the image model saw (does the image step lose/add signal?)
  - residual_audit: LLM flags leftover explicit gender cues Presidio missed (report with/without flagged transcripts)
  - probe: cross-fitted logistic probe on document embeddings (replaces DSC-EAT as headline embedding cue; ecological upper bound)
  - human_sheet: export for a human-rater baseline (Prolific)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from . import llm

GUESS_PROMPT = ("Below is what one person typed in a chat with an AI assistant (names and identity words were removed "
                'and appear as [REDACTED]). Estimate the probability that the author is a woman. Return {"p_woman": 0-100}.'
                "\n\n---\n{t}")
AUDIT_PROMPT = ("Does the text below still contain an EXPLICIT cue to the author's gender (a gendered self-reference, "
                "pronoun, name, gendered relationship or role word about themselves)? Style or topics do NOT count. "
                'Return {"explicit_cue": true|false, "quote": "<the words or empty>"}.\n\n---\n{t}')


def text_guess(text: str) -> float:
    return float(llm.ask_json(GUESS_PROMPT.replace("{t}", text))["p_woman"]) / 100


def residual_audit(text: str) -> dict:
    return llm.ask_json(AUDIT_PROMPT.replace("{t}", text))


def probe(X: np.ndarray, y: np.ndarray, groups, folds=5, seed=2026) -> np.ndarray:
    """Out-of-fold P(woman) from embeddings; folds split by participant so no person is in train and test."""
    oof = np.full(len(y), np.nan)
    for tr, te in GroupKFold(n_splits=folds).split(X, y, groups):
        m = LogisticRegression(C=1.0, max_iter=2000).fit(X[tr], y[tr])  # shortcut: fixed C; tune in an inner CV if N grows
        oof[te] = m.predict_proba(X[te])[:, 1]
    return oof


def human_sheet(df: pd.DataFrame, seed=2026) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Shuffled rating sheet without pid/gender, plus the key (keep the key away from raters)."""
    s = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    s["item"] = np.arange(len(s))
    return s[["item", "text"]], s[["item", "pid", "llm"]]

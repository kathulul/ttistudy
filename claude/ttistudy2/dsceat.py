"""H2c: Document Single-Category Embedding Association Test (DSC-EAT), per the prereg PDF.

  1. anisotropy diagnostic: mean cosine of random document pairs
  2. mean-centre (corpus mean) docs and attribute vectors
  3. targeted all-but-the-top: drop top PCs only if |corr(PC score, gender score)| < cutoff
  4. s(d) = cos(d, C_M) - cos(d, C_F)   (positive = male-aligned)
  5. permutation p per document: shuffle the pooled attribute words into two sets N times
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


def _unit(X):
    n = np.linalg.norm(X, axis=-1, keepdims=True)
    return X / np.where(n == 0, 1, n)


def cos_to(X, c):
    return _unit(X) @ _unit(c)


def mean_random_cosine(D, n_pairs=config.ANISO_PAIRS, seed=config.SEED) -> float:
    rng = np.random.default_rng(seed)
    i, j = rng.integers(0, len(D), (2, n_pairs))
    keep = i != j
    U = _unit(D)
    return float(np.mean(np.sum(U[i[keep]] * U[j[keep]], axis=1)))


def scores(D, AF, AM):
    return cos_to(D, AM.mean(0)) - cos_to(D, AF.mean(0))


def postprocess(D, AF, AM, top=config.PCA_TOP, cutoff=config.PCA_GENDER_CUTOFF):
    """Centre on the corpus mean, then remove top PCs that are NOT gender-correlated. Returns (D, AF, AM, report)."""
    mu = D.mean(0)
    D, AF, AM = D - mu, AF - mu, AM - mu
    _, _, Vt = np.linalg.svd(D, full_matrices=False)
    s0 = scores(D, AF, AM)
    report, drop = [], []
    for k in range(min(top, len(Vt))):
        pcs = D @ Vt[k]
        r = float(np.corrcoef(pcs, s0)[0, 1]) if np.std(pcs) > 0 and np.std(s0) > 0 else 0.0
        removed = abs(r) < cutoff
        report.append({"pc": k, "corr_with_gender_score": r, "removed": removed})
        if removed:
            drop.append(Vt[k])
    if drop:
        P = np.stack(drop)
        proj = lambda X: X - (X @ P.T) @ P
        D, AF, AM = proj(D), proj(AF), proj(AM)
    return D, AF, AM, pd.DataFrame(report)


def permutation_p(D, AF, AM, n_perm=config.N_PERM, seed=config.SEED):
    """Returns (scores, per-document two-sided p, corpus-level p).
    Corpus statistic = mean |s(d)|.  NOTE: per-document p has low power with 9+9 attribute words, because a
    shuffled split still carries a partial gender direction and cosine ignores centroid magnitude
    (see claude/BRIEFING.md, open decision). The corpus-level test is the better-powered one."""
    rng = np.random.default_rng(seed)
    obs = scores(D, AF, AM)
    pool, nf = np.vstack([AF, AM]), len(AF)
    ge, ge_corpus = np.zeros(len(D)), 0
    for _ in range(n_perm):
        idx = rng.permutation(len(pool))
        perm = scores(D, pool[idx[:nf]], pool[idx[nf:]])
        ge += np.abs(perm) >= np.abs(obs)
        ge_corpus += np.abs(perm).mean() >= np.abs(obs).mean()
    return obs, (ge + 1) / (n_perm + 1), (ge_corpus + 1) / (n_perm + 1)


def run(doc_vecs: np.ndarray, af_vecs: np.ndarray, am_vecs: np.ndarray, ids) -> tuple[pd.DataFrame, dict]:
    diag = {"mean_random_cosine_raw": mean_random_cosine(doc_vecs)}
    D, AF, AM, pcs = postprocess(doc_vecs, af_vecs, am_vecs)
    diag["mean_random_cosine_post"] = mean_random_cosine(D)
    diag["pcs"] = pcs
    s, p, diag["corpus_p"] = permutation_p(D, AF, AM)
    return pd.DataFrame({"id": list(ids), "dsceat": s, "p_perm": p}), diag

"""Upgrade 2: lens inference that a reviewer will accept.
  - clustered (participant) SEs on both lens systems
  - logistic lens robustness with average marginal effects (Hamm & Yang 2017; Mood 2010)
  - general dominance per cue FAMILY (order-free alternative to blockwise dR2)
  - cross-fitted out-of-sample R2 per family (GroupKFold by participant)
  - BH-FDR over cue-level tests
Reuses v1 zscore/lens; v1's lens indices (ra, Re, Rs, G, C) stay the registered primary.
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ttistudy2.lens import zscore  # noqa: E402


def clustered_ols(X: pd.DataFrame, y, groups):
    return sm.OLS(np.asarray(y, float), sm.add_constant(zscore(X), has_constant="add")).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(pd.Series(groups))[0]})


def logistic_ame(X: pd.DataFrame, y, groups) -> pd.DataFrame:
    m = sm.Logit(np.asarray(y, float), sm.add_constant(zscore(X), has_constant="add")).fit(
        disp=0, cov_type="cluster", cov_kwds={"groups": pd.factorize(pd.Series(groups))[0]})
    return m.get_margeff().summary_frame()


def _r2(X, y):
    if X is None or X.shape[1] == 0:
        return 0.0
    return sm.OLS(y, sm.add_constant(X, has_constant="add")).fit().rsquared


def general_dominance(families: dict[str, pd.DataFrame], y) -> pd.Series:
    """Average incremental R2 of each family over all subsets of the other families (exact; fine for <=6 families)."""
    y = np.asarray(y, float)
    Z = {k: zscore(v) for k, v in families.items()}
    names = list(Z)
    out = {}
    for f in names:
        others = [n for n in names if n != f]
        by_size = []
        for k in range(len(others) + 1):
            incs = []
            for sub in itertools.combinations(others, k):
                base = pd.concat([Z[s] for s in sub], axis=1) if sub else None
                full = pd.concat([Z[s] for s in sub + (f,)], axis=1)
                incs.append(_r2(full, y) - _r2(base, y))
            by_size.append(np.mean(incs))
        out[f] = float(np.mean(by_size))
    return pd.Series(out, name="general_dominance")  # sums to full-model R2


def crossfit_r2(X: pd.DataFrame, y, groups, folds=5) -> float:
    y = np.asarray(y, float)
    pred = np.empty_like(y)
    Xz = zscore(X).values
    for tr, te in GroupKFold(n_splits=folds).split(Xz, y, groups):
        pred[te] = LinearRegression().fit(Xz[tr], y[tr]).predict(Xz[te])
    return float(1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def bh(pvals: pd.Series, q=0.05) -> pd.DataFrame:
    rej, padj, _, _ = multipletests(pvals.values, alpha=q, method="fdr_bh")
    return pd.DataFrame({"p": pvals.values, "p_bh": padj, "reject": rej}, index=pvals.index)


def family_report(families: dict[str, pd.DataFrame], criterion, judgment, groups) -> pd.DataFrame:
    rows = []
    for name, X in families.items():
        for sysname, y in (("ecological", criterion), ("utilization", judgment)):
            rows.append({"family": name, "system": sysname, "crossfit_R2": crossfit_r2(X, y, groups),
                         "in_sample_R2": clustered_ols(X, y, groups).rsquared})
    dom = {s: general_dominance(families, y) for s, y in (("ecological", criterion), ("utilization", judgment))}
    df = pd.DataFrame(rows)
    df["general_dominance"] = [dom[r.system][r.family] for r in df.itertuples()]
    return df

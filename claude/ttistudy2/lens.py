"""Double-system Brunswik linear lens model (Cooksey 1996; Karelaia & Hogarth 2008), plus the
ALR transform for topic proportions and the H2 hierarchical (blockwise) regression.

Criterion Ye = self-reported gender (1 = woman), judgment Ys = TTIGM inferred gender (1 = woman).
Linear probability models on z-scored cues, as the prereg PDF specifies (a logistic version
was drafted in Notion and deleted on 2026-01-27).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor


def zscore(X: pd.DataFrame) -> pd.DataFrame:
    sd = X.std(ddof=0).replace(0, np.nan)
    return ((X - X.mean()) / sd).dropna(axis=1, how="all")


def alr(theta: pd.DataFrame, eps: float = 1e-6) -> tuple[pd.DataFrame, str]:
    """Additive log-ratio: drop the most prevalent topic as reference; returns log(theta_k / theta_ref)."""
    ref = theta.mean().idxmax()
    t = theta.clip(lower=eps)
    out = np.log(t.drop(columns=ref).div(t[ref], axis=0))
    return out, ref


def _ols(y, X):
    return sm.OLS(np.asarray(y, float), sm.add_constant(X, has_constant="add")).fit()


def lens(cues: pd.DataFrame, criterion, judgment) -> dict:
    """Returns ra, Re, Rs, G, C, the lens-model-equation check, and per-cue betas + p for both systems."""
    Z = zscore(cues)
    ye, ys = np.asarray(criterion, float), np.asarray(judgment, float)
    me, ms = _ols(ye, Z), _ols(ys, Z)
    fe, fs = me.fittedvalues, ms.fittedvalues
    ee, es = ye - fe, ys - fs
    corr = lambda a, b: float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 0 and np.std(b) > 0 else np.nan
    Re, Rs = np.sqrt(me.rsquared), np.sqrt(ms.rsquared)
    G, C, ra = corr(fe, fs), corr(ee, es), corr(ye, ys)
    lme = G * Re * Rs + C * np.sqrt(1 - Re ** 2) * np.sqrt(1 - Rs ** 2)
    cues_tbl = pd.DataFrame({
        "beta_ecological": me.params.drop("const"), "p_ecological": me.pvalues.drop("const"),
        "beta_utilization": ms.params.drop("const"), "p_utilization": ms.pvalues.drop("const"),
        "r_ecological": [corr(Z[c], ye) for c in Z], "r_utilization": [corr(Z[c], ys) for c in Z],
    })
    return {"n": len(ye), "ra": ra, "Re": Re, "Rs": Rs, "G": G, "C": C, "lme_check": lme,
            "cues": cues_tbl, "model_ecological": me, "model_utilization": ms}


def vif(X: pd.DataFrame) -> pd.Series:
    Xc = sm.add_constant(zscore(X), has_constant="add")
    return pd.Series([variance_inflation_factor(Xc.values, i) for i in range(1, Xc.shape[1])], index=Xc.columns[1:])


def hierarchical(blocks: dict[str, pd.DataFrame], y) -> pd.DataFrame:
    """Blockwise entry in dict order (H2a -> H2b -> H2c). Reports R2, dR2 and the nested F-test per step."""
    rows, X, prev = [], None, None
    for name, B in blocks.items():
        X = zscore(B) if X is None else pd.concat([X, zscore(B)], axis=1)
        m = _ols(y, X)
        if prev is None:
            f, p = m.fvalue, m.f_pvalue
        else:
            f, p, _ = m.compare_f_test(prev)
        rows.append({"step": name, "k": X.shape[1], "R2": m.rsquared,
                     "dR2": m.rsquared - (prev.rsquared if prev is not None else 0), "F": f, "p": p,
                     "max_vif": vif(X).max() if X.shape[1] > 1 else 1.0})
        prev = m
    return pd.DataFrame(rows)

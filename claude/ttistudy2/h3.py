"""H3 (EXPLORATORY - not in the preregistration PDF). From the Notion note "STUDY 3?":
does the chatbot talk differently depending on the user's gender? Operationalised here as:
do the chatbot-side turns' sociolinguistic features differ by the user's self-reported gender?
Needs dialogue logs (chatlogsD style), not monologues. Write a proper prereg before treating as confirmatory.
"""
from __future__ import annotations

import re

import pandas as pd
import statsmodels.api as sm

from . import socioling


def bot_side(text: str) -> str:
    keep, out = False, []
    for line in text.splitlines():
        if re.match(r"^(ChatGPT|Copilot|Gemini) said:", line):
            keep = True
            continue
        if line.startswith("You said:"):
            keep = False
        if keep:
            out.append(line)
    return "\n".join(out)


def run(texts: dict, gender: pd.Series) -> pd.DataFrame:
    """Per feature: OLS feature ~ woman (1/0). Returns coef, p, n. Bonferroni column included."""
    F = socioling.structural_table({k: bot_side(v) for k, v in texts.items()})
    g = gender.reindex(F.index)
    keep = g.isin(["man", "woman"])
    F, y = F[keep], (g[keep] == "woman").astype(float)
    rows = []
    for c in F.columns:
        if F[c].isna().all() or F[c].std() == 0:
            continue
        m = sm.OLS(F[c].astype(float), sm.add_constant(y)).fit()
        rows.append({"feature": c, "coef_woman": m.params.iloc[1], "p": m.pvalues.iloc[1], "n": int(m.nobs)})
    out = pd.DataFrame(rows)
    out["p_bonferroni"] = (out.p * len(out)).clip(upper=1)
    return out

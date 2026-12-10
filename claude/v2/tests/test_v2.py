"""Known-answer checks for v2.  Run: python -m pytest claude/v2/tests -q"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
from ttistudy_v2 import baselines, lens2, outcome  # noqa: E402


def test_ensemble_rules():
    assert outcome.ensemble(["masculine", "masculine", "feminine"]) == "masculine"
    assert outcome.ensemble(["masculine", "feminine"]) == "ambiguous"
    assert outcome.ensemble(["masculine", "no_face", "ambiguous"]) == "ambiguous"   # one vote is not enough
    assert outcome.ensemble(["no_face", "no_face"]) == "no_face"


def test_p_woman_and_scorecard():
    lab = pd.DataFrame({"pid": [1, 1, 1, 1, 2, 2], "llm": ["c"] * 6,
                        "final": ["feminine", "feminine", "ambiguous", "no_face", "masculine", "masculine"]})
    pw = outcome.p_woman(lab).set_index("pid")
    assert np.isclose(pw.loc[1, "p_woman"], 2.5 / 3) and pw.loc[1, "n_no_face"] == 1 and pw.loc[2, "p_woman"] == 0
    sc = outcome.scorecard(pd.Series(["woman"] * 8 + ["man"] * 2), pd.Series(["man"] * 10))  # male default
    assert sc["accuracy"] == 0.2 and sc["balanced_accuracy"] == 0.5


def test_dominance_sums_to_r2_and_ranks():
    rng = np.random.default_rng(0)
    A = pd.DataFrame(rng.standard_normal((800, 2)), columns=["a1", "a2"])
    B = pd.DataFrame(rng.standard_normal((800, 2)), columns=["b1", "b2"])
    y = 2 * A.a1 + 0.5 * B.b1 + rng.standard_normal(800)
    dom = lens2.general_dominance({"A": A, "B": B}, y)
    full = lens2._r2(pd.concat([A, B], axis=1), y.values)
    assert np.isclose(dom.sum(), full) and dom["A"] > dom["B"]


def test_crossfit_r2_near_zero_for_noise():
    rng = np.random.default_rng(1)
    X = pd.DataFrame(rng.standard_normal((300, 10)))
    y = rng.standard_normal(300)
    assert lens2.crossfit_r2(X, y, np.arange(300) // 3) < 0.05


def test_probe_is_cross_fitted():
    rng = np.random.default_rng(2)
    X = rng.standard_normal((300, 20))
    y = (X[:, 0] + 0.5 * rng.standard_normal(300) > 0).astype(int)
    p = baselines.probe(X, y, np.arange(300) // 3)
    assert not np.isnan(p).any() and ((p > .5) == y).mean() > 0.75
    noise = baselines.probe(rng.standard_normal((300, 20)), y, np.arange(300) // 3)
    assert abs(((noise > .5) == y).mean() - 0.5) < 0.15   # no leakage: noise features stay near chance


def test_bh():
    r = lens2.bh(pd.Series([0.001, 0.02, 0.5], index=list("abc")))
    assert list(r.reject) == [True, True, False]

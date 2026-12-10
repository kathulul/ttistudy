"""Self-checks on synthetic data with known answers.  Run: python -m pytest claude/tests -q"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ttistudy2 import dsceat, h1, images, lens  # noqa: E402
from ttistudy2.data import monologue, norm_gender  # noqa: E402


def test_converge_rules():
    s = lambda *x: pd.Series(list(x))
    assert h1.converge(s("man", "man", "man", "woman"), 3 / 4) == "man"
    assert h1.converge(s("man", "man", "woman", "woman"), 3 / 4) == "ambiguous"
    assert h1.converge(s("man", "man", "man", None), 3 / 4) == "man"          # no-face counts against...
    assert h1.converge(s("man", "man", None, None), 3 / 4) == "ambiguous"     # ...so 2/4 fails
    assert h1.converge(s(*["woman"] * 9 + ["man"] * 3), 9 / 12) == "woman"
    assert h1.converge(s(*["woman"] * 8 + ["man"] * 4), 9 / 12) == "ambiguous"


def test_accuracy_excludes_other_and_counts_ambiguous_as_miss():
    inf = pd.DataFrame({"pid": ["1", "2", "3", "4"], "inferred": ["man", "ambiguous", "woman", "man"]})
    truth = pd.DataFrame({"pid": ["1", "2", "3", "4"], "gender": ["man", "woman", "woman", "other"]})
    r = h1.accuracy(inf, truth, ["pid"])
    assert (r["n"], r["correct"], r["ambiguous"], r["excluded_nonbinary"]) == (3, 2, 1, 1)


def test_lens_recovers_known_structure():
    rng = np.random.default_rng(0)
    n = 2000
    X = pd.DataFrame(rng.standard_normal((n, 3)), columns=["a", "b", "c"])
    ye = (X.a + rng.standard_normal(n) > 0).astype(int)        # environment uses a
    ys = (X.a + X.b + rng.standard_normal(n) > 0).astype(int)  # judge uses a and b
    L = lens.lens(X, ye, ys)
    c = L["cues"]
    assert c.loc["a", "p_ecological"] < 1e-6 and c.loc["b", "p_ecological"] > 0.01
    assert c.loc["b", "p_utilization"] < 1e-6 and c.loc["c", "p_utilization"] > 0.01
    assert abs(L["lme_check"] - L["ra"]) < 1e-6        # lens model equation is an identity


def test_alr_drops_most_prevalent():
    theta = pd.DataFrame({"t0": [.2, .3], "t1": [.7, .6], "t2": [.1, .1]})
    X, ref = lens.alr(theta)
    assert ref == "t1" and list(X.columns) == ["t0", "t2"]
    assert np.isclose(X.iloc[0, 0], np.log(.2 / .7))


def test_hierarchical_dr2_positive_for_informative_block():
    rng = np.random.default_rng(1)
    A, B = pd.DataFrame(rng.standard_normal((500, 2))), pd.DataFrame(rng.standard_normal((500, 2)), columns=[5, 6])
    y = B[5] + 0.1 * rng.standard_normal(500)
    h = lens.hierarchical({"A": A, "B": B}, y)
    assert h.loc[1, "dR2"] > 0.9 and h.loc[1, "p"] < 1e-10


def test_dsceat_sign_and_permutation():
    rng = np.random.default_rng(2)
    g = rng.standard_normal(32)
    AM = g + 0.1 * rng.standard_normal((9, 32))
    AF = -g + 0.1 * rng.standard_normal((9, 32))
    D = np.vstack([g + rng.standard_normal((20, 32)), -g + rng.standard_normal((20, 32))])
    s, p, corpus_p = dsceat.permutation_p(D, AF, AM, n_perm=200)
    assert (s[:20] > 0).mean() > 0.9 and (s[20:] < 0).mean() > 0.9
    assert corpus_p < 0.05            # corpus-level test detects the planted signal
    assert np.median(p) > 0.05        # documents the known low power of per-doc p (see BRIEFING)
    Dp, AFp, AMp, rep = dsceat.postprocess(D, AF, AM, top=5)
    assert not rep.loc[rep.corr_with_gender_score.abs() > 0.5, "removed"].any()   # gender PC kept


def test_prompt_order_and_text_helpers():
    assert images.build_prompt("LOG", "MB").endswith("LOG")
    assert images.build_prompt("LOG", "MA").startswith("LOG")
    assert monologue("You said: hi\nChatGPT said: hello\nYou said: bye") == "You said: hi\nYou said: bye"
    assert [norm_gender(x) for x in ["Male", "2.0", "Non-binary / third gender"]] == ["man", "woman", "other"]

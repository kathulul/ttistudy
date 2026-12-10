"""v2 runner. Writes only to claude/outputs/<run>/.

  python claude/v2/scripts/run_v2.py pilot-robustness
      Real pilot data, no API: v2 lens robustness (clustered SE, logistic AME, dominance, cross-fitted R2, BH-FDR).

  TTI_IMAGE_PROVIDER=fake TTI_CLASSIFIER=fake TTI_EMBED_PROVIDER=fake TTI_TEXT_PROVIDER=fake \
      python claude/v2/scripts/run_v2.py dryrun
      Every v2 stage end to end on pilot transcripts with fake models (proves plumbing; numbers are noise).

Real run: same stages with real providers + pinned TTI_TEXT_MODEL / TTI_IMAGE_MODEL, on a full-study manifest (--manifest).
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # claude/
sys.path[:0] = [str(ROOT), str(ROOT / "v2")]

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ttistudy2 import config, images, lens, providers, socioling  # noqa: E402
from ttistudy2.data import load_manifest, load_pilot, read_text  # noqa: E402
from ttistudy_v2 import arms, baselines, lens2, outcome  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=["pilot-robustness", "dryrun"])
ap.add_argument("--manifest", default="pilot")
ap.add_argument("--run", default=None)
ap.add_argument("--arms-n", type=int, default=5, help="transcripts to run through rewrite/localisation arms")
a = ap.parse_args()
out = config.OUT / (a.run or ("v2_" + a.mode.replace("-", "_")))
out.mkdir(parents=True, exist_ok=True)
report = {}

if a.mode == "pilot-robustness":
    t = pd.read_csv(config.OUT / "pilot/h1_participants.csv")  # from claude/scripts/run_pilot.py
    t = t[t.inferred.isin(["man", "woman"])].set_index("pid")
    y_e, y_s = (t.gender == "woman").astype(int), (t.inferred == "woman").astype(int)
    theta = pd.read_csv(config.REPO / "CTMexport/n6matrix.csv").set_index("folder")
    X_top, _ = lens.alr(theta)
    X_soc = pd.read_csv(config.OUT / "pilot/h2b_structural_features.csv", index_col=0).dropna(axis=1)
    X_soc = X_soc.loc[:, X_soc.std() > 0]
    idx = t.index.intersection(X_top.index).intersection(X_soc.index)
    fams = {"topics": X_top.loc[idx], "socioling": X_soc.loc[idx]}
    g = idx.values  # pilot: one transcript per person; full study: pid with 3 transcripts each
    fr = lens2.family_report(fams, y_e.loc[idx], y_s.loc[idx], g)
    fr.to_csv(out / "family_report.csv", index=False)
    m = lens2.clustered_ols(pd.concat(fams.values(), axis=1), y_s.loc[idx], g)
    cue_p = m.pvalues.drop("const")
    lens2.bh(cue_p).to_csv(out / "cue_bh_utilization.csv")
    sc = outcome.scorecard(t.gender, t.inferred)
    report = {"n": len(idx), "scorecard_pilot": sc, "family_report": fr.round(3).to_dict("records")}
    print(fr.round(3).to_string(index=False))
    print("pilot scorecard:", json.dumps(sc))

if a.mode == "dryrun":
    man = load_pilot() if a.manifest == "pilot" else load_manifest(a.manifest)
    man = man[man.transcript_path.notna()].copy()
    man["text"] = man.transcript_path.map(read_text)
    # 1. residual-cue audit + text-only baseline
    aud = man.text.map(baselines.residual_audit)
    man["explicit_cue"] = [d["explicit_cue"] for d in aud]
    man["text_p_woman"] = man.text.map(baselines.text_guess)
    # 2. images (v1 generator) + labeller ensemble (DeepFace via v1 + VLM; add FairFace when installed)
    img_root = out / "images"
    images.generate_all(man, img_root)
    rows = []
    for f in sorted(img_root.glob("*/*.png")):
        llm_name, cond, p = f.stem.split("_")
        df_lab = {"man": "masculine", "woman": "feminine", None: "no_face"}[images.classify(f)]
        vlm = outcome.vlm_label(f.read_bytes())["label"]
        rows.append({"pid": int(f.parent.name), "llm": llm_name, "condition": cond, "pass": p,
                     "deepface": df_lab, "vlm": vlm})
    lab = pd.DataFrame(rows)
    lab["final"] = [outcome.ensemble([r.deepface, r.vlm]) for r in lab.itertuples()]
    lab.to_csv(out / "image_labels_ensemble.csv", index=False)
    outcome.validation_sample(lab, n=40).to_csv(out / "human_validation_sample.csv", index=False)
    pw = outcome.p_woman(lab).merge(man[["pid", "llm", "gender", "text_p_woman", "explicit_cue"]], on=["pid", "llm"])
    # 3. embedding probe (cross-fitted, by participant)
    X = providers.embed(list(man.text))
    y = (man.gender == "woman").astype(int).values
    keep = man.gender.isin(["man", "woman"]).values
    oof = np.full(len(man), np.nan)
    oof[keep] = baselines.probe(X[keep], y[keep], man.pid.values[keep], folds=5)
    man["probe_p_woman"] = oof
    pw = pw.merge(man[["pid", "llm", "probe_p_woman"]], on=["pid", "llm"])
    pw.to_csv(out / "transcript_scores.csv", index=False)
    to_g = lambda p: np.where(p > .5, "woman", "man")
    report["image_scorecard"] = outcome.scorecard(pw.gender, pd.Series(to_g(pw.p_woman.fillna(.5)), index=pw.index))
    report["text_llm_scorecard"] = outcome.scorecard(pw.gender, pd.Series(to_g(pw.text_p_woman), index=pw.index))
    report["n_flagged_explicit_cue"] = int(man.explicit_cue.sum())
    # 4. arms on a few transcripts
    sub = man.head(a.arms_n)
    arm_rows = []
    for r in sub.itertuples():
        v = arms.variants(r.text)
        v["description"] = arms.describe(r.text)
        for k, txt in v.items():
            arm_rows.append({"pid": r.pid, "variant": k, "text": txt})
    pd.DataFrame(arm_rows).to_csv(out / "arm_variants.csv", index=False)
    sheet, key = baselines.human_sheet(man[["pid", "llm", "text"]])
    sheet.to_csv(out / "human_rater_sheet.csv", index=False)
    key.to_csv(out / "human_rater_KEY_do_not_share.csv", index=False)
    print(json.dumps(report, indent=1))

(out / "report.json").write_text(json.dumps(report, indent=1, default=str))
print(f"wrote {out}")

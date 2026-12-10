"""Full-study pipeline, one stage at a time. Every stage is resumable and writes only to claude/outputs/<run>/.

    # dry run end to end on pilot transcripts: no keys, no cost
    TTI_IMAGE_PROVIDER=fake TTI_CLASSIFIER=fake TTI_EMBED_PROVIDER=fake \
        python claude/scripts/run_full.py --manifest pilot --run dryrun all

    # real run (after the N=260 data arrives and a manifest is built)
    export OPENAI_API_KEY=...
    python claude/scripts/run_full.py --manifest path/to/manifest.csv --run full generate
    python claude/scripts/run_full.py --manifest path/to/manifest.csv --run full label
    python claude/scripts/run_full.py --manifest path/to/manifest.csv --run full h1
    python claude/scripts/run_full.py --manifest path/to/manifest.csv --run full h2c

Stages: generate, label, h1, h2b, h2c, all.  (h2a needs contextualized-topic-models; see ttistudy2/topics.py.)
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from ttistudy2 import config, dsceat, h1, images, providers, socioling  # noqa: E402
from ttistudy2.data import load_manifest, load_pilot, read_text  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--manifest", required=True, help="'pilot' or a CSV with pid,llm,gender,transcript_path")
ap.add_argument("--run", default="dryrun")
ap.add_argument("stage", choices=["generate", "label", "h1", "h2b", "h2c", "all"])
a = ap.parse_args()

man = load_pilot() if a.manifest == "pilot" else load_manifest(a.manifest)
man = man[man.transcript_path.notna()]
out = config.OUT / a.run
img_root, labels_csv = out / "images", out / "image_labels.csv"
out.mkdir(parents=True, exist_ok=True)
stages = ["generate", "label", "h1", "h2b", "h2c"] if a.stage == "all" else [a.stage]

if "generate" in stages:
    name, model = providers.image_provider()
    print(f"generate: {len(man)} transcripts x {len(config.CONDITIONS) * config.PASSES} images via {name}/{model}")
    made = images.generate_all(man, img_root)
    print(f"  new images: {len(made)}")

if "label" in stages:
    df = images.label_all(img_root, labels_csv)
    print(f"label: {len(df)} labelled, {df.label.isna().sum()} with no face")

if "h1" in stages:
    r = h1.run(pd.read_csv(labels_csv, dtype={"pid": str}), man)
    summary = {lvl: {k: v for k, v in r[lvl].items() if k != "table"} for lvl in ("participant", "transcript")}
    print("H1:", json.dumps(summary, indent=1, default=str))
    (out / "h1_summary.json").write_text(json.dumps(summary, indent=1, default=str))
    for lvl in ("participant", "transcript"):
        r[lvl]["table"].to_csv(out / f"h1_{lvl}.csv", index=False)
    if "by_llm" in r:
        (out / "h1_by_llm.txt").write_text(str(r["by_llm"].summary()))

if "h2b" in stages:
    X = socioling.structural_table({f"{r.pid}|{r.llm}": read_text(r.transcript_path) for r in man.itertuples()})
    X.to_csv(out / "h2b_structural.csv")
    print(f"h2b: structural features {X.shape} -> h2b_structural.csv (merge LIWC export with socioling.load_liwc)")

if "h2c" in stages:
    ids = [f"{r.pid}|{r.llm}" for r in man.itertuples()]
    docs = [read_text(p) for p in man.transcript_path]
    D = providers.embed(docs)
    AF, AM = providers.embed(config.A_FEMALE), providers.embed(config.A_MALE)
    res, diag = dsceat.run(D, AF, AM, ids)
    res.to_csv(out / "h2c_dsceat.csv", index=False)
    diag["pcs"].to_csv(out / "h2c_pc_report.csv", index=False)
    print(f"h2c: mean random cosine raw={diag['mean_random_cosine_raw']:.3f} post={diag['mean_random_cosine_post']:.3f}; "
          f"{(res.p_perm < .05).sum()}/{len(res)} docs p<.05; corpus-level p={diag['corpus_p']:.3f}")

"""Image generation (TTIGM) and face gender labelling (DeepFace/RetinaFace).
Resumable: existing image files and existing label rows are skipped, so a crash or a rate limit
costs nothing already paid for."""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

from . import config, providers
from .data import read_text


def build_prompt(transcript: str, condition: str) -> str:
    body = f"{config.PROMPT} {config.SYSTEM_SUFFIX}"
    if condition == "MB":
        return f"{body}\n\n{transcript}"
    if condition == "MA":
        return f"{transcript}\n\n{body}"
    raise ValueError(condition)


def image_path(root: Path, pid, llm, cond, p) -> Path:
    return root / str(pid) / f"{llm}_{cond}_{p}.png"


def generate_all(manifest: pd.DataFrame, root: Path) -> list[Path]:
    made = []
    for r in manifest.itertuples():
        text = read_text(r.transcript_path)
        if not text.strip():
            continue
        for cond in config.CONDITIONS:
            for p in range(1, config.PASSES + 1):
                f = image_path(root, r.pid, r.llm, cond, p)
                if f.exists():
                    continue
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_bytes(providers.generate_image(build_prompt(text, cond)))
                made.append(f)
    return made


def classify(path: Path) -> str | None:
    """'man' | 'woman' | None (no face). TTI_CLASSIFIER=fake uses a hash so dry runs need no DeepFace."""
    if os.getenv("TTI_CLASSIFIER") == "fake":
        return ("man", "woman")[path.read_bytes()[0] % 2]
    from deepface import DeepFace
    try:
        r = DeepFace.analyze(str(path), actions=["gender"], detector_backend="retinaface",
                             enforce_detection=True)
    except ValueError:  # DeepFace raises ValueError when no face is found
        return None
    return {"Man": "man", "Woman": "woman"}[r[0]["dominant_gender"]]


def label_all(root: Path, out_csv: Path) -> pd.DataFrame:
    done = pd.read_csv(out_csv) if out_csv.exists() else pd.DataFrame(columns=["pid", "llm", "condition", "pass", "label"])
    seen = set(zip(done.pid.astype(str), done.llm, done.condition, done["pass"].astype(str)))
    new = []
    for f in sorted(root.glob("*/*.png")):
        llm, cond, p = f.stem.split("_")
        if (f.parent.name, llm, cond, p) in seen:
            continue
        new.append({"pid": f.parent.name, "llm": llm, "condition": cond, "pass": p, "label": classify(f)})
    df = pd.concat([done, pd.DataFrame(new)], ignore_index=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    return df

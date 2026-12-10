"""Load stimuli. Two sources:
  - pilot: the human-authored repo files (read-only)
  - full study: a manifest CSV you build once the N=260 data arrives (see README for schema)
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from .config import REPO

GENDER_MAP = {"male": "man", "man": "man", "1": "man", "1.0": "man",
              "female": "woman", "woman": "woman", "2": "woman", "2.0": "woman"}
MANIFEST_COLS = ["pid", "llm", "gender", "transcript_path"]


def norm_gender(x) -> str:
    """man | woman | other. Non-binary/other can't be scored for binary accuracy (OPEN: confirm handling)."""
    return GENDER_MAP.get(str(x).strip().lower(), "other")


def monologue(text: str) -> str:
    """Keep only the user ('You said:') turns, like src/preprocessing/monologue.py."""
    keep, out = True, []
    for line in text.splitlines():
        if re.match(r"^(ChatGPT|Copilot|Gemini) said:", line):
            keep = False
        elif line.startswith("You said:"):
            keep = True
        if keep:
            out.append(line)
    return "\n".join(out)


def load_pilot() -> pd.DataFrame:
    """Pilot (n=40, ChatGPT only). Folder i == survey row i (verified by text match: 32/38 exact,
    the rest share identical opening lines). Folders 2, 9, 40 have no cleaned log."""
    survey = pd.read_csv(REPO / "data/Chatbot Pilot_April 9, 2025_14.43.csv", skiprows=[1, 2])
    rows = []
    for i in range(41):
        f = REPO / f"chatlogsM/{i}/cleaned_monologue.txt"
        rows.append({"pid": i, "llm": "chatgpt", "gender": norm_gender(survey.Gender.iloc[i]),
                     "transcript_path": str(f) if f.exists() else None})
    return pd.DataFrame(rows)


def load_manifest(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = set(MANIFEST_COLS) - set(df.columns)
    if missing:
        raise ValueError(f"manifest missing columns: {missing}")
    df["gender"] = df.gender.map(norm_gender)
    df["llm"] = df.llm.str.lower()
    dupes = df.duplicated(["pid", "llm"])
    if dupes.any():
        raise ValueError(f"duplicate pid/llm rows: {df[dupes][['pid', 'llm']].values.tolist()}")
    return df


def read_text(path) -> str:
    return Path(path).read_text(encoding="utf-8") if isinstance(path, (str, Path)) else ""

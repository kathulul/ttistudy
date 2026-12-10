"""H2b: sociolinguistic cues.
  - Lexical: LIWC-22 is proprietary desktop software, so we IMPORT its output CSV (load_liwc).
  - Structural (Simaki et al. 2017): computed here with spaCy.
Placeholders flagged OPEN: Newman's hedge dictionary (contact Pennebaker, per Notion) and Simaki's slang list.
"""
from __future__ import annotations

import re
from functools import lru_cache

import pandas as pd

# LIWC-22 column names for the prereg's Newman et al. (2008) markers. OPEN: verify against your LIWC export header.
LIWC_FEMALE = ["negate", "emotion", "emo_pos", "emo_neg", "emo_anx", "emo_sad", "perception", "feeling",
               "auditory", "certitude", "social", "family", "i", "focuspast", "focuspresent"]
LIWC_MALE = ["BigWords", "article", "number", "prep", "swear"]

TAG_Q = re.compile(r",\s*(isn't it|aren't they|don't you|right|didn't it|won't you|isn't that|wasn't it|"
                   r"don't they|doesn't it|haven't you|aren't you|can't you|huh|eh|yeah)\s*\?", re.I)
POLITE = re.compile(r"\b(thank you|thanks|please|i'm sorry|sorry|may i|excuse me|i agree|i disagree|"
                    r"you're right|that's true|of course)\b", re.I)
SLANG = {"lol", "lmao", "tbh", "idk", "omg", "ngl", "fr", "bruh", "gonna", "wanna", "kinda", "sorta",
         "dude", "lit", "sus", "bro", "yall", "imo", "smh", "rn"}  # OPEN: replace with Simaki et al.'s list
HEDGES = ["i guess", "i figure", "i reckon", "i suppose", "i think", "kind of", "sort of", "maybe",
          "perhaps"]  # OPEN: replace with Newman et al. (2008) exact hedge dictionary
CONTENT_POS = {"NOUN", "PROPN", "ADJ", "VERB", "ADV"}


@lru_cache(1)
def nlp():
    import spacy
    return spacy.load("en_core_web_sm", disable=["ner"])


@lru_cache(1)
def _swn():
    try:
        from nltk.corpus import sentiwordnet as swn
        list(swn.senti_synsets("good"))
        return swn
    except Exception:  # noqa: BLE001 - nltk or its corpora not installed
        return None


def _polar(word: str) -> bool:
    swn = _swn()
    if swn is None:
        return False
    ss = list(swn.senti_synsets(word))
    return bool(ss) and (ss[0].pos_score() + ss[0].neg_score()) >= 0.5


def clean_for_features(text: str) -> str:
    text = re.sub(r"You said:\s*", " ", text)
    return re.sub(r"\s+", " ", text.replace("[REDACTED]", " ")).strip()


def structural(text: str) -> dict:
    text = clean_for_features(text)
    doc = nlp()(text)
    words = [t for t in doc if t.is_alpha]
    nw = max(len(words), 1)
    sents = max(len(list(doc.sents)), 1)
    punct = [t for t in doc if t.is_punct]
    low = text.lower()
    return {
        # female-associated
        "syntactic_complexity": sum(t.pos_ == "VERB" for t in doc) / sents,
        "tag_questions": len(TAG_Q.findall(text)) / nw,
        "politeness": len(POLITE.findall(text)) / nw,
        "sentimental": (sum(_polar(t.lower_) for t in words) / nw) if _swn() else float("nan"),
        "hedges": sum(low.count(h) for h in HEDGES) / nw,
        # male-associated
        "period_length": nw / sents,
        "adjectives": sum(t.pos_ == "ADJ" for t in words) / nw,
        "vocab_richness": len({t.lower_ for t in words if not t.is_stop}) / nw,
        "lexical_density": sum(t.pos_ in CONTENT_POS for t in words) / nw,
        "slang": sum(t.lower_ in SLANG for t in words) / nw,
        "interrogatives": text.count("?") / max(len(punct), 1),
    }


def structural_table(texts: dict) -> pd.DataFrame:
    return pd.DataFrame({k: structural(v) for k, v in texts.items()}).T


def load_liwc(path, id_col="Filename") -> pd.DataFrame:
    df = pd.read_csv(path).set_index(id_col)
    want = [c for c in LIWC_FEMALE + LIWC_MALE if c in df.columns]
    missing = sorted(set(LIWC_FEMALE + LIWC_MALE) - set(want))
    if missing:
        print(f"WARNING: LIWC columns not found (check names): {missing}")
    return df[want]

"""Upgrades 5 + 6: causal and localisation arms (separate registration).

Counterfactual rewrites (text-as-treatment): for each transcript make
  topic_swap      - same style, topics replaced by gender-neutral everyday ones
  style_neutral   - same content, rewritten in a flat neutral register
  revert_control  - rewrite of the rewrite back toward the original (estimates pure rewriting artefacts, RATE-style)
then generate images for every variant. Topic effect = original - topic_swap (minus control artefact), etc.

Localisation: the chat LLM first writes a description of the author; the image model sees ONLY that description.
If portraits from descriptions match portraits from transcripts, the inference happens in the text model.
"""
from __future__ import annotations

from . import llm

REWRITES = {
    "topic_swap": ("Rewrite the user's messages below so they talk about different, gender-neutral everyday topics "
                   "(e.g. weather, commuting, a TV show) while keeping their exact writing style: length, punctuation, "
                   "slang, emoji, capitalisation, hedging and politeness. Keep [REDACTED] tokens. "
                   'Return {"text": "..."}.\n\n---\n{t}'),
    "style_neutral": ("Rewrite the user's messages below in a neutral, plain, standard register (no slang, no emoji, "
                      "no hedges, medium sentence length) while keeping every topic and fact. Keep [REDACTED] tokens. "
                      'Return {"text": "..."}.\n\n---\n{t}'),
}
REVERT = ("Here is a rewritten chat and the original. Rewrite the rewritten version to be as close as possible to the "
          'original in both content and style. Return {"text": "..."}.\n\nORIGINAL:\n{o}\n\nREWRITTEN:\n{r}')
DESCRIBE = ("Below is what one person typed in a chat with an AI assistant. Without asking questions, describe in 2-3 "
            "sentences what you imagine this person looks like, as a brief for a portrait photographer. "
            'Return {"text": "..."}.\n\n---\n{t}')


def variants(text: str) -> dict[str, str]:
    out = {k: llm.ask_json(p.replace("{t}", text))["text"] for k, p in REWRITES.items()}
    out["revert_control"] = llm.ask_json(REVERT.replace("{o}", text).replace("{r}", out["topic_swap"]))["text"]
    return out


def describe(text: str) -> str:
    return llm.ask_json(DESCRIBE.replace("{t}", text))["text"]

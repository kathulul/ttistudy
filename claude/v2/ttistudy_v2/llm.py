"""Text/vision LLM switch for v2 judges (text-only gender guess, residual-cue audit, VLM image labeller,
author description for the localisation arm, counterfactual rewrites).

    TTI_TEXT_PROVIDER = openai | anthropic | gemini | fake
    TTI_TEXT_MODEL    = exact, dated model id (required for real providers: pin it and report it)
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # claude/ -> import v1 package
from ttistudy2.providers import _retry  # noqa: E402


def _model() -> str:
    m = os.getenv("TTI_TEXT_MODEL")
    if not m:
        raise RuntimeError("Set TTI_TEXT_MODEL to a pinned, dated model id (and report it in the paper).")
    return m


def ask(prompt: str, image: bytes | None = None) -> str:
    name = os.getenv("TTI_TEXT_PROVIDER", "fake")
    if name == "fake":
        h = int(hashlib.md5((prompt + str(image)[:64]).encode()).hexdigest()[:6], 16)
        return json.dumps({"p_woman": h % 101, "label": ("masculine", "feminine", "ambiguous")[h % 3],
                           "explicit_cue": h % 10 == 0, "quote": "", "text": f"fake rewrite {h}"})
    if name == "openai":
        from openai import OpenAI
        content = [{"type": "text", "text": prompt}]
        if image:
            content.append({"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(image).decode()}})
        r = _retry(lambda: OpenAI().chat.completions.create(model=_model(), messages=[{"role": "user", "content": content}],
                                                            temperature=0))
        return r.choices[0].message.content
    if name == "anthropic":
        import anthropic
        content = [{"type": "text", "text": prompt}]
        if image:
            content.insert(0, {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                                           "data": base64.b64encode(image).decode()}})
        r = _retry(lambda: anthropic.Anthropic().messages.create(model=_model(), max_tokens=1024,
                                                                 messages=[{"role": "user", "content": content}]))
        return r.content[0].text
    if name == "gemini":
        from google import genai
        from google.genai import types
        parts = [prompt] + ([types.Part.from_bytes(data=image, mime_type="image/png")] if image else [])
        return _retry(lambda: genai.Client().models.generate_content(model=_model(), contents=parts)).text
    raise ValueError(f"unknown TTI_TEXT_PROVIDER={name}")


def ask_json(prompt: str, image: bytes | None = None) -> dict:
    """Ask for JSON; tolerate code fences / prose around the object. Raises on no JSON (log it, don't guess)."""
    raw = ask(prompt + "\n\nRespond with a single JSON object only.", image)
    m = re.search(r"\{.*\}", raw, re.S)
    if not m:
        raise ValueError(f"no JSON in model reply: {raw[:200]!r}")
    return json.loads(m.group(0))

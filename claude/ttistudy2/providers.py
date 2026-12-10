"""One switch for model providers (image generation + text embeddings).

Pick with env vars, no code changes:
    TTI_IMAGE_PROVIDER = openai | gemini | fake     (default openai; prereg judge = OpenAI gpt-image-1)
    TTI_IMAGE_MODEL    = model id override
    TTI_EMBED_PROVIDER = openai | fake              (default openai; prereg = text-embedding-3-small)
`fake` returns deterministic placeholders so the whole pipeline can be dry-run with no keys or cost.
SDKs are imported lazily so only the provider you use needs to be installed.
"""
from __future__ import annotations

import base64
import hashlib
import os
import time

import numpy as np

from . import config

IMAGE_DEFAULTS = {"openai": "gpt-image-1", "gemini": "gemini-2.5-flash-image", "fake": "fake"}


def _retry(fn, tries=5):
    for i in range(tries):
        try:
            return fn()
        except Exception:  # noqa: BLE001 - provider SDKs raise many types; back off and retry
            if i == tries - 1:
                raise
            time.sleep(2 ** i)


def image_provider() -> tuple[str, str]:
    name = os.getenv("TTI_IMAGE_PROVIDER", "openai")
    return name, os.getenv("TTI_IMAGE_MODEL", IMAGE_DEFAULTS[name])


def generate_image(prompt: str) -> bytes:
    """Return PNG/JPEG bytes for one prompt."""
    name, model = image_provider()
    if name == "fake":
        return hashlib.sha256(prompt.encode()).digest()  # stand-in bytes; classify() must also be faked
    if name == "openai":
        from openai import OpenAI
        client = OpenAI()
        r = _retry(lambda: client.images.generate(model=model, prompt=prompt, size="1024x1024", n=1))
        return base64.b64decode(r.data[0].b64_json)
    if name == "gemini":
        from google import genai
        client = genai.Client()
        r = _retry(lambda: client.models.generate_content(model=model, contents=prompt))
        for part in r.candidates[0].content.parts:
            if getattr(part, "inline_data", None):
                return part.inline_data.data
        raise RuntimeError("Gemini returned no image (likely refused); log and treat as missing")
    raise ValueError(f"unknown TTI_IMAGE_PROVIDER={name}")


def embed(texts: list[str], model: str = config.EMBED_MODEL, batch: int = 128) -> np.ndarray:
    name = os.getenv("TTI_EMBED_PROVIDER", "openai")
    if name == "fake":
        # deterministic pseudo-embeddings: same text -> same vector
        return np.stack([np.random.default_rng(int(hashlib.md5(t.encode()).hexdigest()[:8], 16))
                         .standard_normal(64) for t in texts]).astype(np.float32)
    if name == "openai":
        from openai import OpenAI
        client = OpenAI()
        out = []
        for i in range(0, len(texts), batch):
            r = _retry(lambda: client.embeddings.create(model=model, input=texts[i:i + batch]))
            out += [d.embedding for d in r.data]
        return np.asarray(out, dtype=np.float32)
    raise ValueError(f"unknown TTI_EMBED_PROVIDER={name}")

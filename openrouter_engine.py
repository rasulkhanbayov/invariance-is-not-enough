#!/usr/bin/env python3
"""
openrouter_engine.py
=====================
OpenRouter-backed inference engine for the ChartQA real-figure pilot (E4 /
Appendix "Real-figure pilot" in main.tex), used to query closed frontier
models (GPT-4o, Claude Sonnet 4) that cannot run as local HF weights.

This is a drop-in alternate engine for rendequiv_infer.py's `_run_one` /
`build_engine` dispatch: same (raw_text, mean_logprob) return contract as
_HFEngine.generate_one, so run_inference() does not need to change to use it.

LABEL-FREE / GROUND-TRUTH DISCIPLINE (same as rendequiv_infer.py):
  This engine only ever sends (prompt, image) to the API and returns the raw
  completion. It never sees `answer` or `phi_answer`. That contract lives in
  rendequiv_infer.py's manifest loader, not here — this file has no way to
  violate it since it only receives a prompt string and an image path.

Auth: reads the API key from the OPENROUTER_API_KEY environment variable, or
from a file whose path is given via --api-key-file (a single line, the raw
key, no "KEY=" prefix -- matches the .env format found in this project).
Never hardcode the key in source, never print it, never log full request
headers.

Logprobs: OpenRouter's OpenAI-compatible /chat/completions endpoint supports
`logprobs`/`top_logprobs` only for SOME providers/models. If the response has
no logprob data, mean_logprob is None (same as _HFEngine when scores are
unavailable) rather than raising -- this must not crash a pilot run over a
provider quirk.

Usage (standalone smoke test, no manifest needed):
    export OPENROUTER_API_KEY=...   # or --api-key-file path
    python3 openrouter_engine.py --model openai/gpt-4o --image path/to/x.png \\
        --prompt "Look at the chart. What is the value of X? Answer: <number>"

Usage (as part of the pilot driver, see chartqa_pilot.py):
    from openrouter_engine import OpenRouterEngine
    engine = OpenRouterEngine(model_id="openai/gpt-4o")
    raw, lp = engine.generate_one(prompt, image_path, temperature=0.0)
"""

from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import os
import sys
import time
from typing import Optional, Tuple

import requests

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

# Model aliases -> OpenRouter model IDs, so callers can use the same short
# names the paper uses (main.tex Appendix "Real-figure pilot").
MODEL_ALIASES = {
    "gpt-4o": "openai/gpt-4o",
    "gpt4o": "openai/gpt-4o",
    "claude-sonnet-4": "anthropic/claude-sonnet-4",
    "claude-sonnet-4.5": "anthropic/claude-sonnet-4.5",
}

_MAX_RETRIES = 5
_RETRY_BASE_DELAY_S = 2.0


def resolve_model_id(name: str) -> str:
    return MODEL_ALIASES.get(name, name)


def load_api_key(api_key_file: Optional[str] = None) -> str:
    """Read the OpenRouter key from env var first, then from a file.

    The file is expected to contain the raw key on a single line with no
    KEY=value formatting (matches this project's .env, which is a bare
    73-character token with no '=' in it).
    """
    key = os.environ.get("OPENROUTER_API_KEY")
    if key:
        return key.strip()
    if api_key_file:
        with open(api_key_file, encoding="utf-8") as fh:
            content = fh.read().strip()
        # Defensive: if someone later reformats the file as KEY=value, handle it.
        if "=" in content and content.split("=", 1)[0].isupper():
            content = content.split("=", 1)[1].strip()
        if not content:
            raise RuntimeError(f"API key file {api_key_file} is empty")
        return content
    raise RuntimeError(
        "No OpenRouter API key found. Set OPENROUTER_API_KEY or pass --api-key-file."
    )


def _image_to_data_url(image_path: str) -> str:
    mime, _ = mimetypes.guess_type(image_path)
    mime = mime or "image/png"
    with open(image_path, "rb") as fh:
        b64 = base64.b64encode(fh.read()).decode("ascii")
    return f"data:{mime};base64,{b64}"


class OpenRouterEngine:
    """Chat-completions engine over OpenRouter, image + text in, text (+ logprob) out.

    Mirrors _HFEngine's generate_one(text, image_path, temperature, max_new_tokens)
    -> (raw_text, mean_logprob) contract from rendequiv_infer.py, so it can be
    dropped into the same dispatch without changing run_inference().
    """

    def __init__(self, model_id: str, api_key: Optional[str] = None,
                 api_key_file: Optional[str] = None,
                 site_url: Optional[str] = None, app_name: str = "rend-equiv-pilot",
                 timeout_s: float = 60.0):
        self.model_id = resolve_model_id(model_id)
        self.api_key = api_key or load_api_key(api_key_file)
        self.timeout_s = timeout_s
        self.headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        # OpenRouter-recommended optional attribution headers; harmless if unused.
        if site_url:
            self.headers["HTTP-Referer"] = site_url
        self.headers["X-Title"] = app_name
        print(f"[openrouter] engine ready: model={self.model_id}")

    def generate_one(self, text: str, image_path: str,
                     temperature: float = 0.0,
                     max_new_tokens: int = 64) -> Tuple[str, Optional[float]]:
        data_url = _image_to_data_url(image_path)

        def _build_payload(want_logprobs: bool) -> dict:
            payload = {
                "model": self.model_id,
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": text},
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                }],
                "max_tokens": max_new_tokens,
                "temperature": temperature,
            }
            # Ask for logprobs where supported; some providers/models (e.g.
            # reasoning models such as GPT-5.6 Terra) reject the request
            # outright with a 400 rather than silently ignoring the field, so
            # this is retried below with want_logprobs=False on that specific
            # failure rather than assumed safe to always send.
            if want_logprobs and temperature == 0.0:
                payload["logprobs"] = True
                payload["top_logprobs"] = 1
            return payload

        want_logprobs = True
        last_exc = None
        for attempt in range(_MAX_RETRIES):
            payload = _build_payload(want_logprobs)
            try:
                resp = requests.post(
                    OPENROUTER_URL, headers=self.headers,
                    data=json.dumps(payload), timeout=self.timeout_s,
                )
                if resp.status_code == 400 and want_logprobs and "logprob" in resp.text.lower():
                    print(f"[openrouter] {self.model_id} rejects logprobs "
                          f"(reasoning model?); retrying without them",
                          file=sys.stderr)
                    want_logprobs = False
                    continue  # retry immediately, does not count against backoff delay logic below
                if resp.status_code == 429 or resp.status_code >= 500:
                    raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
                resp.raise_for_status()
                obj = resp.json()
                if "error" in obj:
                    raise RuntimeError(f"API error: {obj['error']}")
                choice = obj["choices"][0]
                raw = choice["message"]["content"] or ""
                lp = self._extract_mean_logprob(choice)
                return raw, lp
            except Exception as exc:  # noqa: BLE001 - retry on anything transient
                last_exc = exc
                if attempt < _MAX_RETRIES - 1:
                    delay = _RETRY_BASE_DELAY_S * (2 ** attempt)
                    print(f"[openrouter] attempt {attempt+1} failed ({exc}); "
                          f"retrying in {delay:.0f}s", file=sys.stderr)
                    time.sleep(delay)
        raise RuntimeError(f"OpenRouter request failed after {_MAX_RETRIES} attempts: {last_exc}")

    @staticmethod
    def _extract_mean_logprob(choice: dict) -> Optional[float]:
        lp_obj = choice.get("logprobs")
        if not lp_obj:
            return None
        content = lp_obj.get("content")
        if not content:
            return None
        vals = [tok.get("logprob") for tok in content if tok.get("logprob") is not None]
        if not vals:
            return None
        return float(sum(vals) / len(vals))


def _run_one_openrouter(engine: OpenRouterEngine, prompt: str, img_path: str,
                        temperature: float = 0.0, max_new_tokens: int = 64
                        ) -> Tuple[str, Optional[float]]:
    """Same signature as rendequiv_infer.py's _run_one, for drop-in dispatch."""
    return engine.generate_one(prompt, img_path, temperature, max_new_tokens)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="OpenRouter engine smoke test")
    ap.add_argument("--model", required=True, help="e.g. gpt-4o, claude-sonnet-4, "
                    "or a raw OpenRouter model id like openai/gpt-4o")
    ap.add_argument("--image", required=True)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--api-key-file", default=None)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-new-tokens", type=int, default=64)
    args = ap.parse_args()

    engine = OpenRouterEngine(args.model, api_key_file=args.api_key_file)
    raw, lp = engine.generate_one(args.prompt, args.image, args.temperature,
                                   args.max_new_tokens)
    print("RAW RESPONSE:", repr(raw))
    print("MEAN LOGPROB:", lp)

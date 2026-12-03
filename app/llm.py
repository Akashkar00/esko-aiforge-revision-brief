"""Thin Gemini client with graceful degradation.

`call_structured` returns a validated pydantic object or None (never raises on
API/credential problems) so callers can fall back to deterministic logic.
Results are cached on disk so demos are deterministic and replayable offline.

Env:
  GEMINI_API_KEY      API key (GOOGLE_API_KEY also accepted)
  ESKO_LLM_MODEL      model id (default gemini-3.8-flash)
  ESKO_LLM_OFFLINE=1  never call the API, serve cache only
  ESKO_LLM_CACHE_DIR  cache directory (default <project root>/.cache/llm)
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Any

from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import BaseModel, ValidationError

log = logging.getLogger(__name__)

PROVIDER = "gemini"
DEFAULT_MODEL = "gemini-3.8-flash"

# effort -> Gemini thinking level (Gemini 3+; 2.x models use a token budget instead)
_THINKING = {"minimal": types.ThinkingLevel.MINIMAL, "low": types.ThinkingLevel.LOW,
             "medium": types.ThinkingLevel.MEDIUM, "high": types.ThinkingLevel.HIGH}
# finish reasons that mean "no usable answer"
_BAD_FINISH = {"MAX_TOKENS", "SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT",
               "SPII", "IMAGE_SAFETY", "LANGUAGE", "OTHER"}


def _model(model: str | None = None) -> str:
    return model or os.environ.get("ESKO_LLM_MODEL") or DEFAULT_MODEL


def _offline() -> bool:
    return os.environ.get("ESKO_LLM_OFFLINE", "").strip().lower() in ("1", "true", "yes")


def _api_key() -> str | None:
    return (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip() or None


def _cache_dir() -> Path:
    env = os.environ.get("ESKO_LLM_CACHE_DIR")
    return Path(env) if env else Path(__file__).resolve().parents[1] / ".cache" / "llm"


def _cache_path(model: str, system: str, user: Any, schema: type[BaseModel],
                extra: str, images: list[bytes] | None, effort: str = "medium",
                max_tokens: int = 16000) -> Path:
    h = hashlib.sha256()
    h.update(f"provider={PROVIDER};effort={effort};max_tokens={max_tokens}".encode())
    h.update(model.encode())
    h.update(b"\0" + system.encode())
    h.update(b"\0" + json.dumps(user, sort_keys=True, default=str).encode())
    h.update(b"\0" + json.dumps(schema.model_json_schema(), sort_keys=True).encode())
    h.update(b"\0" + extra.encode())
    for img in images or []:
        h.update(b"\0" + hashlib.sha256(img).digest())
    return _cache_dir() / f"{h.hexdigest()}.json"


def _make_client() -> genai.Client | None:
    """Client from GEMINI_API_KEY / GOOGLE_API_KEY, or None if no key is set."""
    key = _api_key()
    if not key:
        log.warning("No Gemini API key found (GEMINI_API_KEY); LLM disabled")
        return None
    try:
        return genai.Client(api_key=key)
    except Exception as e:
        log.warning("Gemini client unavailable: %s", type(e).__name__)
        return None


def llm_status() -> dict:
    """Cheap status for the UI badge: no API call."""
    model = _model()
    if _offline():
        return {"mode": "cache-only", "model": model, "provider": PROVIDER}
    mode = "live" if _api_key() else "unavailable"
    return {"mode": mode, "model": model, "provider": PROVIDER}


def _media_type(img: bytes) -> str:
    """Sniff the image media type from magic bytes (default PNG)."""
    if img[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if img[:6] in (b"GIF87a", b"GIF89a"):
        return "image/gif"
    if img[:4] == b"RIFF" and img[8:12] == b"WEBP":
        return "image/webp"
    return "image/png"


def _json_schema(output_model: type[BaseModel]) -> dict:
    """JSON schema for structured output, with additionalProperties=false on every object."""
    def strict(node):
        if isinstance(node, dict):
            if node.get("type") == "object" or "properties" in node:
                node["additionalProperties"] = False
            for v in node.values():
                strict(v)
        elif isinstance(node, list):
            for v in node:
                strict(v)
        return node

    return strict(output_model.model_json_schema())


def _build_contents(user: str | list, images: list[bytes] | None) -> list:
    parts: list = [types.Part.from_bytes(data=img, mime_type=_media_type(img)) for img in images or []]
    items = [user] if isinstance(user, str) else list(user)
    for it in items:
        text = it.get("text") if isinstance(it, dict) else str(it)
        if text:
            parts.append(types.Part.from_text(text=text))
    return parts


def _config(system: str, schema: dict, model: str, effort: str, max_tokens: int) -> types.GenerateContentConfig:
    kw: dict = dict(system_instruction=system, max_output_tokens=max_tokens,
                    response_mime_type="application/json", response_json_schema=schema)
    if not model.startswith("gemini-2") and effort in _THINKING:
        kw["thinking_config"] = types.ThinkingConfig(thinking_level=_THINKING[effort])
    return types.GenerateContentConfig(**kw)


def _finish_name(resp) -> str | None:
    cands = getattr(resp, "candidates", None) or []
    fr = getattr(cands[0], "finish_reason", None) if cands else None
    return getattr(fr, "name", None) or (str(fr) if fr is not None else None)


def _response_text(resp) -> str:
    """Concatenate non-thought text parts of the first candidate."""
    cands = getattr(resp, "candidates", None) or []
    content = getattr(cands[0], "content", None) if cands else None
    parts = getattr(content, "parts", None) or []
    return "".join(getattr(p, "text", "") or "" for p in parts if not getattr(p, "thought", False)).strip()


def call_structured(system: str, user: str | list, output_model: type[BaseModel], *,
                    model: str | None = None, effort: str = "medium",
                    images: list[bytes] | None = None,
                    cache_key_extra: str = "", max_tokens: int = 16000) -> BaseModel | None:
    """Validated `output_model` instance, or None on ANY failure (no credentials, API error,
    safety block, truncation, malformed/invalid JSON). Never raises."""
    mdl = _model(model)
    path = _cache_path(mdl, system, user, output_model, cache_key_extra, images, effort, max_tokens)

    if path.exists():
        try:
            return output_model.model_validate_json(path.read_text())
        except Exception as e:
            log.warning("Ignoring unreadable LLM cache entry %s: %s", path.name, e)

    if _offline():
        return None
    client = _make_client()
    if client is None:
        return None

    try:
        resp = client.models.generate_content(
            model=mdl,
            contents=_build_contents(user, images),
            config=_config(system, _json_schema(output_model), mdl, effort, max_tokens),
        )
    except genai_errors.ClientError as e:  # 4xx: bad key, quota/rate limit, bad request
        log.warning("Gemini client error %s: %s; falling back",
                    getattr(e, "code", "?"), str(getattr(e, "message", e))[:300])
        return None
    except genai_errors.ServerError as e:
        log.warning("Gemini server error %s; falling back", getattr(e, "code", "?"))
        return None
    except genai_errors.APIError as e:
        log.warning("Gemini API error %s; falling back", type(e).__name__)
        return None
    except Exception as e:  # network errors, SDK validation, etc.
        log.warning("LLM call failed (%s: %s); falling back", type(e).__name__, str(e)[:200])
        return None

    finish = _finish_name(resp)
    rid = getattr(resp, "response_id", None)
    log.info("LLM response finish_reason=%s response_id=%s", finish, rid)
    block = getattr(getattr(resp, "prompt_feedback", None), "block_reason", None)
    if block or finish in _BAD_FINISH:
        log.warning("LLM returned no usable output (finish=%s, block=%s, response_id=%s)", finish, block, rid)
        return None
    text = _response_text(resp)
    if not text:
        log.warning("LLM returned empty text (response_id=%s)", rid)
        return None
    try:
        parsed = output_model.model_validate_json(text)
    except (ValueError, ValidationError) as e:  # ValidationError subclasses ValueError
        log.warning("LLM output failed validation (response_id=%s): %s", rid, str(e)[:200])
        return None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(parsed.model_dump_json(indent=2))
    except OSError as e:
        log.warning("Could not write LLM cache: %s", e)
    return parsed

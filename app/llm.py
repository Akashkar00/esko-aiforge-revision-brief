"""Thin Claude client with graceful degradation.

`call_structured` returns a validated pydantic object or None (never raises on
API/credential problems) so callers can fall back to deterministic logic.
Results are cached on disk so demos are deterministic and replayable offline.

Env:
  ESKO_LLM_MODEL      model id (default claude-opus-5-5)
  ESKO_LLM_OFFLINE=1  never call the API, serve cache only
  ESKO_LLM_CACHE_DIR  cache directory (default <project root>/.cache/llm)
"""
from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Any

import anthropic
from pydantic import BaseModel, ValidationError

log = logging.getLogger(__name__)

DEFAULT_MODEL = "claude-opus-5-5"


def _model(model: str | None = None) -> str:
    return model or os.environ.get("ESKO_LLM_MODEL") or DEFAULT_MODEL


def _offline() -> bool:
    return os.environ.get("ESKO_LLM_OFFLINE", "").strip().lower() in ("1", "true", "yes")


def _cache_dir() -> Path:
    env = os.environ.get("ESKO_LLM_CACHE_DIR")
    return Path(env) if env else Path(__file__).resolve().parents[1] / ".cache" / "llm"


def _cache_path(model: str, system: str, user: Any, schema: type[BaseModel],
                extra: str, images: list[bytes] | None, effort: str = "medium",
                max_tokens: int = 16000) -> Path:
    h = hashlib.sha256()
    h.update(f"effort={effort};max_tokens={max_tokens}".encode())
    h.update(model.encode())
    h.update(b"\0" + system.encode())
    h.update(b"\0" + json.dumps(user, sort_keys=True, default=str).encode())
    h.update(b"\0" + json.dumps(schema.model_json_schema(), sort_keys=True).encode())
    h.update(b"\0" + extra.encode())
    for img in images or []:
        h.update(b"\0" + hashlib.sha256(img).digest())
    return _cache_dir() / f"{h.hexdigest()}.json"


def _make_client() -> anthropic.Anthropic | None:
    """Zero-arg client (API key env var or `ant auth login` profile). The SDK
    constructs lazily without credentials, so also check that some auth source
    exists; return None if not."""
    try:
        client = anthropic.Anthropic()
    except Exception as e:  # credential resolution failure at construction
        log.warning("Anthropic client unavailable: %s", type(e).__name__)
        return None
    has_auth = any(getattr(client, a, None) is not None
                   for a in ("api_key", "auth_token", "credentials", "_token_cache"))
    if not has_auth:
        log.warning("No Anthropic credentials found; LLM disabled")
        return None
    return client


def llm_status() -> dict:
    """Cheap status for the UI badge: no API call."""
    model = _model()
    if _offline():
        return {"mode": "cache-only", "model": model}
    client = _make_client()
    return {"mode": "live" if client is not None else "unavailable", "model": model}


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
    """Structured-output schema: the SDK's transform_schema if present (adds
    additionalProperties=false etc.), else pydantic's schema with it forced on every object."""
    tf = getattr(anthropic, "transform_schema", None)
    if tf is not None:
        return tf(output_model)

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


def _build_content(user: str | list, images: list[bytes] | None) -> str | list:
    if not images:
        return user
    blocks: list[dict] = [
        {"type": "image",
         "source": {"type": "base64", "media_type": _media_type(img),
                    "data": base64.standard_b64encode(img).decode()}}
        for img in images
    ]
    if isinstance(user, str):
        blocks.append({"type": "text", "text": user})
    else:
        blocks.extend(user)
    return blocks


def call_structured(system: str, user: str | list, output_model: type[BaseModel], *,
                    model: str | None = None, effort: str = "medium",
                    images: list[bytes] | None = None,
                    cache_key_extra: str = "", max_tokens: int = 16000) -> BaseModel | None:
    """Validated `output_model` instance, or None on ANY failure (no credentials, API error,
    refusal, truncation, malformed/invalid JSON). Never raises."""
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
        schema = _json_schema(output_model)
        resp = client.messages.create(
            model=mdl,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": _build_content(user, images)}],
            output_config={"effort": effort, "format": {"type": "json_schema", "schema": schema}},
        )
    except anthropic.AuthenticationError:
        log.warning("LLM auth failed; falling back to deterministic path")
        return None
    except anthropic.RateLimitError:
        log.warning("LLM rate limited; falling back")
        return None
    except anthropic.APIStatusError as e:
        log.warning("LLM API status error %s: %s; falling back",
                    getattr(e, "status_code", "?"), str(getattr(e, "message", e))[:300])
        return None
    except anthropic.APIConnectionError:
        log.warning("LLM connection error; falling back")
        return None
    except anthropic.AnthropicError as e:  # incl. CredentialsError at request time
        log.warning("LLM error %s; falling back", type(e).__name__)
        return None
    except TypeError as e:  # SDK: "Could not resolve authentication method"
        log.warning("LLM auth not resolvable (%s); falling back", str(e)[:60])
        return None
    except (ValueError, ValidationError) as e:
        log.warning("LLM call/response error %s; falling back", type(e).__name__)
        return None

    stop = getattr(resp, "stop_reason", None)
    rid = getattr(resp, "_request_id", None) or getattr(resp, "id", None)
    log.info("LLM response stop_reason=%s request_id=%s", stop, rid)
    if stop in ("refusal", "max_tokens"):
        log.warning("LLM returned no usable output (stop_reason=%s, request_id=%s)", stop, rid)
        return None
    text = "".join(getattr(b, "text", "") or "" for b in (getattr(resp, "content", None) or [])
                   if getattr(b, "type", None) == "text").strip()
    if not text:
        log.warning("LLM returned empty text (request_id=%s)", rid)
        return None
    try:
        parsed = output_model.model_validate_json(text)
    except (ValueError, ValidationError) as e:  # ValidationError subclasses ValueError
        log.warning("LLM output failed validation (request_id=%s): %s", rid, str(e)[:200])
        return None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(parsed.model_dump_json(indent=2))
    except OSError as e:
        log.warning("Could not write LLM cache: %s", e)
    return parsed

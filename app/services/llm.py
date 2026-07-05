"""Chat client with cross-provider model fallback.

Groq is driven with langchain-groq's ChatGroq; OpenRouter (OpenAI-compatible)
with langchain-openai's ChatOpenAI pointed at its base URL. A primary model is
tried first; on any 4xx/5xx response (or transport error) the call is retried
once against a fallback model — which may live on a different provider, so a
rate limit on one provider doesn't sink the request.

Defaults: Groq for the primary (fast, generous limits), OpenRouter for the
fallback. Everything is overridable via the environment:

    LLM_PRIMARY_PROVIDER   (default groq)
    LLM_PRIMARY_MODEL      (default llama-3.3-70b-versatile)
    LLM_FALLBACK_PROVIDER  (default openrouter)
    LLM_FALLBACK_MODEL     (default meta-llama/llama-3.3-70b-instruct:free)

Each provider needs its own key: GROQ_API_KEY, OPENROUTER_API_KEY.
The chosen models are text-only, so the analysis pipeline sends extracted
text/tables rather than the PDF's figure images.
"""

import logging
import os
from functools import lru_cache
from typing import Any

import groq
import openai
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI

logger = logging.getLogger(__name__)

# Errors from either provider SDK that should trigger the fallback: HTTP 4xx/5xx
# (APIStatusError) plus connection/timeout failures (APIError base).
_FALLBACK_ERRORS = (openai.APIError, groq.APIError)


def _is_json_validation_error(error: Exception) -> bool:
    """True if a provider rejected our strict JSON mode (400 json_validate_failed).

    Groq/OpenAI-compatible servers do grammar-constrained decoding for
    response_format={"type": "json_object"}; when the model's output fails that
    validator they return a hard 400 whose body carries code
    'json_validate_failed'. The (recoverable) draft lives in the error body, but
    the request itself failed — so we detect this to retry unconstrained.
    """
    body = getattr(error, "body", None)
    if isinstance(body, dict):
        err = body.get("error")
        if isinstance(err, dict) and err.get("code") == "json_validate_failed":
            return True
    return "json_validate_failed" in str(error)

# OpenAI-compatible providers reachable via ChatOpenAI: base_url + key env var.
# Groq has its own client (ChatGroq) and is handled separately.
_OPENAI_COMPAT: dict[str, tuple[str, str]] = {
    "openrouter": (
        os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
        "OPENROUTER_API_KEY",
    ),
}

PRIMARY_PROVIDER = os.getenv("LLM_PRIMARY_PROVIDER", "groq")
PRIMARY_MODEL = os.getenv("LLM_PRIMARY_MODEL", "llama-3.3-70b-versatile")
FALLBACK_PROVIDER = os.getenv("LLM_FALLBACK_PROVIDER", "openrouter")
FALLBACK_MODEL = os.getenv(
    "LLM_FALLBACK_MODEL", "meta-llama/llama-3.3-70b-instruct:free"
)
# Optional third tier. Its provider defaults to the second tier's provider.
FALLBACK_PROVIDER_2 = os.getenv("LLM_FALLBACK_PROVIDER_2", FALLBACK_PROVIDER)
FALLBACK_MODEL_2 = os.getenv("LLM_FALLBACK_MODEL_2", "")

LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.2"))
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "4096"))
LLM_TIMEOUT = float(os.getenv("LLM_TIMEOUT", "120"))

# Ordered chain of (provider, model) tiers; each is tried in turn until one
# succeeds. Empty tiers (e.g. an unset third model) are dropped.
MODELS: list[tuple[str, str]] = [
    (provider, model)
    for provider, model in (
        (PRIMARY_PROVIDER, PRIMARY_MODEL),
        (FALLBACK_PROVIDER, FALLBACK_MODEL),
        (FALLBACK_PROVIDER_2, FALLBACK_MODEL_2),
    )
    if provider and model
]


def _require_key(key_env: str) -> str:
    key = os.getenv(key_env, "")
    if not key:
        raise RuntimeError(f"{key_env} is not set; add it to your .env file.")
    return key


@lru_cache(maxsize=8)
def _model(provider: str, name: str) -> BaseChatModel:
    """Build (and cache) a chat client for one provider+model."""
    if provider == "groq":
        return ChatGroq(
            model=name,
            api_key=_require_key("GROQ_API_KEY"),
            temperature=LLM_TEMPERATURE,
            max_tokens=LLM_MAX_TOKENS,
            timeout=LLM_TIMEOUT,
            max_retries=0,  # fallback is our retry strategy; don't double-retry
        )
    if provider in _OPENAI_COMPAT:
        base_url, key_env = _OPENAI_COMPAT[provider]
        return ChatOpenAI(
            model=name,
            api_key=_require_key(key_env),
            base_url=base_url,
            temperature=LLM_TEMPERATURE,
            max_tokens=LLM_MAX_TOKENS,
            timeout=LLM_TIMEOUT,
            max_retries=0,
        )
    raise RuntimeError(
        f"Unknown LLM provider '{provider}'; known: groq, "
        f"{', '.join(_OPENAI_COMPAT)}"
    )


def invoke_with_fallback(
    messages: list[BaseMessage | dict], **invoke_kwargs: Any
) -> BaseMessage:
    """Invoke each model in the chain in turn until one succeeds.

    A tier is skipped on any API error — 4xx (bad request, auth, rate limit)
    and 5xx (server) responses, plus transport failures — and the next tier
    (which may be on a different provider) is tried. If every tier fails, the
    last error propagates. Extra kwargs (e.g. response_format) are forwarded
    to each model's invoke.
    """
    if not MODELS:
        raise RuntimeError("No LLM models configured (set LLM_PRIMARY_MODEL).")

    last_error: Exception | None = None
    total = len(MODELS)
    for tier, (provider, model) in enumerate(MODELS, start=1):
        # Per-tier kwargs: a JSON-mode rejection lets us retry this same tier
        # once with response_format stripped before advancing to the next.
        kwargs = dict(invoke_kwargs)
        while True:
            try:
                response = _model(provider, model).invoke(messages, **kwargs)
                logger.info(
                    "LLM call succeeded on tier %d/%d %s/%s",
                    tier,
                    total,
                    provider,
                    model,
                )
                return response
            except _FALLBACK_ERRORS as error:
                # Strict JSON mode rejected the output: retry this model once
                # unconstrained. The prompt still demands JSON and the caller
                # parses tolerantly, so we recover instead of losing the tier.
                if "response_format" in kwargs and _is_json_validation_error(
                    error
                ):
                    logger.warning(
                        "Tier %d/%d %s/%s rejected strict JSON mode; retrying "
                        "without response_format",
                        tier,
                        total,
                        provider,
                        model,
                    )
                    kwargs.pop("response_format")
                    continue

                status = getattr(error, "status_code", "n/a")
                last_error = error
                next_tier = (
                    f" — trying tier {tier + 1}/{total}" if tier < total else ""
                )
                logger.warning(
                    "Tier %d/%d %s/%s failed (status %s): %s%s",
                    tier,
                    total,
                    provider,
                    model,
                    status,
                    error,
                    next_tier,
                )
                break

    logger.error("All %d LLM tiers failed", total)
    raise last_error  # type: ignore[misc]  # MODELS non-empty -> last_error set

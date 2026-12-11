"""Runtime settings, read from environment variables (never from files in the
repo, so API keys are not committed). See .env.example."""
from __future__ import annotations

import os
from dataclasses import dataclass


def _float(name: str, default: float | None) -> float | None:
    v = os.getenv(name)
    return float(v) if v not in (None, "") else default


@dataclass(frozen=True)
class Settings:
    model_path: str
    data_path: str
    llm_provider: str          # anthropic | openai | ollama | none
    llm_model: str
    llm_base_url: str
    llm_api_key: str | None
    llm_timeout_s: float
    llm_max_share: float
    llm_burst: float
    escalate_below: float | None   # override the trained threshold
    auto_approval_limit: float | None
    llm_min_confidence: float


DEFAULT_MODELS = {
    "anthropic": "claude-haiku-5-5",
    "openai": "gpt-4.1-mini",
    "ollama": "llama3.1:8b",
}
DEFAULT_BASE_URLS = {
    "anthropic": "https://api.anthropic.com/v1",
    "openai": "https://api.openai.com/v1",
    "ollama": "http://localhost:11434/v1",
}


def _detect_provider() -> str:
    explicit = os.getenv("LLM_PROVIDER", "").strip().lower()
    if explicit:
        return explicit
    if os.getenv("ANTHROPIC_API_KEY"):
        return "anthropic"
    if os.getenv("OPENAI_API_KEY"):
        return "openai"
    return "none"


def load_settings() -> Settings:
    provider = _detect_provider()
    key = os.getenv("LLM_API_KEY") or {
        "anthropic": os.getenv("ANTHROPIC_API_KEY"),
        "openai": os.getenv("OPENAI_API_KEY"),
    }.get(provider)
    return Settings(
        model_path=os.getenv("MODEL_PATH", "artifacts/model.joblib"),
        data_path=os.getenv("DATA_PATH", "tickets.csv"),
        llm_provider=provider,
        llm_model=os.getenv("LLM_MODEL", DEFAULT_MODELS.get(provider, "")),
        llm_base_url=os.getenv("LLM_BASE_URL", DEFAULT_BASE_URLS.get(provider, "")).rstrip("/"),
        llm_api_key=key,
        llm_timeout_s=_float("LLM_TIMEOUT_S", 1.5),
        llm_max_share=_float("LLM_MAX_SHARE", 0.25),
        llm_burst=_float("LLM_BURST", 5.0),
        escalate_below=_float("ESCALATE_BELOW", None),
        auto_approval_limit=_float("AUTO_APPROVAL_LIMIT", None),
        llm_min_confidence=_float("LLM_MIN_CONFIDENCE", 0.7),
    )

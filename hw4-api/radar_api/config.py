"""Налаштування з оточення (.env поруч). Ключі моделей і API — лише тут, у коді жодних секретів."""
import hashlib
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]          # hw4-api/
load_dotenv(ROOT / ".env")

HW3_DIR = Path(os.getenv("HW3_DIR", ROOT.parent / "hw3-agent"))
HW2_DIR = Path(os.getenv("HW2_DIR", ROOT.parent / "hw2-rag"))
if str(HW3_DIR) not in sys.path:                    # агент ДЗ3 — не пакет: підключаємо його модулі шляхом
    sys.path.insert(0, str(HW3_DIR))

LOGS = Path(os.getenv("LOGS_DIR", ROOT / "logs"))


def _f(name: str, default: float) -> float:
    return float(os.getenv(name, default))


@dataclass(frozen=True)
class ApiKey:
    key: str
    name: str            # хто: потрапляє в trace і метрики замість самого ключа
    group: str           # група доступу MCP-сервера: osint-analyst | public


def parse_keys(spec: str) -> dict[str, ApiKey]:
    """API_KEYS="ключ:ім'я:група,ключ2:ім'я2:група2" """
    out = {}
    for part in filter(None, (p.strip() for p in spec.split(","))):
        key, name, group = (part.split(":") + ["", "public"])[:3]
        out[key] = ApiKey(key, name or "anon", group or "public")
    return out


def corpus_version() -> str:
    """Відповідь залежить і від корпусу: після нового збору кеш має стати недійсним."""
    p = HW2_DIR / "corpus.json"
    h = hashlib.sha256(p.read_bytes() if p.exists() else b"")
    chunks = HW2_DIR / "data" / "chunks.jsonl"
    if chunks.exists():
        h.update(str(chunks.stat().st_size).encode())
    return h.hexdigest()[:12]


def channels_by_side() -> dict[str, list[str]]:
    p = HW2_DIR / "corpus.json"
    out: dict[str, list[str]] = {}
    if p.exists():
        for c in json.loads(p.read_text(encoding="utf-8"))["channels"]:
            out.setdefault(c["side"], []).append(c["username"])
    return out


@dataclass
class Settings:
    redis_url: str = os.getenv("REDIS_URL", "redis://localhost:6390/0")
    api_keys: dict[str, ApiKey] = field(default_factory=lambda: parse_keys(os.getenv("API_KEYS", "")))
    # модель: основна (OpenRouter) і запасна (локальна Ollama через OpenAI-сумісний API)
    primary_url: str = os.getenv("OPENROUTER_URL", "https://openrouter.ai/api/v1")
    primary_key: str = os.getenv("OPENROUTER_API_KEY", "")
    primary_model: str = os.getenv("AGENT_MODEL", "anthropic/claude-haiku-5.5")
    fallback_url: str = os.getenv("FALLBACK_URL", "http://localhost:11434/v1")
    fallback_model: str = os.getenv("FALLBACK_MODEL", "gemma4:31b")
    primary_timeout: float = _f("PRIMARY_TIMEOUT", 45)
    fallback_timeout: float = _f("FALLBACK_TIMEOUT", 120)
    breaker_failures: int = int(os.getenv("BREAKER_FAILURES", "3"))     # стільки помилок поспіль — основну пропускаємо
    breaker_seconds: float = _f("BREAKER_SECONDS", 60)                 # ...на стільки секунд
    llm_faults: str = os.getenv("LLM_FAULTS", "")                      # primary:503 | primary:timeout | all:503
    # кеш і ліміти
    cache_ttl: int = int(os.getenv("CACHE_TTL", str(6 * 3600)))
    rate_per_minute: int = int(os.getenv("RATE_PER_MINUTE", "20"))
    daily_usd: float = _f("DAILY_USD", 1.0)                             # бюджет на ключ за добу (UTC)
    # агент
    system_version: str = os.getenv("SYSTEM_VERSION", "v2")
    tools_version: str = os.getenv("TOOLS_VERSION", "v1")
    prompt_cache: bool = os.getenv("PROMPT_CACHE", "1") == "1"         # крок оптимізації −30 %: REPORT.md
    # алерт
    alert_window_s: float = _f("ALERT_WINDOW_S", 300)
    alert_min_calls: int = int(os.getenv("ALERT_MIN_CALLS", "5"))
    alert_error_share: float = _f("ALERT_ERROR_SHARE", 0.5)
    alert_cooldown_s: float = _f("ALERT_COOLDOWN_S", 900)
    alert_webhook: str = os.getenv("ALERT_WEBHOOK", "")                 # напр. https://api.telegram.org/bot<токен>/sendMessage
    alert_chat_id: str = os.getenv("ALERT_CHAT_ID", "")

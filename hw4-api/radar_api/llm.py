"""Асинхронний виклик моделі зі стрімом і fallback.

    основна: OpenRouter (anthropic/claude-haiku-5.5) ──таймаут / 429 / 5xx / обрив──▶ запасна: локальна gemma4:31b (Ollama)
                                                                                     └──▶ ProviderDown: API віддає кеш або 503 «спробуйте пізніше»

Клієнти AsyncOpenAI створюються один раз (у lifespan FastAPI) і живуть до зупинки сервера.
Circuit breaker: після BREAKER_FAILURES помилок поспіль основна модель пропускається на BREAKER_SECONDS,
щоб кожен запит не чекав її таймаут. LLM_FAULTS=primary:503 підміняє відповідь основної — перевірка fallback.
"""
import asyncio
import json
import time
from dataclasses import dataclass, field

import httpx
from openai import APIConnectionError, APIStatusError, APITimeoutError, AsyncOpenAI

from radar_api.hw3 import Reply, ToolCall


class ProviderError(Exception):
    def __init__(self, provider: str, code: str, message: str = ""):
        super().__init__(f"{provider}: {code} {message}".strip())
        self.provider, self.code = provider, code


class ProviderDown(Exception):
    """Жодна модель не відповіла. API перетворює це на кеш або 503 з Retry-After, а не на 500."""


@dataclass
class Provider:
    name: str
    client: AsyncOpenAI
    model: str
    priced: bool                 # OpenRouter віддає usage.cost; у локальної моделі вартість 0
    extra: dict = field(default_factory=dict)
    cache_control: bool = False  # Anthropic prompt caching через OpenRouter (cache_control у system)


def _code(e: Exception) -> str:
    if isinstance(e, APITimeoutError) or isinstance(e, asyncio.TimeoutError):
        return "timeout"
    if isinstance(e, APIStatusError):
        return str(e.status_code)
    if isinstance(e, APIConnectionError):
        return "connection"
    return type(e).__name__


RETRYABLE = lambda code: code in ("timeout", "connection", "429") or code.startswith("5")  # noqa: E731
# Ключ невірний, вичерпаний ліміт чи порожній рахунок: у запасного провайдера свій доступ, тож переходимо на нього,
# а основного вимикаємо одразу на весь період breaker — за секунди ключ сам не оживе.
ACCOUNT = lambda code: code in ("401", "402", "403")  # noqa: E731


def with_cache_control(messages: list[dict]) -> list[dict]:
    """Позначка кешу на системному повідомленні: інструменти + system (≈3–4 тис. токенів) однакові в кожному кроці
    й кожному запиті, тож з другого виклику їх читають з кешу провайдера за ~0.1 ціни."""
    out = []
    for i, m in enumerate(messages):
        if i == 0 and m["role"] == "system" and isinstance(m["content"], str):
            m = {**m, "content": [{"type": "text", "text": m["content"], "cache_control": {"type": "ephemeral"}}]}
        out.append(m)
    return out


class FallbackLLM:
    def __init__(self, providers: list[Provider], breaker_failures: int = 3, breaker_seconds: float = 60,
                 faults: str = "", on_event=None):
        self.providers = providers
        self.breaker_failures, self.breaker_seconds = breaker_failures, breaker_seconds
        self.failures = {p.name: 0 for p in providers}
        self.open_until = {p.name: 0.0 for p in providers}
        self.faults = dict(x.split(":", 1) for x in faults.split(",") if ":" in x)
        self.on_event = on_event or (lambda *a, **k: None)     # метрики й алерт: (kind, provider, code)

    def state(self) -> dict:
        now = time.monotonic()
        return {p.name: {"model": p.model, "breaker_open": self.open_until[p.name] > now,
                         "failures_in_row": self.failures[p.name]} for p in self.providers}

    async def chat(self, messages: list[dict], specs: list[dict] | None = None, max_tokens: int = 1500,
                   tool_choice: str | None = None, on_token=None) -> Reply:
        errors = []
        for i, p in enumerate(self.providers):
            if self.open_until[p.name] > time.monotonic() and i < len(self.providers) - 1:
                errors.append(f"{p.name}: breaker open")
                self.on_event("skipped", p.name, "breaker")
                continue
            emitted = []

            async def tok(t, _emitted=emitted):
                _emitted.append(t)
                if on_token:
                    await on_token(t)
            try:
                fault = self.faults.get(p.name) or self.faults.get("all")
                if fault:                                   # LLM_FAULTS: перевірка fallback без справжнього збою
                    raise ProviderError(p.name, fault, "(LLM_FAULTS)")
                reply = await self._call(p, messages, specs, max_tokens, tool_choice, tok)
            except ProviderError as e:
                self.failures[p.name] += 1
                if self.failures[p.name] >= self.breaker_failures or ACCOUNT(e.code):
                    self.open_until[p.name] = time.monotonic() + self.breaker_seconds
                self.on_event("error", p.name, e.code)
                errors.append(str(e))
                if emitted or not (RETRYABLE(e.code) or ACCOUNT(e.code)):      # текст уже пішов клієнту або помилка не тимчасова
                    raise ProviderDown("; ".join(errors)) from e
                continue
            self.failures[p.name] = 0
            self.open_until[p.name] = 0.0
            reply.provider = p.name
            reply.model = p.model
            self.on_event("ok", p.name, "200")
            if i > 0:
                self.on_event("fallback", p.name, "used")
            return reply
        raise ProviderDown("; ".join(errors))

    async def _call(self, p: Provider, messages, specs, max_tokens, tool_choice, on_token) -> Reply:
        kw = {"tools": specs} if specs else {}
        if specs and tool_choice:
            kw["tool_choice"] = tool_choice
        msgs = with_cache_control(messages) if p.cache_control else messages
        try:
            stream = await p.client.chat.completions.create(
                model=p.model, messages=msgs, temperature=0, max_tokens=max_tokens, stream=True,
                stream_options={"include_usage": True}, extra_body=p.extra or None, **kw)
            content, calls, usage = [], {}, None
            async for chunk in stream:
                if getattr(chunk, "usage", None):
                    usage = chunk.usage
                if not chunk.choices:
                    continue
                d = chunk.choices[0].delta
                if d.content:
                    content.append(d.content)
                    await on_token(d.content)
                for tc in d.tool_calls or []:
                    c = calls.setdefault(tc.index, {"id": "", "name": "", "args": []})
                    c["id"] = tc.id or c["id"]
                    if tc.function and tc.function.name:
                        c["name"] = tc.function.name
                    if tc.function and tc.function.arguments:
                        c["args"].append(tc.function.arguments)
        except (APITimeoutError, APIStatusError, APIConnectionError, httpx.HTTPError, asyncio.TimeoutError) as e:
            raise ProviderError(p.name, _code(e), str(e)[:200]) from e
        tool_calls = [ToolCall(c["id"] or f"call_{i}", c["name"], "".join(c["args"]) or "{}")
                      for i, c in sorted(calls.items())]
        extra = (getattr(usage, "model_extra", None) or {}) if usage else {}
        cost = float(getattr(usage, "cost", None) or extra.get("cost") or 0) if (usage and p.priced) else 0.0
        details = getattr(usage, "prompt_tokens_details", None) if usage else None
        cached = int(getattr(details, "cached_tokens", 0) or 0) if details else 0
        r = Reply("".join(content) or None, tool_calls, usage.prompt_tokens if usage else 0,
                  usage.completion_tokens if usage else 0, cost)
        r.cached_tokens = cached
        return r


def build(settings) -> FallbackLLM:
    """Один раз у lifespan: два асинхронні клієнти з таймаутами, без власних повторів SDK (повтор — це fallback)."""
    providers = []
    if settings.primary_key:
        providers.append(Provider(
            "primary", AsyncOpenAI(base_url=settings.primary_url, api_key=settings.primary_key,
                                   timeout=settings.primary_timeout, max_retries=0),
            settings.primary_model, priced=True, cache_control=settings.prompt_cache,
            extra={"usage": {"include": True}, "reasoning": {"effort": "low", "exclude": True}}))
    if settings.fallback_model:
        providers.append(Provider(
            "fallback", AsyncOpenAI(base_url=settings.fallback_url, api_key="ollama",
                                    timeout=settings.fallback_timeout, max_retries=0),
            settings.fallback_model, priced=False))
    return FallbackLLM(providers, settings.breaker_failures, settings.breaker_seconds, settings.llm_faults)


def dumps(x) -> str:
    return json.dumps(x, ensure_ascii=False)

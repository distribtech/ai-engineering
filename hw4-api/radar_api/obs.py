"""Observability: trace кожного запиту, метрики за чотирма сигналами, алерт.

Trace — власний JSON-лог (logs/traces.jsonl) зі спільним trace_id: етапи guard_in → cache → model(крок N) →
tool → guard_out з мілісекундами, токенами й вартістю. Перед записом усі рядки проходять mask_for_log.
Метрики — Prometheus (/metrics). Алерт — правило над вікном викликів основної моделі (README, «Алерт»).
"""
import asyncio
import json
import time
import uuid
from collections import OrderedDict, deque
from contextlib import contextmanager
from datetime import datetime, timezone

import httpx
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

from radar_api.guardrails import mask_for_log

# ---------------------------------------------------------------- метрики


class Metrics:
    def __init__(self):
        r = self.registry = CollectorRegistry()
        b = (0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8, 15, 30, 60)
        # затримка
        self.request_seconds = Histogram("radar_request_seconds", "Час відповіді API", ["endpoint"], buckets=b, registry=r)
        self.ttft_seconds = Histogram("radar_ttft_seconds", "Час до першого токена (SSE)", buckets=b, registry=r)
        self.stage_seconds = Histogram("radar_stage_seconds", "Час етапу запиту", ["stage"], buckets=b, registry=r)
        # трафік
        self.requests = Counter("radar_requests", "Запити API", ["endpoint", "status"], registry=r)
        self.llm_calls = Counter("radar_llm_calls", "Виклики моделі", ["provider", "outcome"], registry=r)
        self.tokens = Counter("radar_tokens", "Токени моделі", ["kind"], registry=r)
        self.cost = Counter("radar_cost_usd", "Витрати на моделі, $", ["key"], registry=r)
        # помилки
        self.provider_errors = Counter("radar_provider_errors", "Помилки провайдерів моделі", ["provider", "code"], registry=r)
        self.fallbacks = Counter("radar_fallbacks", "Відповіді запасної моделі", registry=r)
        self.guard_blocks = Counter("radar_guard_events", "Спрацювання guardrails", ["kind"], registry=r)
        self.dont_know = Counter("radar_dont_know", "Відповіді «у джерелах немає»", registry=r)
        self.tool_status = Counter("radar_tool_calls", "Виклики інструментів за статусом", ["status"], registry=r)
        self.degraded = Counter("radar_degraded", "Відповіді без моделі: кеш чи «спробуйте пізніше»", ["how"], registry=r)
        # насичення
        self.rate_limited = Counter("radar_rate_limited", "Відмови 429 за лімітом чи бюджетом", ["reason"], registry=r)
        self.budget_used = Gauge("radar_budget_used_ratio", "Частка добового бюджету ключа", ["key"], registry=r)
        self.inflight = Gauge("radar_inflight", "Запити в роботі", registry=r)
        self.jobs = Gauge("radar_jobs", "Фонові задачі за станом", ["state"], registry=r)
        self.breaker_open = Gauge("radar_breaker_open", "1 = основна модель вимкнена breaker'ом", ["provider"], registry=r)
        self.cache = Counter("radar_cache", "Кеш відповідей", ["result"], registry=r)
        self.alerts = Counter("radar_alerts", "Спрацювання алертів", ["rule"], registry=r)


# ---------------------------------------------------------------- trace


class Trace:
    def __init__(self, key_name: str, endpoint: str, sink: "TraceSink | None" = None):
        self.id = uuid.uuid4().hex[:16]
        self.key, self.endpoint, self.sink = key_name, endpoint, sink
        self.t0 = time.perf_counter()
        self.started = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
        self.spans: list[dict] = []
        self.meta: dict = {}

    def add(self, stage: str, ms: float | None = None, **fields):
        rec = {"stage": stage, "at_ms": round((time.perf_counter() - self.t0) * 1000), **fields}
        if ms is not None:
            rec["ms"] = round(ms)
        self.spans.append(rec)
        return rec

    @contextmanager
    def span(self, stage: str, **fields):
        t = time.perf_counter()
        rec = self.add(stage, **fields)
        try:
            yield rec
        finally:
            rec["ms"] = round((time.perf_counter() - t) * 1000)

    def stage_ms(self) -> dict:
        out: dict = {}
        for s in self.spans:
            if "ms" in s:
                k = s["stage"].split(":")[0]
                out[k] = out.get(k, 0) + s["ms"]
        return out

    def record(self) -> dict:
        return mask_for_log({"trace_id": self.id, "key": self.key, "endpoint": self.endpoint, "started": self.started,
                             "ms": round((time.perf_counter() - self.t0) * 1000), **self.meta,
                             "stage_ms": self.stage_ms(), "spans": self.spans})

    def finish(self, **meta) -> dict:
        self.meta.update(meta)
        rec = self.record()
        if self.sink:
            self.sink.write(rec)
        return rec


class TraceSink:
    """JSONL на диску + останні N у пам'яті для GET /v1/traces/{id}. Пише вже масковані записи."""

    def __init__(self, path, keep: int = 500):
        self.path, self.keep, self.recent = path, keep, OrderedDict()
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, rec: dict):
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self.recent[rec["trace_id"]] = rec
        while len(self.recent) > self.keep:
            self.recent.popitem(last=False)

    def get(self, trace_id: str) -> dict | None:
        return self.recent.get(trace_id)


# ---------------------------------------------------------------- алерт


class ProviderAlert:
    """Правило: за останні window_s секунд основна модель мала ≥ min_calls викликів і частка помилок ≥ error_share.
    Тоді аналітик уже отримує відповіді запасної моделі (гірші) або «спробуйте пізніше», і хтось має діяти: README,
    «Алерт». Повторно не шлемо раніше cooldown_s, щоб алерт не перетворився на шум."""

    rule = "primary_model_failing"

    def __init__(self, metrics: Metrics, path, window_s=300, min_calls=5, error_share=0.5, cooldown_s=900,
                 webhook: str = "", chat_id: str = "", clock=time.time):
        self.metrics, self.path = metrics, path
        self.window_s, self.min_calls, self.error_share, self.cooldown_s = window_s, min_calls, error_share, cooldown_s
        self.webhook, self.chat_id, self.clock = webhook, chat_id, clock
        self.events: deque = deque()
        self.last_fired = 0.0
        self.fired: list[dict] = []

    def observe(self, provider: str, ok: bool):
        if provider != "primary":
            return
        now = self.clock()
        self.events.append((now, ok))
        while self.events and self.events[0][0] < now - self.window_s:
            self.events.popleft()
        n = len(self.events)
        errors = sum(1 for _, o in self.events if not o)
        if n >= self.min_calls and errors / n >= self.error_share and now - self.last_fired >= self.cooldown_s:
            self.last_fired = now
            self.fire(n, errors)

    def fire(self, n: int, errors: int):
        alert = {"rule": self.rule, "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                 "calls": n, "errors": errors, "window_s": self.window_s,
                 "text": (f"🔴 Радар: основна модель відмовляє — {errors} з {n} викликів за {self.window_s // 60:.0f} хв. "
                          f"Запити йдуть на запасну модель або отримують 503. Що робити: README → «Алерт»: статус "
                          f"OpenRouter, баланс ключа, /health; якщо довго — перемкнути AGENT_MODEL.")}
        self.fired.append(alert)
        self.metrics.alerts.labels(self.rule).inc()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(alert, ensure_ascii=False) + "\n")
        if self.webhook:
            try:
                asyncio.get_running_loop().create_task(self._send(alert))
            except RuntimeError:
                pass

    async def _send(self, alert: dict):
        try:
            async with httpx.AsyncClient(timeout=10) as c:
                await c.post(self.webhook, json={"chat_id": self.chat_id, "text": alert["text"]})
        except httpx.HTTPError:
            self.metrics.provider_errors.labels("alert_webhook", "send_failed").inc()


# ---------------------------------------------------------------- етапи всередині пошуку ДЗ2

import contextvars  # noqa: E402
import functools  # noqa: E402

SUBSTAGES: contextvars.ContextVar[dict | None] = contextvars.ContextVar("substages", default=None)


def _timed(name: str, fn):
    @functools.wraps(fn)
    def wrapper(*a, **k):
        t = time.perf_counter()
        try:
            return fn(*a, **k)
        finally:
            d = SUBSTAGES.get()
            if d is not None:
                d[name] = d.get(name, 0) + round((time.perf_counter() - t) * 1000)
    wrapper._radar_timed = True
    return wrapper


def instrument_retrieval():
    """Обгортає hybrid_search (FTS + bge-m3 embeddings запиту + RRF) і reranker.score з ДЗ2 таймерами: у trace етап
    tool:search_posts розкладається на retrieval_ms і rerank_ms. Код ДЗ2 не змінюється."""
    from tg_rag import retrieval
    from tg_rag.models import reranker
    if not getattr(retrieval.hybrid_search, "_radar_timed", False):
        retrieval.hybrid_search = _timed("retrieval_ms", retrieval.hybrid_search)
    cls = type(reranker.get_reranker())
    if not getattr(cls.score, "_radar_timed", False):
        cls.score = _timed("rerank_ms", cls.score)

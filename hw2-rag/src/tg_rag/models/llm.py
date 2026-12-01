"""Адаптер LLM: OpenRouter (OpenAI-сумісний API) з резервною локальною моделлю (Ollama).

Решта коду не знає про провайдера: отримує Pydantic-об'єкти, текст і Usage.
Вартість рахуємо з поля usage.cost, яке OpenRouter повертає в кожній відповіді (у $),
тож ціни не треба тримати в коді; для локальної моделі вартість 0.
"""

import json
import logging
import time
from dataclasses import dataclass, field
from functools import lru_cache
from types import SimpleNamespace
from typing import AsyncIterator, Literal

import httpx
from pydantic import BaseModel, Field, ValidationError

from ..config import get_settings
from ..prompts import ANALYZE_SYSTEM, ANSWER_SYSTEM, CORRECT_SYSTEM, JUDGE_SYSTEM

log = logging.getLogger(__name__)


@dataclass
class Usage:
    calls: list[dict] = field(default_factory=list)

    def add(self, step: str, model: str, u) -> None:
        self.calls.append({
            "step": step, "model": model,
            "input": getattr(u, "input_tokens", 0) or 0, "output": getattr(u, "output_tokens", 0) or 0,
            "cache_read": getattr(u, "cache_read", 0) or 0, "cache_write": 0,
            "cost": getattr(u, "cost", 0.0) or 0.0,
        })

    @property
    def cost_usd(self) -> float:
        return round(sum(c["cost"] for c in self.calls), 6)


class QueryAnalysis(BaseModel):
    intent: Literal["osint", "out_of_scope", "abuse"]
    rewritten_query: str = Field(description="самодостатнє питання українською")
    date_from: str | None = Field(None, description="YYYY-MM-DD, якщо питання обмежує період, інакше null")
    date_to: str | None = Field(None, description="YYYY-MM-DD, якщо питання обмежує період, інакше null")
    channels: list[str] = Field(default_factory=list, description="username каналів, якщо їх названо")


class Claim(BaseModel):
    claim: str
    supported: bool


class JudgeResult(BaseModel):
    claims: list[Claim]


class CorrectVerdict(BaseModel):
    reason: str
    correct: bool


class RefusedByModel(Exception):
    pass


class RemoteUnavailable(Exception):
    """OpenRouter недоступний: мережа, 401/402/403, 429, 5xx, таймаут."""


def _validate(model_cls: type[BaseModel], text: str) -> BaseModel | None:
    """JSON зі structured output; терпимо до ```json-обгорток і тексту навколо об'єкта."""
    t = text.strip()
    if t.startswith("```"):
        t = t.strip("`").removeprefix("json").strip()
    if not t.startswith("{") and "{" in t:
        t = t[t.index("{"): t.rindex("}") + 1]
    try:
        return model_cls.model_validate_json(t)
    except ValidationError:
        log.warning("structured output не пройшов схему %s: %r", model_cls.__name__, text[:300])
        return None


def _history_text(history: list[dict]) -> str:
    return "\n".join(f"{'Користувач' if m['role'] == 'user' else 'Асистент'}: {m['content']}" for m in history)


def _schema(model_cls: type[BaseModel]) -> dict:
    """JSON Schema для strict structured output: усі поля обов'язкові, зайві заборонені."""
    sch = model_cls.model_json_schema()

    def fix(node):
        if isinstance(node, dict):
            if node.get("type") == "object" and "properties" in node:
                node["required"] = list(node["properties"])
                node["additionalProperties"] = False
            for v in node.values():
                fix(v)
        elif isinstance(node, list):
            for v in node:
                fix(v)
    fix(sch)
    return sch


def _remote_error(r: httpx.Response) -> Exception:
    if r.status_code in (401, 402, 403, 408, 429) or r.status_code >= 500:
        return RemoteUnavailable(f"OpenRouter {r.status_code}: {r.text[:200]}")
    return RuntimeError(f"OpenRouter {r.status_code}: {r.text[:300]}")


class OpenRouterLLM:
    def __init__(self, api_key: str, base_url: str, timeout: float) -> None:
        self.http = httpx.AsyncClient(base_url=base_url, timeout=timeout, headers={
            "Authorization": f"Bearer {api_key}", "X-Title": "tg-rag (AI Engineering HW2)"})

    @staticmethod
    def _usage(d: dict) -> SimpleNamespace:
        u = d.get("usage") or {}
        return SimpleNamespace(input_tokens=u.get("prompt_tokens", 0), output_tokens=u.get("completion_tokens", 0),
                               cache_read=(u.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
                               cost=u.get("cost", 0.0))

    @staticmethod
    def _body(model: str, system: str, user: str, max_tokens: int, schema: tuple[str, dict] | None,
              stream: bool) -> dict:
        # Haiku 5.5 на OpenRouter міркує за замовчуванням, і міркування з'їдають max_tokens: на analyze
        # з лімітом 512 відповідь приходила порожньою (прогін fix2, q04/q16). Мінімальне міркування,
        # без тексту міркувань у відповіді.
        body = {"model": model, "max_tokens": max_tokens, "temperature": 0, "stream": stream,
                "usage": {"include": True}, "reasoning": {"effort": get_settings().llm_reasoning_effort, "exclude": True},
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        if schema:
            body["response_format"] = {"type": "json_schema",
                                       "json_schema": {"name": schema[0], "strict": True, "schema": schema[1]}}
        if stream:
            body["stream_options"] = {"include_usage": True}
        return body

    async def chat(self, model: str, system: str, user: str, max_tokens: int = 2048,
                   schema: tuple[str, dict] | None = None) -> tuple[str, SimpleNamespace]:
        try:
            r = await self.http.post("/chat/completions", json=self._body(model, system, user, max_tokens, schema, False))
        except httpx.HTTPError as e:
            raise RemoteUnavailable(f"OpenRouter: {type(e).__name__}: {e}") from e
        if r.status_code != 200:
            raise _remote_error(r)
        d = r.json()
        if d.get("error"):
            raise RemoteUnavailable(f"OpenRouter error: {d['error']}")
        return d["choices"][0]["message"].get("content") or "", self._usage(d)

    async def stream(self, model: str, system: str, user: str, max_tokens: int, on_usage) -> AsyncIterator[str]:
        try:
            async with self.http.stream("POST", "/chat/completions",
                                        json=self._body(model, system, user, max_tokens, None, True)) as r:
                if r.status_code != 200:
                    await r.aread()
                    raise _remote_error(r)
                async for line in r.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    d = json.loads(data)
                    if d.get("error"):
                        raise RemoteUnavailable(f"OpenRouter error: {d['error']}")
                    if d.get("usage"):
                        on_usage(self._usage(d))
                    for ch in d.get("choices") or []:
                        if text := (ch.get("delta") or {}).get("content"):
                            yield text
        except httpx.HTTPError as e:
            raise RemoteUnavailable(f"OpenRouter: {type(e).__name__}: {e}") from e


class LocalLLM:
    """Резервна локальна модель через Ollama /api/chat."""

    def __init__(self, base_url: str, model: str, timeout: float) -> None:
        self.model = model
        self.usage_name = f"ollama:{model}"
        self.http = httpx.AsyncClient(base_url=base_url, timeout=timeout)

    def _body(self, system: str, user: str, stream: bool, schema: dict | None = None) -> dict:
        body = {"model": self.model, "stream": stream, "think": False, "options": {"temperature": 0},
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        if schema:
            body["format"] = schema
        return body

    @staticmethod
    def _to_usage(d: dict) -> SimpleNamespace:
        return SimpleNamespace(input_tokens=d.get("prompt_eval_count", 0), output_tokens=d.get("eval_count", 0), cost=0.0)

    async def chat(self, system: str, user: str, schema: dict | None = None) -> tuple[str, SimpleNamespace]:
        r = await self.http.post("/api/chat", json=self._body(system, user, False, schema))
        r.raise_for_status()
        d = r.json()
        return d["message"]["content"], self._to_usage(d)

    async def stream(self, system: str, user: str, usage: Usage, step: str) -> AsyncIterator[str]:
        async with self.http.stream("POST", "/api/chat", json=self._body(system, user, True)) as r:
            r.raise_for_status()
            async for line in r.aiter_lines():
                if not line:
                    continue
                d = json.loads(line)
                if d.get("error"):
                    raise httpx.HTTPError(d["error"])
                if text := d.get("message", {}).get("content"):
                    yield text
                if d.get("done"):
                    usage.add(step, self.usage_name, self._to_usage(d))


class LLM:
    def __init__(self) -> None:
        s = self.s = get_settings()
        self.remote = OpenRouterLLM(s.openrouter_api_key, s.openrouter_url, s.llm_timeout) if s.openrouter_api_key else None
        self.local = LocalLLM(s.local_llm_url, s.local_llm_model, s.local_llm_timeout) if s.local_llm_model else None
        if not self.remote and not self.local:
            raise RuntimeError("Немає жодної моделі: задайте OPENROUTER_API_KEY або LOCAL_LLM_MODEL у .env")
        self._remote_down_until = 0.0

    def _use_local_now(self) -> bool:
        return self.remote is None or (self.local is not None and time.monotonic() < self._remote_down_until)

    def _remote_failed(self, e: Exception) -> bool:
        if self.local is None or not isinstance(e, RemoteUnavailable):
            return False
        log.warning("OpenRouter недоступний (%s), відповідає локальна модель %s", e, self.local.model)
        self._remote_down_until = time.monotonic() + self.s.remote_retry_after_s
        return True

    async def _parse(self, usage: Usage, step: str, model: str, system: str, user: str,
                     model_cls: type[BaseModel], max_tokens: int = 2048) -> BaseModel | None:
        if not self._use_local_now():
            try:
                text, u = await self.remote.chat(model, system, user, max_tokens, (model_cls.__name__, _schema(model_cls)))
                usage.add(step, model, u)
                return _validate(model_cls, text)
            except RemoteUnavailable as e:
                if not self._remote_failed(e):
                    raise
        text, u = await self.local.chat(system, user, model_cls.model_json_schema())
        usage.add(step, self.local.usage_name, u)
        return _validate(model_cls, text)

    async def analyze(self, question: str, history: list[dict], usage: Usage, today: str) -> QueryAnalysis:
        parts = [f"<today>{today}</today>"]
        if history:
            parts.append(f"<history>\n{_history_text(history)}\n</history>")
        parts.append(f"<message>\n{question}\n</message>")
        parsed = None
        for _ in range(2):  # зрідка провайдер повертає порожній чи обрізаний JSON: одна повторна спроба
            parsed = await self._parse(usage, "analyze", self.s.llm_fast_model, ANALYZE_SYSTEM,
                                       "\n\n".join(parts), QueryAnalysis, 1500)
            if parsed is not None:
                break
        if parsed is None:
            raise RefusedByModel("модель не повернула аналіз запиту")
        return parsed

    async def stream_answer(self, user_content: str, usage: Usage) -> AsyncIterator[str]:
        if not self._use_local_now():
            started = False
            try:
                async for text in self.remote.stream(self.s.llm_answer_model, ANSWER_SYSTEM, user_content, 2048,
                                                      lambda u: usage.add("answer", self.s.llm_answer_model, u)):
                    started = True
                    yield text
                return
            except RemoteUnavailable as e:
                # посеред стріму модель не підмінити: частину тексту вже показано
                if started or not self._remote_failed(e):
                    raise
        async for text in self.local.stream(ANSWER_SYSTEM, user_content, usage, "answer"):
            yield text

    async def complete_answer(self, user_content: str, usage: Usage, step: str = "answer_retry") -> str:
        if not self._use_local_now():
            try:
                text, u = await self.remote.chat(self.s.llm_answer_model, ANSWER_SYSTEM, user_content, 2048)
                usage.add(step, self.s.llm_answer_model, u)
                return text
            except RemoteUnavailable as e:
                if not self._remote_failed(e):
                    raise
        text, u = await self.local.chat(ANSWER_SYSTEM, user_content)
        usage.add(step, self.local.usage_name, u)
        return text

    async def judge(self, question: str, answer: str, sources: str, usage: Usage) -> JudgeResult:
        parsed = await self._parse(
            usage, "judge", self.s.llm_judge_model, JUDGE_SYSTEM,
            f"<sources>\n{sources}\n</sources>\n\n<question>{question}</question>\n\n<answer>\n{answer}\n</answer>",
            JudgeResult, 4096)
        return parsed or JudgeResult(claims=[])

    async def judge_correct(self, question: str, reference: str, answer: str, usage: Usage) -> CorrectVerdict:
        parsed = await self._parse(
            usage, "judge_correct", self.s.llm_judge_model, CORRECT_SYSTEM,
            f"<question>{question}</question>\n\n<reference>\n{reference}\n</reference>\n\n<answer>\n{answer}\n</answer>",
            CorrectVerdict, 1024)
        return parsed or CorrectVerdict(reason="суддя не повернув вердикт", correct=False)


@lru_cache(maxsize=1)
def get_llm() -> LLM:
    return LLM()

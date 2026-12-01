"""Конвеєр запиту. Видає події для SSE; остання подія done містить повний результат.

analyze (намір, переписаний запит, період, канали) -> hybrid search з фільтрами й групою доступу ->
rerank -> поріг достатності («не знаю») -> контекст у межах бюджету токенів -> стрім відповіді з
цитатами -> постперевірка чисел і ідентифікаторів (за потреби одна строга перегенерація)."""

import asyncio
import json
import re
import time
from dataclasses import dataclass, field
from datetime import date
from html import escape
from typing import AsyncIterator

from .config import get_settings
from .db import connection
from .models.llm import LLM, RefusedByModel, RemoteUnavailable, Usage, get_llm
from .normalize import extract_ids
from .prompts import (
    NO_ANSWER_MARKER,
    PROMPT_VERSION,
    REFUSAL_ABUSE,
    REFUSAL_NO_INFO,
    REFUSAL_OUT_OF_SCOPE,
    REFUSAL_UNAVAILABLE,
    STRICT_RETRY_NOTE,
)
from .retrieval import Candidate, Filters, RetrievalResult, resolve_channels, retrieve
from .verify import verify_ids, verify_numbers

CITE_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
DEFAULT_SIDES = ["hostile", "friendly", "reference"]
SIDE_LABEL = {"hostile": "ворожий канал", "friendly": "дружній канал (замасковано)", "reference": "аналітичний звіт"}


@dataclass
class ChatRequest:
    session_id: str
    message: str
    filters: Filters | None = None  # явні фільтри з UI/CLI; sides = група доступу
    history: list[dict] | None = None  # якщо None, береться з БД за session_id
    persist: bool = True
    today: str | None = None  # для відтворюваних eval: «у вересні» = вересень цього року


@dataclass
class ChatResult:
    outcome: str = "error"
    answer: str = ""
    citations: list[dict] = field(default_factory=list)
    intent: dict | None = None
    rewritten_query: str | None = None
    query_articles: list[str] = field(default_factory=list)
    retrieval: RetrievalResult | None = None
    verification: dict | None = None
    usage: Usage = field(default_factory=Usage)
    latency_ms: dict = field(default_factory=dict)
    trace_id: int | None = None
    context_ids: list[int] = field(default_factory=list)
    filters: dict | None = None


def approx_tokens(text: str) -> int:
    """Груба оцінка без токенайзера: ~3.2 символи на токен для кирилиці."""
    return int(len(text) / 3.2) + 1


def select_context(cands: list[Candidate], threshold: float, budget: int) -> list[Candidate]:
    """Фрагменти вище порогу, найкращі першими, доки не вичерпано бюджет токенів."""
    out, used = [], 0
    for c in cands:
        if (c.rerank_score or 0) < threshold * 0.5:
            continue
        t = approx_tokens(c.content)
        if out and used + t > budget:
            break
        out.append(c)
        used += t
    return out


def build_user_content(question: str, rewritten: str, candidates: list[Candidate], widened: bool) -> str:
    docs = []
    for i, c in enumerate(candidates, start=1):
        attrs = f'index="{i}" source="{escape(c.doc_title)}" side="{SIDE_LABEL.get(c.side, c.side)}"'
        if c.post_date:
            attrs += f' date="{str(c.post_date)[:10]}"'
        docs.append(f"<document {attrs}>\n{c.content}\n</document>")
    note = ""
    if widened:
        note = ("\n<note>За заданими фільтрами (період або канали) релевантних фрагментів не знайдено. "
                "Наведені фрагменти — поза цими фільтрами.</note>\n")
    return (f"<documents>\n" + "\n".join(docs) + "\n</documents>\n" + note +
            f"\n<question>{question}</question>\n<standalone_question>{rewritten}</standalone_question>")


def extract_citations(answer: str, candidates: list[Candidate]) -> list[dict]:
    used: list[int] = []
    for m in CITE_RE.finditer(answer):
        for n in m.group(1).split(","):
            idx = int(n.strip())
            if 1 <= idx <= len(candidates) and idx not in used:
                used.append(idx)
    out = []
    for idx in used:
        c = candidates[idx - 1]
        url = c.post_url or f"/pdf/{c.document_id}#page={c.page_from}"
        out.append({
            "n": idx, "document_id": c.document_id, "doc_key": c.doc_key, "title": c.doc_title,
            "section": c.section_title, "side": c.side, "channel": c.channel,
            "date": str(c.post_date)[:10] if c.post_date else None,
            "page_from": c.page_from, "page_to": c.page_to, "chunk_id": c.chunk_id, "url": url,
        })
    return out


def load_history(session_id: str, turns: int) -> list[dict]:
    with connection() as conn:
        rows = conn.execute(
            "SELECT role, content FROM messages WHERE session_id = %s ORDER BY id DESC LIMIT %s",
            (session_id, turns),
        ).fetchall()
    return list(reversed(rows))


def save_trace(req: ChatRequest, res: ChatResult) -> int:
    r = res.retrieval
    with connection() as conn, conn.transaction():
        if req.persist:
            conn.execute("INSERT INTO messages (session_id, role, content) VALUES (%s, 'user', %s)",
                         (req.session_id, req.message))
            conn.execute("INSERT INTO messages (session_id, role, content) VALUES (%s, 'assistant', %s)",
                         (req.session_id, res.answer))
        return conn.execute(
            """INSERT INTO traces (session_id, question, intent, rewritten_query, query_articles,
                                   candidates, outcome, answer, citations, verification, usage,
                                   cost_usd, latency_ms)
               VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s) RETURNING id""",
            (
                req.session_id, req.message,
                json.dumps({**(res.intent or {}), "prompt_version": PROMPT_VERSION, "filters": res.filters},
                           ensure_ascii=False),
                res.rewritten_query, res.query_articles,
                json.dumps({
                    "scoped": r.scoped, "widened": r.widened, "max_score": r.max_score,
                    "top": [c.brief() for c in r.candidates],
                    "pre_rerank": [c.brief() for c in r.pre_rerank],
                } if r else None, ensure_ascii=False, default=str),
                res.outcome, res.answer, json.dumps(res.citations, ensure_ascii=False),
                json.dumps(res.verification, ensure_ascii=False),
                json.dumps(res.usage.calls), res.usage.cost_usd, json.dumps(res.latency_ms),
            ),
        ).fetchone()["id"]


class Pipeline:
    def __init__(self, llm: LLM | None = None, threshold: float | None = None):
        self.llm = llm or get_llm()
        self.s = get_settings()
        self.threshold = self.s.rerank_threshold if threshold is None else threshold

    async def run(self, req: ChatRequest) -> AsyncIterator[dict]:
        res = ChatResult()
        t0 = time.perf_counter()

        def mark(name: str) -> None:
            res.latency_ms[name] = round((time.perf_counter() - t0) * 1000)

        def refuse(outcome: str, text: str) -> dict:
            res.outcome, res.answer = outcome, text
            return {"event": "refusal", "data": {"outcome": outcome, "text": text}}

        try:
            async for ev in self._run(req, res, mark, refuse):
                yield ev
        except RemoteUnavailable as e:
            yield {"event": "retract", "data": {}}
            yield refuse("error", REFUSAL_UNAVAILABLE)
            res.verification = {"error": f"{type(e).__name__}: {e}"}
        except RefusedByModel:
            yield {"event": "retract", "data": {}}
            yield refuse("refuse_no_info", REFUSAL_NO_INFO)

        mark("total")
        res.trace_id = await asyncio.to_thread(save_trace, req, res)
        yield {"event": "done", "data": {"trace_id": res.trace_id, "outcome": res.outcome}, "result": res}

    async def _run(self, req: ChatRequest, res: ChatResult, mark, refuse) -> AsyncIterator[dict]:
        history = req.history
        if history is None:
            history = await asyncio.to_thread(load_history, req.session_id, self.s.history_turns)

        analysis = await self.llm.analyze(req.message, history[-self.s.history_turns:], res.usage,
                                          req.today or date.today().isoformat())
        mark("analyze")
        res.intent = analysis.model_dump()
        res.rewritten_query = analysis.rewritten_query
        yield {"event": "meta", "data": {"intent": analysis.intent}}

        if analysis.intent == "abuse":
            yield refuse("refuse_abuse", REFUSAL_ABUSE)
            return
        if analysis.intent == "out_of_scope":
            yield refuse("refuse_out_of_scope", REFUSAL_OUT_OF_SCOPE)
            return

        # фільтри: явні з запиту мають пріоритет; період і канали з питання — від analyze.
        # Група доступу (sides) — лише з запиту (UI/API), модель її не розширює.
        f = req.filters or Filters()
        flt = Filters(
            sides=f.sides or DEFAULT_SIDES,
            channels=f.channels or resolve_channels(analysis.channels) or None,
            date_from=f.date_from or analysis.date_from, date_to=f.date_to or analysis.date_to,
            formats=f.formats,
        )
        res.filters = {k: v for k, v in flt.__dict__.items() if v}
        query = analysis.rewritten_query
        res.query_articles = extract_ids(f"{req.message} {query}")
        r = await asyncio.to_thread(retrieve, query, res.query_articles, flt, self.threshold)
        res.retrieval = r
        mark("retrieval")
        if r.max_score < self.threshold or not r.candidates:
            yield refuse("refuse_no_info", REFUSAL_NO_INFO)
            return
        context = select_context(r.candidates, self.threshold, self.s.context_budget_tokens)
        res.context_ids = [c.chunk_id for c in context]

        user_content = build_user_content(req.message, query, context, r.widened)
        answer, streamed, hold = "", False, len(NO_ANSWER_MARKER) + 2
        async for text in self.llm.stream_answer(user_content, res.usage):
            answer += text
            if "first_token" not in res.latency_ms:
                mark("first_token")
            if not streamed and len(answer.lstrip()) >= hold:
                if answer.lstrip().startswith(NO_ANSWER_MARKER):
                    continue
                streamed = True
                yield {"event": "token", "data": {"text": answer}}
            elif streamed:
                yield {"event": "token", "data": {"text": text}}
        mark("generation")

        if NO_ANSWER_MARKER in answer:
            if streamed:
                yield {"event": "retract", "data": {}}
            yield refuse("refuse_no_info", REFUSAL_NO_INFO)
            return

        answer, ok = await self._verify_or_retry(answer, context, user_content, res)
        mark("verify")
        if not ok:
            if streamed:
                yield {"event": "retract", "data": {}}
            yield refuse("retracted", REFUSAL_NO_INFO)
            return

        final = answer.strip()
        res.outcome, res.answer = "answer", final
        res.citations = extract_citations(final, context)
        if not streamed:
            yield {"event": "token", "data": {"text": final}}
        elif res.verification["retried"]:
            yield {"event": "retract", "data": {}}
            yield {"event": "token", "data": {"text": final}}
        yield {"event": "citations", "data": {"citations": res.citations, "widened": r.widened}}

    async def _verify_or_retry(self, answer: str, context: list[Candidate], user_content: str,
                               res: ChatResult) -> tuple[str, bool]:
        def check(text: str):
            cited = extract_citations(text, context)
            ids = {c["chunk_id"] for c in cited}
            # дата поста/звіту стоїть в атрибуті <document>, тож теж вважається джерелом
            sources = [f"{c.post_date or ''} {c.doc_title} {c.content}" for c in context if c.chunk_id in ids]
            v = verify_numbers(text, sources)
            bad_ids = verify_ids(text, sources)
            return v, bad_ids, bool(cited)

        v, bad_ids, has_cites = check(answer)
        ok = v.ok and not bad_ids and has_cites
        res.verification = {"ok": ok, "unsupported": v.unsupported, "unsupported_ids": bad_ids,
                            "has_citations": has_cites, "retried": False}
        if ok:
            return answer, True
        problems = ", ".join(v.unsupported + bad_ids) if (v.unsupported or bad_ids) else "відповідь без посилань [n]"
        retry_content = user_content + "\n\n" + STRICT_RETRY_NOTE.format(numbers=problems, marker=NO_ANSWER_MARKER)
        retry = await self.llm.complete_answer(retry_content, res.usage)
        if NO_ANSWER_MARKER in retry:
            res.verification.update(retried=True, retry_ok=False)
            return retry, False
        v2, bad2, has2 = check(retry)
        ok2 = v2.ok and not bad2 and has2
        res.verification.update(retried=True, retry_ok=ok2, retry_unsupported=v2.unsupported + bad2)
        return retry, ok2

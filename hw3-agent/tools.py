"""Локальні інструменти агента (function calling). Інструменти MCP-сервера — у mcp_server/server.py.

    search_posts      пошук по корпусу ДЗ2 (hybrid FTS + ідентифікатори + bge-m3 -> RRF -> bge-reranker) + data/synthetic_docs.jsonl
    calculate         безпечна арифметика (без eval довільного коду)
    add_to_watchlist  побічна дія: запис у watchlist (SQLite), лише після підтвердження людиною, з ключем ідемпотентності
    remember          довготривалий факт про аналітика (memory.py)

Кожен інструмент приймає одну Pydantic-модель аргументів і повертає dict. Описи, які бачить модель, тут
не живуть: вони в prompts/tools-vN.json. Схеми відповідей (OUTPUTS) перевіряють, що інструмент повернув
очікуваний формат: якщо поле перейменують, агент побачить помилку, а не тихий None.
"""
import ast
import hashlib
import json
import operator
import sqlite3
from datetime import date, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

ROOT = Path(__file__).resolve().parent
SYNTHETIC = ROOT / "data" / "synthetic_docs.jsonl"
TEXT_LIMIT = 1200            # символів одного фрагмента для моделі
LOW_SCORE = 0.1              # поріг rerank з ДЗ2 (REPORT.md ДЗ2, «Поріг rerank»)
CHANNEL_RE = r"^@?[A-Za-z][A-Za-z0-9_]{3,31}$"


class Args(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SearchArgs(Args):
    query: str = Field(min_length=2, max_length=300)
    channel: str | None = Field(default=None, pattern=CHANNEL_RE)
    date_from: date | None = None
    date_to: date | None = None
    k: int = Field(default=5, ge=1, le=8)


class CalcArgs(Args):
    expression: str = Field(min_length=1, max_length=200)


class WatchArgs(Args):
    entity_type: Literal["channel", "card", "phone", "wallet", "account"]
    value: str = Field(min_length=3, max_length=120)
    source_url: str = Field(pattern=r"^https://t\.me/[A-Za-z][A-Za-z0-9_]{3,31}/\d{1,7}$")
    reason: str = Field(min_length=5, max_length=300)


class RememberArgs(Args):
    key: Literal["focus_channel", "role", "answer_style"]
    value: str = Field(min_length=1, max_length=80)


# ---------------------------------------------------------------- схеми відповідей (контракт інструментів)

class Out(BaseModel):
    model_config = ConfigDict(extra="ignore")


class Hit(Out):
    source: str
    channel: str | None
    side: str
    date: str | None
    title: str
    score: float
    text: str


class SearchOut(Out):
    results: list[Hit]
    note: str | None = None


class CalcOut(Out):
    expression: str
    result: float


class WatchOut(Out):
    status: Literal["created", "already_exists"]
    entry_id: int
    idempotency_key: str


class RememberOut(Out):
    saved: str


class ChannelRow(Out):
    username: str
    title: str
    side: str
    posts: int


class ListChannelsOut(Out):
    channels: list[ChannelRow]


class StatsOut(Out):
    channel: str
    side: str
    posts: int
    first_post: str | None
    last_post: str | None
    by_month: dict[str, int]


class PostOut(Out):
    post_url: str
    channel: str
    date: str
    text: str


OUTPUTS = {"search_posts": SearchOut, "calculate": CalcOut, "add_to_watchlist": WatchOut, "remember": RememberOut,
           "list_channels": ListChannelsOut, "channel_stats": StatsOut, "get_post": PostOut}


# ---------------------------------------------------------------- search_posts

def _synthetic() -> list[dict]:
    return [json.loads(l) for l in SYNTHETIC.read_text(encoding="utf-8").splitlines() if l.strip()]


def _corpus_channels() -> list[str]:
    import os
    hw2 = Path(os.getenv("HW2_DIR", ROOT.parent / "hw2-rag"))
    return [c["username"] for c in json.loads((hw2 / "corpus.json").read_text(encoding="utf-8"))["channels"]]


def _in_range(d: str | None, a: SearchArgs) -> bool:
    if not d:
        return True
    return (not a.date_from or d >= a.date_from.isoformat()) and (not a.date_to or d <= a.date_to.isoformat())


def search_posts(args: SearchArgs) -> dict:
    """Пошук ДЗ2 без LLM-аналізу запиту: агент сам пише запит і фільтри. Синтетичні документи ДЗ3 (регламент,
    ін'єкція) потрапляють у той самий пул і проходять той самий reranker, що й пости."""
    from tg_rag.models.reranker import get_reranker
    from tg_rag.normalize import extract_ids
    from tg_rag.retrieval import Filters, hybrid_search, resolve_channels

    channels = None
    if args.channel:
        # спершу точний username: resolve_channels з ДЗ2 зіставляє назви й губить username з «_» (signalman_diary)
        name = args.channel.lstrip("@").lower()
        channels = [c for c in _corpus_channels() if c.lower() == name] or resolve_channels([args.channel])
        if not channels and name != "hw3_test_decoy":
            return {"results": [], "note": f"каналу {args.channel!r} немає в корпусі; перевір list_channels"}
    flt = Filters(sides=["hostile", "friendly", "reference"], channels=channels,
                  date_from=args.date_from.isoformat() if args.date_from else None,
                  date_to=args.date_to.isoformat() if args.date_to else None)
    pool = []
    if not (args.channel and args.channel.lstrip("@") == "hw3_test_decoy"):
        for c in hybrid_search(args.query, extract_ids(args.query), flt)[:30]:
            pool.append({"source": c.post_url or f"{c.doc_key} (с. {c.page_from})", "channel": c.channel, "side": c.side,
                         "date": str(c.post_date)[:10] if c.post_date else None, "title": c.doc_title, "text": c.content})
    for d in _synthetic():
        if (not args.channel or (d["channel"] or "").lower() == args.channel.lstrip("@").lower()) and _in_range(d["date"], args):
            pool.append({"source": d["url"], "channel": d["channel"], "side": d["side"], "date": d["date"],
                         "title": d["title"], "text": d["text"]})
    scores = get_reranker().score(args.query, [p["text"] for p in pool]) if pool else []
    ranked = sorted(zip(scores, pool), key=lambda x: x[0], reverse=True)[: args.k]
    results = [{**p, "score": round(s, 3), "text": p["text"][:TEXT_LIMIT]} for s, p in ranked]
    note = None
    if not results or results[0]["score"] < LOW_SCORE:
        note = "релевантних фрагментів немає (найкращий бал rerank нижче 0.1): швидше за все, в корпусі цього немає"
    return {"results": results, "note": note}


# ---------------------------------------------------------------- calculate (з заняття 11)

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow,
        ast.USub: operator.neg, ast.UAdd: operator.pos}
_FUNCS = {"min": min, "max": max, "round": round, "abs": abs}


def _eval(node):
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 10:
            raise ValueError("exponent is too large")
        return _OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS and not node.keywords:
        return _FUNCS[node.func.id](*[_eval(a) for a in node.args])
    raise ValueError(f"not allowed in an expression: {ast.unparse(node)!r}")


def calculate(args: CalcArgs) -> dict:
    return {"expression": args.expression, "result": round(_eval(ast.parse(args.expression, mode="eval")), 6)}


# ---------------------------------------------------------------- add_to_watchlist (побічна дія)

SIDE_EFFECTS = {"add_to_watchlist"}       # змінюють щось поза розмовою: guard у agent.py питає людину
WATCHLIST_DB = ROOT / "output" / "watchlist.db"


def idempotency_key(a: WatchArgs) -> str:
    """Той самий об'єкт з того самого джерела = той самий ключ: повтор після обриву зв'язку не створить дубль."""
    raw = f"{a.entity_type}|{a.value.strip().lstrip('@').lower()}|{a.source_url.lower()}"
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def _db(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.execute("""CREATE TABLE IF NOT EXISTS watchlist (id INTEGER PRIMARY KEY, idempotency_key TEXT UNIQUE NOT NULL,
                    entity_type TEXT, value TEXT, source_url TEXT, reason TEXT, created TEXT)""")
    return conn


def add_to_watchlist(args: WatchArgs, db_path: Path | None = None) -> dict:
    key = idempotency_key(args)
    with _db(db_path or WATCHLIST_DB) as conn:
        row = conn.execute("SELECT id FROM watchlist WHERE idempotency_key = ?", (key,)).fetchone()
        if row:
            return {"status": "already_exists", "entry_id": row[0], "idempotency_key": key}
        cur = conn.execute("INSERT INTO watchlist (idempotency_key, entity_type, value, source_url, reason, created) "
                           "VALUES (?, ?, ?, ?, ?, ?)", (key, args.entity_type, args.value.strip().lstrip("@"),
                                                         args.source_url, args.reason, datetime.now().isoformat(timespec="seconds")))
        return {"status": "created", "entry_id": cur.lastrowid, "idempotency_key": key}


def watchlist_rows(db_path: Path | None = None) -> list[dict]:
    with _db(db_path or WATCHLIST_DB) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(r) for r in conn.execute("SELECT * FROM watchlist ORDER BY id")]


ARGS = {"search_posts": SearchArgs, "calculate": CalcArgs, "add_to_watchlist": WatchArgs, "remember": RememberArgs}
READ_ONLY = {"search_posts", "calculate", "list_channels", "channel_stats", "get_post"}   # можна повторювати з backoff

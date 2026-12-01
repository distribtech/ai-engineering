"""Гібридний пошук: BM25-подібний FTS по лемах (uk+ru) + точний збіг ідентифікаторів + вектори -> RRF -> rerank.

Фільтри за метаданими: сторона (група доступу: hostile / friendly / reference), канал, період, формат."""

import re
from functools import lru_cache
from dataclasses import asdict, dataclass, field

from .config import get_settings
from .db import connection
from .models.embedder import get_embedder
from .models.reranker import get_reranker
from .normalize import lemmatize_query

# Службові слова, які в OR-запиті лише шумлять. Список короткий навмисно:
# ts_rank_cd і так мало важить для частих слів, а зайве видалення шкодить.
STOPWORDS = {
    "і", "й", "та", "а", "але", "в", "у", "на", "з", "із", "зі", "до", "для", "по", "про", "при",
    "чи", "що", "як", "який", "яка", "яке", "які", "це", "цей", "ця", "ці", "той", "та", "ті",
    "є", "бути", "не", "ні", "так", "же", "ж", "би", "б", "мені", "я", "ви", "він", "вона", "воно",
    "вони", "мій", "ваш", "його", "її", "їх", "тут", "там", "де", "коли", "скільки", "чому",
    "можна", "треба", "потрібно", "якщо", "або", "від", "без", "під", "над", "за", "через",
    "и", "в", "во", "не", "что", "он", "на", "с", "со", "как", "а", "то", "все", "она", "так", "его", "но",
    "да", "ты", "к", "у", "же", "вы", "за", "бы", "по", "только", "ее", "мне", "было", "вот", "от", "меня",
    "о", "из", "ему", "для", "мы", "их", "это", "который", "канал", "пост",
}


@dataclass
class Candidate:
    chunk_id: int
    document_id: int
    doc_key: str
    doc_title: str
    page_from: int
    page_to: int
    section_title: str | None
    chunk_type: str
    content: str
    side: str = ""
    channel: str | None = None
    post_url: str | None = None
    post_date: object = None
    ranks: dict = field(default_factory=dict)
    rrf: float = 0.0
    rerank_score: float | None = None

    def brief(self) -> dict:
        d = asdict(self)
        d["content"] = self.content[:200]
        d["post_date"] = str(self.post_date) if self.post_date else None
        return d


@dataclass
class RetrievalResult:
    candidates: list[Candidate]  # після rerank, top context_top_k
    pre_rerank: list[Candidate]  # після RRF, top rerank_top_n
    scoped: bool  # пошук був обмежений фільтрами метаданих
    widened: bool  # обмежений пошук нічого не дав і його розширили (на інший період/канали)
    max_score: float


@dataclass
class Filters:
    sides: list[str] | None = None  # група доступу: які сторони можна бачити
    channels: list[str] | None = None
    date_from: str | None = None  # YYYY-MM-DD включно
    date_to: str | None = None
    formats: list[str] | None = None  # html | pdf

    def any(self) -> bool:
        return bool(self.channels or self.date_from or self.date_to or self.formats)


def build_tsquery(query: str) -> str | None:
    tokens = []
    for lemma in lemmatize_query(query).split():
        if lemma in STOPWORDS or len(lemma) < 2:
            continue
        tok = re.sub(r"[^\w]", "", lemma)
        if tok and tok not in tokens:
            tokens.append(tok)
    return " | ".join(f"'{t}'" for t in tokens) or None


_SELECT = """
    SELECT c.id AS chunk_id, c.document_id, d.doc_key, d.title AS doc_title, c.page_from, c.page_to,
           c.section_title, c.chunk_type, c.content, c.side, c.channel, c.post_url, c.post_date
    FROM chunks c JOIN documents d ON d.id = c.document_id
"""


def _scope_sql(flt: "Filters | None", chunking: str, use_scope: bool = True) -> tuple[str, dict]:
    """WHERE для пошуку. Група доступу (sides) діє завжди; решта фільтрів — лише коли use_scope."""
    clauses = ["d.is_active", "(d.chunking = %(chunking)s OR d.format = 'pdf')"]
    params: dict = {"chunking": chunking}
    if flt and flt.sides:
        clauses.append("c.side = ANY(%(sides)s)")
        params["sides"] = flt.sides
    if flt and use_scope:
        if flt.channels:
            clauses.append("c.channel = ANY(%(channels)s)")
            params["channels"] = flt.channels
        if flt.formats:
            clauses.append("d.format = ANY(%(formats)s)")
            params["formats"] = flt.formats
        # період фільтрує лише пости: у звіту дата публікації не дорівнює періоду, про який він пише
        if flt.date_from:
            clauses.append("(d.format = 'pdf' OR c.post_date >= %(date_from)s::date)")
            params["date_from"] = flt.date_from
        if flt.date_to:
            clauses.append("(d.format = 'pdf' OR c.post_date < %(date_to)s::date + 1)")
            params["date_to"] = flt.date_to
    return " AND ".join(clauses), params


def hybrid_search(query: str, query_ids: list[str], flt: "Filters | None" = None, use_scope: bool = True,
                  modes: tuple[str, ...] = ("fts", "ids", "vector"), chunking: str = "post") -> list[Candidate]:
    s = get_settings()
    where, params = _scope_sql(flt, chunking, use_scope)
    lists: dict[str, list[dict]] = {}

    with connection() as conn:
        conn.execute("SET hnsw.ef_search = 100")
        tsq = build_tsquery(query)
        if "fts" in modes and tsq:
            lists["fts"] = conn.execute(
                f"""{_SELECT} WHERE {where} AND c.tsv @@ to_tsquery('simple', %(tsq)s)
                    ORDER BY ts_rank_cd(c.tsv, to_tsquery('simple', %(tsq)s), 32) DESC LIMIT %(k)s""",
                {**params, "tsq": tsq, "k": s.fts_top_k},
            ).fetchall()
        if "ids" in modes and query_ids:
            lists["ids"] = conn.execute(
                f"""{_SELECT} WHERE {where} AND c.articles_norm && %(qa)s
                    ORDER BY c.post_date DESC NULLS LAST LIMIT %(k)s""",
                {**params, "qa": query_ids, "k": s.fts_top_k},
            ).fetchall()
        if "vector" in modes:
            qvec = get_embedder().embed([query])[0]
            lists["vector"] = conn.execute(
                f"""{_SELECT} WHERE {where} ORDER BY c.embedding <=> %(v)s LIMIT %(k)s""",
                {**params, "v": qvec, "k": s.vector_top_k},
            ).fetchall()

    return rrf_merge(lists, s.rrf_k)


def rrf_merge(lists: dict[str, list[dict]], k: int) -> list[Candidate]:
    by_id: dict[int, Candidate] = {}
    for name, rows in lists.items():
        for rank, row in enumerate(rows, start=1):
            cand = by_id.get(row["chunk_id"])
            if cand is None:
                cand = by_id[row["chunk_id"]] = Candidate(**row)
            cand.ranks[name] = rank
            cand.rrf += 1.0 / (k + rank)
    return sorted(by_id.values(), key=lambda c: c.rrf, reverse=True)


def rerank(query: str, candidates: list[Candidate], top_n: int, top_k: int) -> list[Candidate]:
    pool = candidates[:top_n]
    scores = get_reranker().score(query, [c.content for c in pool])
    for c, sc in zip(pool, scores):
        c.rerank_score = sc
    return sorted(pool, key=lambda c: c.rerank_score or 0.0, reverse=True)[:top_k]


def retrieve(query: str, query_ids: list[str], flt: Filters | None = None,
             threshold: float | None = None, chunking: str = "post") -> RetrievalResult:
    """Пошук з фільтрами; якщо з фільтрами (канал/період) нічого достатньо релевантного немає,
    повторюємо без них, але в межах групи доступу, і позначаємо widened."""
    s = get_settings()
    threshold = s.rerank_threshold if threshold is None else threshold

    def run(scoped: bool) -> tuple[list[Candidate], list[Candidate]]:
        merged = hybrid_search(query, query_ids, flt, use_scope=scoped, chunking=chunking)
        return rerank(query, merged, s.rerank_top_n, s.context_top_k), merged[: s.rerank_top_n]

    if flt and flt.any():
        top, pre = run(scoped=True)
        best = max((c.rerank_score or 0.0 for c in top), default=0.0)
        # період не розширюємо: «скільки зібрали в грудні», коли корпус до жовтня, — це «немає даних»,
        # а не привід відповісти даними за інший місяць
        if best >= threshold or flt.date_from or flt.date_to:
            return RetrievalResult(top, pre, scoped=True, widened=False, max_score=best)
        top, pre = run(scoped=False)
        best = max((c.rerank_score or 0.0 for c in top), default=0.0)
        return RetrievalResult(top, pre, scoped=True, widened=True, max_score=best)

    top, pre = run(scoped=False)
    best = max((c.rerank_score or 0.0 for c in top), default=0.0)
    return RetrievalResult(top, pre, scoped=False, widened=False, max_score=best)


def _fold_name(s: str) -> str:
    return re.sub(r"[^a-zа-яёіїєґ0-9]+", " ", s.lower().replace("ё", "е")).strip()


@lru_cache(maxsize=1)
def _channels() -> tuple[tuple[str, str], ...]:
    with connection() as conn:
        rows = conn.execute(
            "SELECT DISTINCT channel, split_part(title, ' — ', 1) AS title FROM documents "
            "WHERE is_active AND channel IS NOT NULL").fetchall()
    return tuple((r["channel"], _fold_name(r["title"])) for r in rows)


def resolve_channels(names: list[str]) -> list[str]:
    """Як канал назвав користувач («Умельцы Фронту Краснодар», «@uavdev», «Дневник связиста») ->
    username каналів корпусу. Невідомі назви відкидаємо: краще шукати без фільтра, ніж нічого не знайти."""
    out: list[str] = []
    for raw in names:
        n = _fold_name(raw.lstrip("@"))
        if not n:
            continue
        for username, title in _channels():
            words = [w for w in n.split() if len(w) > 3]
            if n == username.lower() or n in title or title in n or (words and sum(w in title for w in words) >= max(1, len(words) - 1)):
                if username not in out:
                    out.append(username)
    return out

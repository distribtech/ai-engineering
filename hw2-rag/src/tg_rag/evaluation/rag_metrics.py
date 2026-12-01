"""Метрики RAG за id і сторінками (розділ 5): чи знайдено, чи дійшло до промпту, чи процитовано.

Усі детерміновані: порівнюємо документ і сторінку з expected.sources, без LLM."""

from ..db import connection

def _hit(doc_key: str, page_from: int, page_to: int, s: dict) -> bool:
    # порожній pages = будь-який пост/сторінка документа (напр. реквізити, що повторюються в кожному пості)
    return s["doc"] == doc_key and (not s["pages"] or any(page_from <= p <= page_to for p in s["pages"]))


def source_hit(doc_key: str, page_from: int, page_to: int, sources: list[dict]) -> bool:
    return any(_hit(doc_key, page_from, page_to, s) for s in sources)


def recall(cands, sources: list[dict], match_any: bool = False) -> float:
    """Частка очікуваних джерел (документ + сторінка/пост), що потрапили в кандидатів.
    match_any: досить будь-якого з джерел (той самий факт у кількох документах)."""
    if not sources:
        return 0.0
    found = sum(any(_hit(c.doc_key, c.page_from, c.page_to, s) for c in cands) for s in sources)
    if match_any:
        return float(found > 0)
    return found / len(sources)


def chunk_texts(ids: list[int]) -> list[str]:
    if not ids:
        return []
    with connection() as conn:
        return [r["content"] for r in conn.execute(
            "SELECT content FROM chunks WHERE id = ANY(%s)", (ids,)).fetchall()]


def chunk_texts_ordered(ids: list[int]) -> list[str]:
    """Тексти фрагментів у тому самому порядку, що й ids (chunk_texts порядок не гарантує)."""
    if not ids:
        return []
    with connection() as conn:
        rows = {r["id"]: r["content"] for r in conn.execute(
            "SELECT id, content FROM chunks WHERE id = ANY(%s)", (ids,)).fetchall()}
    return [rows.get(i, "") for i in ids]

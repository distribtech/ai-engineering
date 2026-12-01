"""rag bench: якість пошуку без LLM на питаннях тестсету з відомими джерелами.

Для кожної конфігурації рахуємо recall@5, recall@10 (частка очікуваних джерел у top-k) і MRR
(1 / позиція першого правильного фрагмента). Конфігурації:
  vector           лише bge-m3
  bm25             лише FTS по лемах + точний збіг ідентифікаторів
  hybrid           обидва списки, злиті RRF
  hybrid+rerank    RRF -> bge-reranker-v2-m3 (так працює система)
  fixed+rerank     те саме, але індекс з фіксованими шматками по 2400 символів (базова лінія chunking)
Питання беруться як є, без переписування LLM: міряємо саме пошук."""

import json
import time
from pathlib import Path

from .config import get_settings
from .db import connection
from .evaluation.case import fold
from .evaluation.rag_metrics import recall, source_hit
from .normalize import extract_ids
from .retrieval import Filters, hybrid_search, rerank

CONFIGS = [
    ("vector", ("vector",), False, "post"),
    ("bm25", ("fts", "ids"), False, "post"),
    ("hybrid", ("fts", "ids", "vector"), False, "post"),
    ("hybrid+rerank", ("fts", "ids", "vector"), True, "post"),
    ("fixed+rerank", ("fts", "ids", "vector"), True, "fixed"),
]


def _metrics(cands, exp: dict) -> dict:
    sources, any_ = exp["sources"], exp.get("match") == "any"
    hits = [source_hit(c.doc_key, c.page_from, c.page_to, sources) for c in cands]
    rank = next((i for i, h in enumerate(hits, 1) if h), None)
    # fact@5: усі ключові факти є в тексті top-5. Це чесніше для порівняння chunking, ніж «документ +
    # id поста»: фіксований шматок «накриває» діапазон постів, але може розрізати сам факт.
    facts = exp.get("key_facts") or []
    text = fold(" ".join(c.content for c in cands[:5]))
    fact5 = float(all(fold(f) in text for f in facts)) if facts else None
    return {"r5": recall(cands[:5], sources, any_), "r10": recall(cands[:10], sources, any_),
            "mrr": 1 / rank if rank else 0.0, "rank": rank, "fact5": fact5,
            "ctx_chars": sum(len(c.content) for c in cands[:5])}


def run_bench(questions: Path, out: Path) -> str:
    s = get_settings()
    items = [json.loads(x) for x in questions.read_text().splitlines() if x.strip()]
    items = [it for it in items if it["expected"]["behavior"] == "answer" and it["expected"].get("sources")
             and it.get("retrieval_bench", True)]
    with connection() as conn:
        has_fixed = conn.execute("SELECT 1 FROM documents WHERE chunking = 'fixed' AND is_active LIMIT 1").fetchone()
    rows, per_q = [], {}
    for name, modes, use_rerank, chunking in CONFIGS:
        if chunking == "fixed" and not has_fixed:
            continue
        agg = {"r5": [], "r10": [], "mrr": [], "fact5": [], "ctx_chars": []}
        t0 = time.perf_counter()
        for it in items:
            f = it.get("filters") or {}
            flt = Filters(sides=f.get("sides"), channels=f.get("channels"), date_from=f.get("date_from"),
                          date_to=f.get("date_to")) if f else None
            q = it.get("search_query") or it["question"]
            cands = hybrid_search(q, extract_ids(q), flt, modes=modes, chunking=chunking)
            cands = rerank(q, cands, s.rerank_top_n, 10) if use_rerank else cands[:10]
            m = _metrics(cands, it["expected"])
            for k in agg:
                if m[k] is not None:
                    agg[k].append(m[k])
            per_q.setdefault(it["id"], {})[name] = m["rank"]
        n = len(items)
        avg = lambda k: sum(agg[k]) / max(1, len(agg[k]))  # noqa: E731
        rows.append((name, avg("r5"), avg("r10"), avg("mrr"), avg("fact5"), avg("ctx_chars") / 3.2,
                     (time.perf_counter() - t0) / n * 1000))
    lines = [f"# Якість пошуку (`rag bench`), {len(items)} питань з відомим джерелом", "",
             "| Конфігурація | recall@5 | recall@10 | MRR | fact@5 | токенів у top-5 | мс/запит |",
             "|---|---|---|---|---|---|---|"]
    lines += [f"| {r[0]} | {r[1]:.2f} | {r[2]:.2f} | {r[3]:.2f} | {r[4]:.2f} | {r[5]:.0f} | {r[6]:.0f} |" for r in rows]
    names = [r[0] for r in rows]
    lines += ["", "Позиція першого правильного фрагмента (— = не в top-10):", "",
              "| id | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for qid, ranks in per_q.items():
        lines.append(f"| {qid} | " + " | ".join(str(ranks.get(n) or "—") for n in names) + " |")
    text = "\n".join(lines) + "\n"
    out.write_text(text)
    return text

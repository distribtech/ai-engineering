"""Індексація корпусу: пости каналів (HTML) + аналітичні PDF.

  1. пости: ворожі — з сирого HTML (data/raw/docs), дружні — лише вже замасковані
     (data/processed/friendly_posts.jsonl, готує `rag mask`);
  2. дедуплікація по всьому корпусу (точний хеш + MinHash), найраніший пост лишається;
  3. chunk (пост або фіксований розмір для порівняння) -> embedding -> запис документа однією транзакцією;
  4. PDF: розбір зі структурою (заголовки, абзаци, таблиці), прибирання колонтитулів і
     повторюваних банерів сайтів, chunk за розділами.

Незмінений документ (той самий хеш вмісту після дедуплікації) пропускається."""

import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from ..config import get_settings
from ..db import connection
from ..models.embedder import get_embedder
from ..normalize import extract_ids, lemmatize
from .chunk import Chunk, chunk_elements, chunk_fixed, chunk_posts
from .dedup import dedup
from .parse import parse_pdf
from .telegram import Post, channel_title, parse_document


@dataclass
class IngestStats:
    doc_key: str
    status: str  # indexed | skipped | reindexed | missing
    version: int = 0
    pages: int = 0
    chunks: int = 0
    ocr_pages: int = 0
    ocr_rejected: int = 0


def data_dir() -> Path:
    return get_settings().data_dir


def load_manifest() -> list[dict]:
    path = data_dir() / "manifest.jsonl"
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def friendly_posts_path() -> Path:
    return data_dir() / "processed" / "friendly_posts.jsonl"


def load_posts(manifest: list[dict]) -> tuple[list[Post], dict[str, str]]:
    """Усі пости корпусу + назви каналів. Дружні — тільки замасковані."""
    posts: list[Post] = []
    titles: dict[str, str] = {}
    friendly = {}
    fp = friendly_posts_path()
    if fp.exists():
        for line in fp.read_text().splitlines():
            if line.strip():
                d = json.loads(line)
                friendly.setdefault(d["doc_key"], []).append(Post(**d))
    for m in manifest:
        titles[m["channel"]] = m["title"].rsplit(" — ", 1)[0]
        if m["side"] == "friendly":
            posts += friendly.get(m["doc_id"], [])
            continue
        path = data_dir().parent / m["path"]
        if path.exists():
            html = path.read_text()
            titles[m["channel"]] = channel_title(html) or titles[m["channel"]]
            posts += parse_document(html, m["channel"], m["side"], m["doc_id"])
            continue
        # чистий checkout (CI): документа «канал × місяць» немає, але є сирі сторінки з manifest
        seen = set()
        for page in m.get("source_pages", []):
            pp = data_dir() / "raw" / "html" / m["channel"] / page
            if not pp.exists():
                continue
            html = pp.read_text()
            titles[m["channel"]] = channel_title(html) or titles[m["channel"]]
            for p in parse_document(html, m["channel"], m["side"], m["doc_id"]):
                if p.date[:7] == m["period"] and p.post_id not in seen:
                    seen.add(p.post_id)
                    posts.append(p)
    posts.sort(key=lambda p: (p.date, p.channel, p.post_id))
    return posts, titles


def embed_cached(texts: list[str]) -> list:
    """Embeddings з дисковим кешем за sha256 тексту (data/raw/emb_cache): повторна індексація
    незмінених фрагментів і CI з actions/cache не рахують bge-m3 заново."""
    import numpy as np

    if not texts:
        return []
    cache = data_dir() / "raw" / "emb_cache"
    keys = [hashlib.sha256(f"{get_settings().embedding_model}\0{t}".encode()).hexdigest() for t in texts]
    out: list = [None] * len(texts)
    todo = []
    for i, k in enumerate(keys):
        f = cache / k[:2] / f"{k}.npy"
        if f.exists():
            out[i] = np.load(f)
        else:
            todo.append(i)
    if todo:
        vecs = get_embedder().embed([texts[i] for i in todo])
        for i, v in zip(todo, vecs):
            f = cache / keys[i][:2] / f"{keys[i]}.npy"
            f.parent.mkdir(parents=True, exist_ok=True)
            np.save(f, v.astype("float32"))
            out[i] = v
    return out


def _hash_chunks(chunks: list[Chunk]) -> str:
    return hashlib.sha256("\n\0".join(c.content for c in chunks).encode()).hexdigest()


def _write_document(meta: dict, chunks: list[Chunk], digest: str, page_count: int, force: bool,
                    chunking: str) -> IngestStats:
    with connection() as conn:
        current = conn.execute(
            "SELECT id, version, content_hash FROM documents WHERE doc_key = %s AND chunking = %s AND is_active",
            (meta["doc_key"], chunking)).fetchone()
    if current and current["content_hash"] == digest and not force:
        return IngestStats(meta["doc_key"], "skipped", current["version"], page_count, len(chunks))
    vectors = embed_cached([c.content for c in chunks])
    with connection() as conn, conn.transaction():
        version = 1
        if current:
            conn.execute("UPDATE documents SET is_active = FALSE WHERE id = %s", (current["id"],))
            version = current["version"] + 1
        doc_id = conn.execute(
            """INSERT INTO documents (doc_key, file_name, title, source_url, format, side, channel, period,
                                      published, content_hash, version, storage_path, page_count, chunking)
               VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s) RETURNING id""",
            (meta["doc_key"], meta["file_name"], meta["title"], meta.get("source_url"), meta["format"],
             meta["side"], meta.get("channel"), meta.get("period"), meta.get("published"), digest, version,
             meta["storage_path"], page_count, chunking),
        ).fetchone()["id"]
        with conn.cursor() as cur:
            cur.executemany(
                """INSERT INTO chunks (document_id, chunk_index, page_from, page_to, section_title, chunk_type,
                                       side, channel, post_date, post_url, content, content_lemmas,
                                       articles_norm, embedding, content_hash)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)""",
                [(doc_id, i, c.page_from, c.page_to, c.section_title, c.chunk_type, meta["side"],
                  meta.get("channel"), getattr(c, "post", None) and c.post.date or meta.get("published"),
                  getattr(c, "post", None) and c.post.url, c.content, lemmatize(c.content),
                  extract_ids(c.body), vec, hashlib.sha256(c.content.encode()).hexdigest())
                 for i, (c, vec) in enumerate(zip(chunks, vectors))],
            )
    return IngestStats(meta["doc_key"], "reindexed" if current else "indexed", version, page_count, len(chunks))


def ingest_channels(force: bool = False, chunking: str = "post") -> tuple[list[IngestStats], dict]:
    s = get_settings()
    manifest = load_manifest()
    posts, titles = load_posts(manifest)
    unique, dups = dedup(posts, s.near_dup_threshold)
    with connection() as conn, conn.transaction():
        conn.execute("DELETE FROM duplicates")
        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO duplicates (doc_key, post_id, post_url, kind, original, similarity) VALUES (%s,%s,%s,%s,%s,%s)",
                [(d["post"].doc_key, d["post"].post_id, d["post"].url, d["kind"], d["original"].url, d["similarity"])
                 for d in dups])
    by_doc: dict[str, list[Post]] = {}
    for p in unique:
        by_doc.setdefault(p.doc_key, []).append(p)
    stats = []
    for m in manifest:
        doc_posts = by_doc.get(m["doc_id"], [])
        if not doc_posts:
            stats.append(IngestStats(m["doc_id"], "missing"))
            continue
        title = titles.get(m["channel"], m["channel"])
        chunks = chunk_fixed(doc_posts, title) if chunking == "fixed" else chunk_posts(doc_posts, title)
        meta = {"doc_key": m["doc_id"], "file_name": Path(m["path"]).name, "title": m["title"],
                "source_url": m["source"], "format": "html", "side": m["side"], "channel": m["channel"],
                "period": m["period"], "published": f"{m['period']}-01", "storage_path": m["path"]}
        stats.append(_write_document(meta, chunks, _hash_chunks(chunks), len(doc_posts), force, chunking))
    dedup_stats = {"posts_total": len(posts), "unique": len(unique),
                   "exact_duplicates": sum(d["kind"] == "exact" for d in dups),
                   "near_duplicates": sum(d["kind"] == "near" for d in dups)}
    return stats, dedup_stats


def ingest_pdfs(force: bool = False) -> list[IngestStats]:
    pdf_dir = data_dir() / "raw" / "pdf"
    stats = []
    for m in json.loads((data_dir() / "pdf_manifest.json").read_text()):
        path = pdf_dir / m["file"]
        if not path.exists():
            stats.append(IngestStats(m["doc_key"], "missing"))
            continue
        parsed = parse_pdf(str(path))
        # PDF, роздруковані з сайтів, містять банери посеред сторінки («Get Started…», «Subscribe»):
        # короткий абзац, що повторюється в документі тричі й більше, — boilerplate
        counts = Counter(e.text for e in parsed.elements if e.kind != "table" and len(e.text) < 200)
        elements = [e for e in parsed.elements if e.kind == "table" or counts[e.text] < 3]
        chunks = chunk_elements(elements, m["title"])
        meta = {"doc_key": m["doc_key"], "file_name": m["file"], "title": m["title"], "source_url": m["url"],
                "format": "pdf", "side": "reference", "period": m["published"][:4], "published": m["published"],
                "storage_path": str(path.relative_to(data_dir().parent))}
        st = _write_document(meta, chunks, hashlib.sha256(path.read_bytes()).hexdigest(), parsed.page_count,
                             force, "section")
        st.ocr_pages = len(parsed.ocr_pages)
        st.ocr_rejected = sum(not p.accepted for p in parsed.ocr_pages)
        stats.append(st)
    return stats


def build_friendly(use_llm: bool = True) -> dict:
    """rag mask: сирі дружні документи -> замасковані пости в data/processed/friendly_posts.jsonl."""
    from .mask import EntityFinder, mask_post_text

    finder = EntityFinder(data_dir() / "raw" / "mask_cache.jsonl") if use_llm else None
    out, masked_items = [], 0
    for m in load_manifest():
        if m["side"] != "friendly":
            continue
        path = data_dir().parent / m["path"]
        if not path.exists():
            raise SystemExit(f"немає {path}: спершу scripts/fetch_html.py і scripts/build_corpus.py")
        for p in parse_document(path.read_text(), m["channel"], "friendly", m["doc_id"]):
            p.text, found = mask_post_text(p.text, finder)
            if p.forwarded_from:
                p.forwarded_from, _ = mask_post_text(p.forwarded_from, None)
            masked_items += len(found)
            out.append(p.to_dict())
    path = friendly_posts_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(d, ensure_ascii=False) + "\n" for d in out))
    return {"posts": len(out), "masked": masked_items, "llm_calls": finder.calls if finder else 0}

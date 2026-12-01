"""Збирає з сирих сторінок t.me документи «канал × місяць» і manifest.

Документ — HTML-файл data/raw/docs/<канал>_<YYYY-MM>.html: «шапка» каналу та розмітка першої
сторінки (як її віддає Telegram), а в стрічці лише пости цього місяця, без повторів, за id.
Очищення від boilerplate свідомо НЕ робимо тут: це крок ingestion.

manifest (data/manifest.jsonl, у git): ідентифікатор, сторона, період, кількість постів,
sha256 документа і sha256 текстів постів (для дедуплікації без доступу до сирих файлів).

    python scripts/build_corpus.py
"""
import copy
import hashlib
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT / "corpus.json").read_text())
sys.path.insert(0, str((ROOT / CFG["collector_output"]).resolve().parent))
from scraper import parse_page  # noqa: E402

HTML_DIR = ROOT / "data" / "raw" / "html"
DOC_DIR = ROOT / "data" / "raw" / "docs"
MANIFEST = ROOT / "data" / "manifest.jsonl"


def sha256(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def build_channel(ch: dict) -> list[dict]:
    name, side = ch["username"], ch["side"]
    p_from, p_to = CFG["period"]["from"], CFG["period"]["to"]
    pages = sorted((HTML_DIR / name).glob("before_*.html"), key=lambda p: -int(p.stem.split("_")[1]))
    if not pages:
        print(f"@{name}: немає сторінок, спершу fetch_html.py")
        return []

    msgs: dict[int, tuple] = {}  # id -> (div, post, сторінка)
    template, info = None, None
    for page in pages:
        html = page.read_text()
        soup = BeautifulSoup(html, "html.parser")
        if template is None:
            template = soup
            info, _ = parse_page(html, name)
        parsed = {p["id"]: p for p in parse_page(html, name)[1]}
        for div in soup.select("div.tgme_widget_message[data-post]"):
            pid = int(div["data-post"].split("/")[-1])
            post = parsed.get(pid)
            if post and post["date"] and p_from <= post["date"][:10] <= p_to and pid not in msgs:
                wrap = div.find_parent(class_="tgme_widget_message_wrap") or div
                msgs[pid] = (wrap, post, page.name)

    by_month = defaultdict(list)
    for pid, item in msgs.items():
        by_month[item[1]["date"][:7]].append((pid, item))

    rows = []
    DOC_DIR.mkdir(parents=True, exist_ok=True)
    for month, items in sorted(by_month.items()):
        items.sort()
        doc = BeautifulSoup(str(template), "html.parser")
        feed = doc.select_one(".tgme_channel_history") or doc.body
        for w in feed.select(".tgme_widget_message_wrap"):
            w.decompose()
        for _, (wrap, _, _) in items:
            feed.append(copy.copy(wrap))
        html = str(doc)
        doc_id = f"{name}_{month}"
        path = DOC_DIR / f"{doc_id}.html"
        path.write_text(html)
        posts = [it[1] for _, it in items]
        rows.append({
            "doc_id": doc_id,
            "title": f"{info['title'] or name} — {month}",
            "channel": name,
            "source": f"https://t.me/s/{name}",
            "side": side,
            "format": "html",
            "period": month,
            "date_from": posts[0]["date"][:10],
            "date_to": posts[-1]["date"][:10],
            "posts": len(posts),
            "post_ids": [posts[0]["id"], posts[-1]["id"]],
            "chars": sum(len(p["text"]) for p in posts),
            "sha256": sha256(html),
            "content_sha256": sha256("\n\n".join(p["text"] for p in posts)),
            "source_pages": sorted({it[2] for _, it in items}),
            "path": str(path.relative_to(ROOT)),
        })
    return rows


def main() -> None:
    rows = [r for ch in CFG["channels"] for r in build_channel(ch)]
    built = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with open(MANIFEST, "w") as f:
        for r in rows:
            f.write(json.dumps({**r, "built_at": built}, ensure_ascii=False) + "\n")
    by_side = defaultdict(lambda: [0, 0])
    for r in rows:
        by_side[r["side"]][0] += 1
        by_side[r["side"]][1] += r["posts"]
    print(f"документів: {len(rows)}; " + "; ".join(f"{s}: {d} док., {p} постів" for s, (d, p) in by_side.items()))


if __name__ == "__main__":
    main()

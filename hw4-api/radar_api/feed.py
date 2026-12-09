"""Стрічка «Радару»: пости обох сторін з Collector, живий збір нових, детерміновані категорії для трендів.

    uv run python -m radar_api.feed load            # пости з tools/tg-collector/output з FEED_FROM (01.08.2026) → output/radar.db
    uv run python -m radar_api.feed collect uavdev  # докачати нові пости каналу з t.me/s (те саме робить кнопка в UI)
    uv run python -m radar_api.feed stats

Сховище — SQLite output/radar.db (не в git: там сирі тексти). Файли Collector не змінюються: нові пости пишемо лише сюди.
Дружні тексти в UI й до моделі не потрапляють: для них рахуються лише категорії (словники, без LLM).
"""
import json
import os
import re
import sqlite3
import sys
from collections import Counter
from datetime import date, datetime, timedelta
from pathlib import Path

from radar_api.config import ROOT

COLLECTOR = Path(os.getenv("COLLECTOR_DIR", ROOT.parent / "tools" / "tg-collector"))
DB = Path(os.getenv("RADAR_DB", ROOT / "output" / "radar.db"))
FEED_FROM = os.getenv("FEED_FROM", "2026-08-01")
MIN_CHARS = 80                     # коротші («+», «Channel photo updated», підпис під відео) — шум

# Категорії потреб: основи слів російською й українською. Детерміновано, без LLM — тренд має бути відтворюваним.
CATEGORIES = {
    "дрони": r"дрон|fpv|фпв|бпла|бпак|квадрокоптер|коптер|mavic|мавик|мавік|autel|matrice|крыло|крило|ударн\w* бп|камикадз",
    "РЕБ/РЕР": r"\bрэб|\bреб\b|\bрер\b|глушилк|подавител|антидрон|детектор\w* дрон|купол|окоп\w* рэб|сканер частот|bulat|булат",
    "зв'язок": r"связ|зв'яз|рация|рации|раці|радиостанц|mikrotik|роутер|starlink|старлинк|антенн|mesh|ретранслятор|baofeng|motorola",
    "оптоволокно": r"оптоволок|волокн|катушк|котушк|скалыват|скалюва|рефлектометр",
    "оптика й тепловізори": r"тепловиз|тепловіз|прицел|приціл|ночник|\bпнв\b|монокуляр|бинокл|дальномер|далекомір",
    "транспорт": r"\bавто\b|автомоб|машин|пикап|пікап|буханк|уаз|нива|квадроцикл|мотоцикл|багги|багі|эвакуац\w* машин",
    "медицина": r"аптечк|турникет|жгут|медицин|перевяз|перев'яз|носилк|гемостат|тактическ\w* медиц",
    "енергетика": r"генератор|ecoflow|экофлоу|акб\b|аккумулятор|акумулятор|инвертор|інвертор|павербанк|powerbank|солнечн\w* панел",
    "спорядження": r"бронежилет|шлем|каск|разгрузк|спальник|форм[аы] |берц|плитоноск|тактическ\w* перчат",
}
FUNDRAISING = r"сбор|збір|збор|донат|задонат|реквизит|реквізит|карт[аеуы]\b|перевод|переказ|\d[\d\s]*(₽|руб|грн|usdt|\$)|собрали|зібрали|закрыли|закрили"
_CAT = {k: re.compile(v, re.I) for k, v in CATEGORIES.items()}
_FUND = re.compile(FUNDRAISING, re.I)


def categorize(text: str) -> list[str]:
    return [k for k, rx in _CAT.items() if rx.search(text or "")]


def is_fundraising(text: str) -> bool:
    return bool(_FUND.search(text or ""))


SCHEMA = """
CREATE TABLE IF NOT EXISTS channels (username TEXT PRIMARY KEY, title TEXT, side TEXT, folder TEXT, subscribers TEXT);
CREATE TABLE IF NOT EXISTS posts (
    url TEXT PRIMARY KEY, channel TEXT, side TEXT, post_id INTEGER, date TEXT, text TEXT, views TEXT,
    forwarded_from TEXT, chars INTEGER, categories TEXT, fundraising INTEGER, source TEXT, added TEXT);
CREATE INDEX IF NOT EXISTS posts_date ON posts(date);
CREATE INDEX IF NOT EXISTS posts_channel ON posts(channel, post_id);
CREATE TABLE IF NOT EXISTS judged (
    url TEXT PRIMARY KEY, importance INTEGER, category TEXT, novel_claim INTEGER, entities TEXT, why TEXT,
    amount TEXT, judge TEXT, model TEXT, usd REAL, at TEXT);
CREATE TABLE IF NOT EXISTS entities (
    key TEXT PRIMARY KEY, name TEXT, kind TEXT, first_seen TEXT, first_url TEXT, mentions INTEGER,
    channels TEXT, seen_before_window INTEGER);
CREATE TABLE IF NOT EXISTS labels (
    url TEXT, annotator TEXT, importance INTEGER, novel INTEGER, note TEXT, at TEXT, PRIMARY KEY (url, annotator));
"""


def db(path: Path | None = None) -> sqlite3.Connection:
    path = path or DB                            # під час виклику: тести підміняють feed.DB
    path.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(path, timeout=30)
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA journal_mode=WAL")        # читачі (API) не чекають на запис судді
    c.execute("PRAGMA busy_timeout=30000")
    c.executescript(SCHEMA)
    return c


def collector_channels() -> list[dict]:
    return json.loads((COLLECTOR / "config.json").read_text(encoding="utf-8"))["channels"]


def channel_file(ch: dict) -> Path:
    return COLLECTOR / "output" / ch["folder"] / ch["username"] / "posts.jsonl"


def post_row(ch: dict, p: dict, source: str) -> tuple | None:
    text = (p.get("text") or "").strip()
    if not p.get("date") or len(text) < MIN_CHARS:
        return None
    return (p["url"], ch["username"], ch.get("side", "unknown"), p["id"], p["date"][:19].replace("T", " "), text,
            p.get("views"), p.get("forwarded_from"), len(text), json.dumps(categorize(text), ensure_ascii=False),
            int(is_fundraising(text)), source, datetime.now().isoformat(timespec="seconds"))


INSERT = "INSERT OR IGNORE INTO posts VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)"


def load(since: str = FEED_FROM) -> Counter:
    c, n = db(), Counter()
    for ch in collector_channels():
        c.execute("INSERT OR REPLACE INTO channels VALUES (?,?,?,?,?)",
                  (ch["username"], ch.get("title"), ch.get("side", "unknown"), ch.get("folder"), ch.get("subscribers")))
        f = channel_file(ch)
        if not f.exists():
            continue
        rows = []
        for line in f.open(encoding="utf-8"):
            p = json.loads(line)
            if (p.get("date") or "") >= since:
                r = post_row(ch, p, "collector")
                if r:
                    rows.append(r)
        before = c.total_changes
        c.executemany(INSERT, rows)
        n[ch.get("side", "unknown")] += c.total_changes - before
    c.commit()
    return n


def history_text(until: str = FEED_FROM, side: str = "hostile") -> str:
    """Уся історія ворожих каналів до початку вікна одним рядком (нижній регістр): «чи траплялась сутність раніше»
    — це `name in history`, швидко на рівні C навіть для сотень мегабайт."""
    parts = []
    for ch in collector_channels():
        if ch.get("side") != side or not channel_file(ch).exists():
            continue
        for line in channel_file(ch).open(encoding="utf-8"):
            p = json.loads(line)
            if p.get("date") and p["date"] < until and p.get("text"):
                parts.append(p["text"].lower())
    return "\n".join(parts)


# ---------------------------------------------------------------- живий збір з t.me/s

def _scraper():
    path = str(COLLECTOR)
    if path not in sys.path:
        sys.path.insert(0, path)
    import scraper   # noqa: PLC0415 — модуль Collector, без його Flask-застосунку
    return scraper


def collect(channel: str, max_pages: int = 5, log=print) -> dict:
    """Нові пости каналу після останнього відомого id: сторінки t.me/s/<канал>?before=… від найновішої назад."""
    tg = _scraper()
    c = db()
    ch = c.execute("SELECT * FROM channels WHERE username=?", (channel,)).fetchone()
    if not ch:
        raise ValueError(f"каналу {channel} немає в списку Collector")
    known = c.execute("SELECT MAX(post_id) FROM posts WHERE channel=?", (channel,)).fetchone()[0] or 0
    f = tg.Fetcher(delay=1.0, log=log)
    before, got, pages = None, [], 0
    while pages < max_pages:
        _, posts = f.page(channel, before=before)
        pages += 1
        fresh = [p for p in posts if p["id"] > known]
        got += fresh
        if not posts or len(fresh) < len(posts):
            break
        before = min(p["id"] for p in posts)
    rows = [r for r in (post_row(dict(ch), p, "live") for p in got) if r]
    before_n = c.total_changes
    c.executemany(INSERT, rows)
    c.commit()
    added = c.total_changes - before_n
    return {"channel": channel, "pages": pages, "fetched": len(got), "added": added,
            "newest": max((p["date"] or "")[:10] for p in got) if got else None,
            "new_urls": [r[0] for r in rows][:200]}


def stats() -> dict:
    c = db()
    by = c.execute("SELECT side, COUNT(*), MIN(date), MAX(date) FROM posts GROUP BY side").fetchall()
    return {r[0]: {"posts": r[1], "from": r[2][:10], "to": r[3][:10]} for r in by}


def week_of(d: str) -> str:
    x = date.fromisoformat(d[:10])
    return (x - timedelta(days=x.weekday())).isoformat()


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "stats"
    if cmd == "load":
        print(dict(load()))
    elif cmd == "collect":
        print(json.dumps(collect(sys.argv[2]), ensure_ascii=False)[:500])
    print(json.dumps(stats(), ensure_ascii=False))

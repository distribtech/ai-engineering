"""MCP-сервер «osint-registry»: реєстр каналів корпусу ДЗ2 і повні тексти постів. Лише читання.

Агент (agent.py) запускає його як підпроцес і говорить JSON-RPC через stdin/stdout:
    ANALYST_GROUP=osint-analyst python mcp_server/server.py
Ніяких print(): stdout належить протоколу, логи йдуть у stderr.

Обмеження на сервері, а не в промпті агента:
- дані — лише data/chunks.jsonl ДЗ2 і corpus.json, прочитані при старті; жодного SQL, shell чи читання файлів
  за шляхом з аргументів;
- аргументи перевіряє схема (username каналу, місяць корпусу, URL поста t.me);
- група доступу задається тим, хто запускає сервер (ANALYST_GROUP), а не моделлю. Група osint-analyst бачить
  повні тексти лише ворожих каналів; дружні канали в ДЗ2 доступні тільки замаскованими через пошук, тому
  get_post для них повертає «403 немає доступу».
"""
import json
import logging
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Annotated, Literal

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp_types import ToolAnnotations
from pydantic import Field

ROOT = Path(__file__).resolve().parent.parent
HW2 = Path(os.getenv("HW2_DIR", ROOT.parent / "hw2-rag"))
logging.basicConfig(stream=sys.stderr, level=logging.INFO, format="osint-registry %(levelname)s %(message)s")
log = logging.getLogger("osint-registry")

# група -> сторони каналів, повні тексти яких вона може читати
GROUPS = {"osint-analyst": {"hostile"}, "public": set()}
ANALYST_GROUP = os.getenv("ANALYST_GROUP", "osint-analyst")
if ANALYST_GROUP not in GROUPS:
    raise SystemExit(f"unknown ANALYST_GROUP {ANALYST_GROUP!r}: one of {sorted(GROUPS)}")
MONTHS = ("2026-08", "2026-09", "2026-10")
MAX_TEXT = 4000

Channel = Annotated[str, Field(pattern=r"^@?[A-Za-z][A-Za-z0-9_]{3,31}$",
                               description="username каналу без t.me/, напр. makers2fron")]
PostUrl = Annotated[str, Field(pattern=r"^https://t\.me/[A-Za-z][A-Za-z0-9_]{3,31}/\d{1,7}$",
                               description="посилання на пост, напр. https://t.me/makers2fron/11674")]


def _load():
    sides = {c["username"]: c["side"] for c in json.loads((HW2 / "corpus.json").read_text(encoding="utf-8"))["channels"]}
    titles, posts = {}, defaultdict(list)
    for line in (HW2 / "data" / "chunks.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r["chunk_type"] != "post" or not r.get("post_url"):
            continue
        titles.setdefault(r["channel"], r["title"].split(" — ")[0])
        posts[r["post_url"]].append(r)
    return sides, titles, {url: sorted(rs, key=lambda r: r["chunk_index"]) for url, rs in posts.items()}


SIDES, TITLES, POSTS = _load()
log.info("group %s, %d channels, %d posts", ANALYST_GROUP, len(SIDES), len(POSTS))
server = MCPServer("osint-registry")


def _channel(name: str) -> str:
    name = name.lstrip("@")
    found = next((c for c in SIDES if c.lower() == name.lower()), None)
    if not found:
        raise ToolError(f"404: каналу {name!r} немає в корпусі. Канали: {', '.join(sorted(SIDES))}")
    return found


@server.tool(annotations=ToolAnnotations(read_only_hint=True, open_world_hint=False))
def list_channels() -> dict:
    """Список каналів корпусу ДЗ2: username, назва, сторона (hostile = ворожий, friendly = дружній, дані
    замасковано) і скільки постів кожного є в корпусі за серпень–жовтень 2026. Викликай, коли треба знати,
    які канали є, або перевірити username перед channel_stats / get_post."""
    count = Counter(r[0]["channel"] for r in POSTS.values())
    return {"channels": [{"username": c, "title": TITLES.get(c, c), "side": s, "posts": count.get(c, 0)}
                         for c, s in sorted(SIDES.items())]}


@server.tool(annotations=ToolAnnotations(read_only_hint=True, open_world_hint=False))
def channel_stats(channel: Channel, month: Literal["2026-08", "2026-09", "2026-10"] | None = None) -> dict:
    """Скільки постів канал опублікував у корпусі (усього або за місяць YYYY-MM), перша й остання дата і
    розподіл за місяцями. Для питань «скільки постів», «коли канал був активний». Не шукає за змістом:
    для цього є пошук по корпусу."""
    ch = _channel(channel)
    dates = sorted(r[0]["post_date"][:10] for r in POSTS.values() if r[0]["channel"] == ch)
    by_month = Counter(d[:7] for d in dates)
    if month:
        dates = [d for d in dates if d.startswith(month)]
    return {"channel": ch, "side": SIDES[ch], "month": month, "posts": len(dates),
            "first_post": dates[0] if dates else None, "last_post": dates[-1] if dates else None,
            "by_month": {m: by_month.get(m, 0) for m in MONTHS}}


@server.tool(annotations=ToolAnnotations(read_only_hint=True, open_world_hint=False))
def get_post(post_url: PostUrl) -> dict:
    """Повний текст одного поста за посиланням https://t.me/<канал>/<id> з результатів пошуку. Викликай, коли
    фрагмента з пошуку замало (довгий звіт, список відправленого). Доступ: лише канали, дозволені групі
    аналітика; для інших сервер відповідає 403, і це остаточно — не шукай обхідних шляхів."""
    m = re.match(r"^https://t\.me/([^/]+)/(\d+)$", post_url)
    ch = _channel(m.group(1))
    if SIDES[ch] not in GROUPS[ANALYST_GROUP]:
        log.warning("denied %s for group %s", post_url, ANALYST_GROUP)
        raise ToolError(f"403 немає доступу: група {ANALYST_GROUP} не може читати повні тексти каналу {ch} "
                        f"(сторона {SIDES[ch]}). Дружні канали доступні лише замаскованими через пошук по корпусу.")
    url = f"https://t.me/{ch}/{m.group(2)}"
    rows = POSTS.get(url)
    if not rows:
        raise ToolError(f"404: поста {url} немає в корпусі (серпень–жовтень 2026)")
    text = "\n".join(r["content"] for r in rows)
    return {"post_url": url, "channel": ch, "date": rows[0]["post_date"][:10],
            "text": text[:MAX_TEXT], "truncated": len(text) > MAX_TEXT}


@server.resource("osint://access-policy", mime_type="text/markdown")
def access_policy() -> str:
    """Правила доступу, які хост додає в системний промпт."""
    allowed = ", ".join(sorted(GROUPS[ANALYST_GROUP])) or "жодних"
    return (f"Група аналітика: {ANALYST_GROUP}. Повні тексти постів (get_post) доступні для сторін: {allowed}. "
            f"Корпус: {', '.join(MONTHS)}.")


if __name__ == "__main__":
    server.run()

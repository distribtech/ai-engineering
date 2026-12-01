"""HTML документа «канал × місяць» (розмітка t.me/s) -> пости зі збереженою структурою.

Що прибираємо (boilerplate): шапку каналу, футер, кнопки, лічильники, «Please open Telegram…»,
блок цитати відповіді (reply), картинки-емодзі (лишаємо сам символ), службові пости
(«Channel created», «Channel photo updated»). Що зберігаємо: абзаци й переноси (<br>),
жирні заголовки першого рядка (як «## …»), списки, текст посилань і самі URL платіжних/t.me-посилань,
підпис «Переслано з …», дату, перегляди, наявність фото/відео/документа."""

import re
from dataclasses import asdict, dataclass, field

from bs4 import BeautifulSoup, NavigableString, Tag

from ..normalize import normalize_text

SERVICE_RE = re.compile(r"^(Channel (created|photo (updated|removed)|name was changed)|Pinned message)", re.I)


@dataclass
class Post:
    channel: str
    post_id: int
    url: str
    date: str  # ISO
    text: str
    views: str | None = None
    forwarded_from: str | None = None
    media: list[str] = field(default_factory=list)  # photo | video | document:<назва>
    side: str = "hostile"
    doc_key: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def _render(node: Tag) -> str:
    """Текст поста з розміткою Telegram: <br> -> \n, <b> на початку -> заголовок, посилання -> текст (+URL)."""
    out: list[str] = []
    for ch in node.children:
        if isinstance(ch, NavigableString):
            out.append(str(ch))
        elif ch.name == "br":
            out.append("\n")
        elif ch.name == "i" and "emoji" in (ch.get("class") or []):
            out.append(ch.get_text())
        elif ch.name == "a":
            text, href = ch.get_text(), ch.get("href", "")
            # URL платіжних сервісів і t.me — це дані (ідентифікатори), лишаємо їх у тексті
            if href and href.startswith("http") and text.strip() not in href:
                out.append(f"{text} ({href})")
            else:
                out.append(text)
        elif ch.name == "blockquote":
            out.append("\n> " + _render(ch).replace("\n", "\n> ") + "\n")
        elif ch.name in ("tg-spoiler", "span", "b", "strong", "i", "em", "u", "s", "code", "pre", "mark"):
            out.append(_render(ch))
        else:
            out.append(ch.get_text())
    return "".join(out)


def _structure(text: str) -> str:
    """Маркери списків («•», «—», «1)») -> «- »; перший короткий рядок без крапки -> заголовок."""
    lines = []
    for ln in text.split("\n"):
        s = ln.strip()
        s = re.sub(r"^(?:[•●▪️▫️◾◽➖➡️✅☑️✔️🔹🔸🔻]+|[-—–])\s*", "- ", s) if s else s
        lines.append(s)
    return normalize_text("\n".join(lines))


def parse_document(html: str, channel: str, side: str, doc_key: str) -> list[Post]:
    soup = BeautifulSoup(html, "html.parser")
    posts: list[Post] = []
    for msg in soup.select("div.tgme_widget_message[data-post]"):
        post_id = int(msg["data-post"].split("/")[-1])
        for reply in msg.select(".tgme_widget_message_reply"):
            reply.decompose()  # цитата чужого поста: не наш текст
        node = msg.select_one("div.tgme_widget_message_text")
        text = _structure(_render(node)) if node else ""
        if SERVICE_RE.match(text):
            continue
        time_node = msg.select_one("a.tgme_widget_message_date time")
        views = msg.select_one("span.tgme_widget_message_views")
        fwd = msg.select_one(".tgme_widget_message_forwarded_from_name")
        media = []
        if msg.select_one(".tgme_widget_message_photo_wrap"):
            media.append("photo")
        if msg.select_one(".tgme_widget_message_video_player"):
            media.append("video")
        doc = msg.select_one(".tgme_widget_message_document_title")
        if doc:
            media.append(f"document:{doc.get_text(strip=True)}")
        posts.append(Post(
            channel=channel, post_id=post_id, url=f"https://t.me/{channel}/{post_id}",
            date=time_node["datetime"] if time_node else "", text=text,
            views=views.get_text(strip=True) if views else None,
            forwarded_from=(fwd.get_text(strip=True) or None) if fwd else None,
            media=media, side=side, doc_key=doc_key,
        ))
    return posts


def channel_title(html: str) -> str | None:
    soup = BeautifulSoup(html, "html.parser")
    n = soup.select_one(".tgme_channel_info_header_title")
    return n.get_text(" ", strip=True) if n else None

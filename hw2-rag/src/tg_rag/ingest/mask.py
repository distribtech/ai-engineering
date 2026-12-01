"""Маскування дружніх постів перед індексацією (політика сторони, privacy.py з ДЗ1).

Два шари:
  1. регулярні вирази без моделі: реквізити, телефони, @-акаунти, посилання, «N бригада», «… напрямок»,
     «позивний …»;
  2. сутності, які знайшла локальна LLM (Ollama, за замовчуванням gemma4:31b): люди й позивні,
     військові підрозділи, населені пункти, напрямки фронту. Вони замінюються в тексті з урахуванням
     відмінків. Відповіді моделі кешуються в data/processed/mask_cache.jsonl за хешем тексту,
     тож повторний запуск безкоштовний і детермінований.

Результат — data/processed/friendly_posts.jsonl: лише замасковані тексти. Саме він іде в git і в CI;
сирі дружні тексти в репозиторій не потрапляють."""

import hashlib
import json
from pathlib import Path

import httpx

from ..config import get_settings
from ..privacy import mask_text

NER_PROMPT = """Знайди в тексті поста українського волонтерського чи військового Telegram-каналу:
- persons: імена, прізвища й позивні конкретних людей (не назви фондів і компаній, не публічних посадовців держави);
- units: військові підрозділи (бригади, батальйони, полки, роти, «Птахи Мадяра», «Азов», номери частин);
- locations: населені пункти й місцевості в Україні та на фронті (не країни);
- directions: напрямки фронту («Покровський напрямок»).
Пиши значення так, як вони є в тексті (в називному відмінку, якщо легко). Якщо нічого немає — порожні списки.

Текст:
<post>
{text}
</post>"""

SCHEMA = {
    "type": "object",
    "properties": {k: {"type": "array", "items": {"type": "string"}} for k in ("persons", "units", "locations", "directions")},
    "required": ["persons", "units", "locations", "directions"],
}


def _key(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:24]


class EntityFinder:
    def __init__(self, cache_path: Path, model: str | None = None):
        s = get_settings()
        self.model = model or s.mask_llm_model
        self.url = s.local_llm_url
        self.cache_path = cache_path
        self.cache: dict[str, dict] = {}
        if cache_path.exists():
            for line in cache_path.read_text().splitlines():
                if line.strip():
                    d = json.loads(line)
                    self.cache[d["key"]] = d["entities"]
        self.http = httpx.Client(timeout=s.local_llm_timeout)
        self.calls = 0

    def find(self, text: str) -> dict:
        k = _key(text)
        if k in self.cache:
            return self.cache[k]
        r = self.http.post(f"{self.url}/api/chat", json={
            "model": self.model, "stream": False, "think": False, "format": SCHEMA,
            "options": {"temperature": 0},
            "messages": [{"role": "user", "content": NER_PROMPT.format(text=text[:6000])}],
        })
        r.raise_for_status()
        try:
            ents = json.loads(r.json()["message"]["content"])
        except (KeyError, json.JSONDecodeError):
            ents = {"persons": [], "units": [], "locations": [], "directions": []}
        self.cache[k] = ents
        self.calls += 1
        with self.cache_path.open("a") as f:
            f.write(json.dumps({"key": k, "entities": ents}, ensure_ascii=False) + "\n")
        return ents


def as_v3(ents: dict) -> dict:
    """Сутності NER -> формат схеми v3, який розуміє privacy.mask_text."""
    return {
        "persons": [{"name": n} for n in ents.get("persons", []) if n],
        "organizations": [{"name": n, "type": "military_unit"} for n in ents.get("units", []) if n],
        "locations": [n for n in ents.get("locations", []) if n],
        "frontline_directions": [n for n in ents.get("directions", []) if n],
    }


def mask_post_text(text: str, finder: EntityFinder | None) -> tuple[str, list[dict]]:
    ents = finder.find(text) if finder and text.strip() else None
    return mask_text(text, "friendly", as_v3(ents) if ents else None)

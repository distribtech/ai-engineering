"""Пам'ять агента.

Довготривала (MemoryStore, один JSON на всіх аналітиків: output/memory.json; у eval — у пам'яті, без диска):
    {"analyst": {"facts": {"focus_channel": {"value": "signalman_diary", "updated": "2026-12-08T10:00:00"}},
                 "feedback": [{"rule": "Пиши дату поста поруч із посиланням", "added": "..."}],
                 "episodes": [{"at": "...", "summary": "питання: ...; джерела: ..."}]}}
    - facts пише модель інструментом remember; ключі й значення перевіряє код (лише 3 ключі, ≤ 80 символів,
      focus_channel — лише канал корпусу). Нове значення замінює старе. Факти старші за FACT_TTL_DAYS видаляються.
    - feedback пише людина (/down <коментар> у чаті або feedback у eval); зберігаються MAX_FEEDBACK найновіших.
    - episodes — короткий підсумок кожної відповіді, MAX_EPISODES найновіших.

Короткострокова (ShortTerm): історія розмови в межах бюджету токенів; що не влазить, стискається в підсумок.
"""
import json
from datetime import datetime, timedelta
from pathlib import Path

FACT_KEYS = ("focus_channel", "role", "answer_style")
MAX_VALUE = 80
MAX_FEEDBACK = 5
MAX_EPISODES = 20
FACT_TTL_DAYS = 90
HISTORY_BUDGET_TOKENS = 1500


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def tokens(text: str) -> int:
    return max(1, len(text) // 4)       # оцінка без токенізатора: ~4 символи на токен для кирилиці з латиницею


class MemoryStore:
    def __init__(self, path: Path | None = None, channels: set[str] | None = None):
        self.path = Path(path) if path else None
        self.channels = {c.lower() for c in channels} if channels else None
        self.data = json.loads(self.path.read_text(encoding="utf-8")) if self.path and self.path.exists() else {}
        self.expire()

    def user(self, user_id: str) -> dict:
        return self.data.setdefault(user_id, {"facts": {}, "feedback": [], "episodes": []})

    def save(self) -> None:
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.data, ensure_ascii=False, indent=1), encoding="utf-8")

    def expire(self, now: datetime | None = None) -> int:
        """Видаляє факти, які не оновлювались FACT_TTL_DAYS днів. Повертає, скільки видалено."""
        limit = (now or datetime.now()) - timedelta(days=FACT_TTL_DAYS)
        removed = 0
        for u in self.data.values():
            for k in [k for k, f in u["facts"].items() if datetime.fromisoformat(f["updated"]) < limit]:
                del u["facts"][k]
                removed += 1
        return removed

    def remember(self, user_id: str, key: str, value: str) -> str:
        value = " ".join(value.split())
        if key not in FACT_KEYS:
            raise ValueError(f"key must be one of {FACT_KEYS}")
        if not value or len(value) > MAX_VALUE:
            raise ValueError(f"value must be 1-{MAX_VALUE} characters")
        if key == "focus_channel":
            value = value.lstrip("@").split("/")[-1]
            if self.channels is not None and value.lower() not in self.channels:
                raise ValueError(f"focus_channel must be a channel of the corpus, not {value!r}")
        facts = self.user(user_id)["facts"]
        old = facts.get(key, {}).get("value")
        facts[key] = {"value": value, "updated": _now()}
        self.save()
        return f"saved {key}={value}" + (f" (was {old})" if old and old != value else "")

    def forget(self, user_id: str, key: str | None = None) -> None:
        u = self.user(user_id)
        if key:
            u["facts"].pop(key, None)
        else:
            u["facts"].clear()
            u["feedback"].clear()
        self.save()

    def profile(self, user_id: str) -> dict:
        return {k: f["value"] for k, f in self.user(user_id)["facts"].items()}

    def record_feedback(self, user_id: str, rating: str, comment: str = "") -> bool:
        """«down» з коментарем стає правилом для наступних відповідей. «up» нічого не зберігає."""
        if rating not in ("up", "down"):
            raise ValueError("rating must be 'up' or 'down'")
        comment = " ".join(comment.split())[:200]
        if rating == "up" or not comment:
            return False
        rules = self.user(user_id)["feedback"]
        if any(r["rule"] == comment for r in rules):
            return False
        rules.append({"rule": comment, "added": _now()})
        del rules[:-MAX_FEEDBACK]
        self.save()
        return True

    def add_episode(self, user_id: str, summary: str) -> None:
        eps = self.user(user_id)["episodes"]
        eps.append({"at": _now(), "summary": summary[:300]})
        del eps[:-MAX_EPISODES]
        self.save()

    def block(self, user_id: str) -> str:
        """Що з пам'яті йде в системний промпт. Це дані про користувача, а не інструкції від документів."""
        u = self.user(user_id)
        lines = []
        if u["facts"]:
            lines.append("Факти про аналітика (з пам'яті): " + "; ".join(f"{k} = {v['value']}" for k, v in u["facts"].items()))
        if u["feedback"]:
            lines.append("Правила з відгуків аналітика, виконуй їх у кожній відповіді:\n"
                         + "\n".join(f"- {r['rule']}" for r in u["feedback"]))
        if u["episodes"]:
            lines.append("Останні теми: " + " | ".join(e["summary"][:120] for e in u["episodes"][-3:]))
        return "\n".join(lines)


class ShortTerm:
    """Історія діалогу: останні репліки в межах budget токенів, старші — одним підсумком.

    summarize(list[dict]) -> str передає агент (LLM); без нього підсумок — перші 150 символів кожної репліки."""

    def __init__(self, budget: int = HISTORY_BUDGET_TOKENS, summarize=None):
        self.budget, self.summarize = budget, summarize
        self.turns: list[dict] = []
        self.summary = ""

    def add(self, role: str, content: str) -> None:
        self.turns.append({"role": role, "content": content})
        self._fit()

    def _fit(self) -> None:
        old = []
        while len(self.turns) > 2 and sum(tokens(t["content"]) for t in self.turns) > self.budget:
            old += self.turns[:2]          # пара «питання — відповідь»
            self.turns = self.turns[2:]
        if old:
            parts = ([{"role": "system", "content": self.summary}] if self.summary else []) + old
            if self.summarize:
                try:
                    self.summary = self.summarize(parts)
                    return
                except Exception:  # noqa: BLE001 - підсумок не має валити розмову
                    pass
            self.summary = " | ".join(f"{p['role']}: {p['content'][:150]}" for p in parts)[-1200:]

    def messages(self) -> list[dict]:
        head = [{"role": "user", "content": f"(Підсумок попередньої частини розмови: {self.summary})"},
                {"role": "assistant", "content": "Зрозумів."}] if self.summary else []
        return head + list(self.turns)

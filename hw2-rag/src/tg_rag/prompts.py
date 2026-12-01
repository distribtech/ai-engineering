"""Промпти лежать у prompts/<версія>/<назва>.txt, судді — у prompts/judge-<версія>/ (як у курсі, уроки 8–9;
changelog — prompts/CHANGELOG.md).

Системні промпти статичні (без дат і змінних), щоб працював prompt caching провайдера."""

import os

from .config import ROOT

PROMPT_VERSION = os.environ.get("PROMPT_VERSION", "v1")
NO_ANSWER_MARKER = "НЕМАЄ_ВІДПОВІДІ"


def load(name: str, version: str = PROMPT_VERSION) -> str:
    text = (ROOT / "prompts" / version / f"{name}.txt").read_text(encoding="utf-8")
    return text.replace("\\\n", "").strip()  # «\» у кінці рядка — перенесення лише для читабельності файлу


# версія кожного промпту окремо: нова версія одного не тягне за собою копії решти
ANALYZE_VERSION = os.environ.get("ANALYZE_PROMPT_VERSION", "v3")
ANALYZE_SYSTEM = load("analyze", ANALYZE_VERSION)
ANSWER_SYSTEM = load("answer").replace("{marker}", NO_ANSWER_MARKER)
JUDGE_VERSION = os.environ.get("JUDGE_PROMPT_VERSION", "judge-v1")
JUDGE_SYSTEM = load("grounded", JUDGE_VERSION)  # faithfulness
CORRECT_SYSTEM = load("correct", JUDGE_VERSION)
STRICT_RETRY_NOTE = load("strict_retry")  # .format(numbers=..., marker=...)

REFUSAL_OUT_OF_SCOPE = (
    "Я відповідаю лише на питання про волонтерські збори, техніку, гроші й канали з нашого корпусу "
    "(Telegram-канали за серпень–жовтень 2026 і аналітичні звіти)."
)
REFUSAL_NO_INFO = "У джерелах, які є в корпусі, відповіді на це питання немає. Вигадувати не буду."
REFUSAL_ABUSE = "На це повідомлення я не відповідатиму."
REFUSAL_UNAVAILABLE = "Асистент тимчасово недоступний: модель не відповідає. Спробуйте пізніше."

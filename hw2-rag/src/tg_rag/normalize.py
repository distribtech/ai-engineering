"""Нормалізація тексту, ідентифікаторів і лематизація (українська + російська) для повнотекстового пошуку.

Корпус змішаний: ворожі канали пишуть російською, дружні — українською, питання — українською.
Тому кожне слово лематизуємо словником тієї мови, якою воно написане, а запит — обома
(див. lemmatize_query): «гаманці» і «кошельки» так не зустрінуться, але «РЕБ»/«РЭБ», «дрони»/«дроны»
і назви моделей — так. Міжмовні збіги «гаманець» ↔ «кошелёк» бере на себе векторний пошук (bge-m3)."""

import re
from functools import lru_cache

_QUOTES = str.maketrans({
    "’": "'", "ʼ": "'", "‘": "'", "`": "'", "´": "'",
    "«": '"', "»": '"', "„": '"', "“": '"', "”": '"',
    " ": " ", " ": " ", " ": " ",
    "−": "-",
    "­": None,  # м'який перенос
    "​": None, "‌": None, "‍": None, "️": None,  # невидимі символи з Telegram
})


def normalize_text(text: str) -> str:
    """Уніфікує лапки, апострофи, нерозривні пробіли й невидимі символи, стискає порожні рядки."""
    text = text.translate(_QUOTES)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# ---------- ідентифікатори: те, що аналітик шукає дослівно ----------

_WALLET = re.compile(r"\b(?:0x[0-9a-fA-F]{40}|bc1[0-9a-z]{25,60}|[13][1-9A-HJ-NP-Za-km-z]{25,34}"
                     r"|T[1-9A-HJ-NP-Za-km-z]{33}|(?:UQ|EQ)[A-Za-z0-9_-]{46})\b")
_HANDLE = re.compile(r"(?<![\w/])@([A-Za-z][A-Za-z0-9_]{3,})")
_TME = re.compile(r"(?:https?://)?t\.me/(?:s/)?([A-Za-z][A-Za-z0-9_]{3,})", re.I)
_CARD = re.compile(r"(?<!\d)(?:\d{4}[ -]?){3}\d{4}(?!\d)")
# коди моделей техніки: «Mavic 3T», «Р-187», «TYT-7500», «Matrice 30T», «FPV-7»
_MODEL = re.compile(r"(?<![\w])(?:[A-Za-zА-Яа-яЁё]{1,10}[ -]?)\d{1,5}[A-Za-zА-Яа-я]{0,3}(?![\w])")
_CYR_TO_LAT = str.maketrans({"А": "A", "В": "B", "Е": "E", "К": "K", "М": "M", "Н": "H", "О": "O",
                             "Р": "P", "С": "C", "Т": "T", "Х": "X", "І": "I", "У": "Y"})
_MODEL_STOP = re.compile(r"^(?:Q[1-4]|COVID19|H1|H2|H3|ДЗ\d|ТОП\d+|NO\d|N\d)$")


def normalize_id(raw: str) -> str:
    """Ключ для точного збігу: без пробілів і дефісів, верхній регістр, кирилиця-двійники -> латиниця."""
    return re.sub(r"[\s\-./_]", "", raw.upper().translate(_CYR_TO_LAT))


def extract_ids(text: str) -> list[str]:
    """Гаманці, @-акаунти й канали, номери карток, коди моделей — нормалізовані, без повторів.

    Маски дружніх постів ([WALLET], [USER]) сюди не потрапляють: у них немає цифр і @."""
    found: list[str] = []

    def add(v: str) -> None:
        if v and v not in found:
            found.append(v)

    for m in _WALLET.finditer(text):
        add(m.group(0))  # регістр у гаманцях значущий
    for m in _HANDLE.finditer(text):
        add("@" + m.group(1).lower())
    for m in _TME.finditer(text):
        add("@" + m.group(1).lower())
    for m in _CARD.finditer(text):
        add(re.sub(r"\D", "", m.group(0)))
    for m in _MODEL.finditer(text):
        norm = normalize_id(m.group(0))
        if len(norm) >= 3 and any(c.isalpha() for c in norm) and not _MODEL_STOP.match(norm):
            add(norm)
    return found


# сумісність з кодом, успадкованим з autoparts-rag-evals
extract_articles = extract_ids


# ---------- лематизація ----------

@lru_cache(maxsize=2)
def _morph(lang: str):
    import pymorphy3

    return pymorphy3.MorphAnalyzer(lang=lang)


_WORD = re.compile(r"[A-Za-zА-Яа-яЁёІіЇїЄєҐґ']+|\d+(?:[.,]\d+)?")
_UK_ONLY = set("іїєґІЇЄҐ")
_RU_ONLY = set("ыэъёЫЭЪЁ")


def detect_lang(text: str) -> str:
    uk = sum(ch in _UK_ONLY for ch in text)
    ru = sum(ch in _RU_ONLY for ch in text)
    return "uk" if uk >= ru else "ru"


@lru_cache(maxsize=300_000)
def _lemma(word: str, lang: str) -> str:
    w = word.lower()
    if not re.search(r"[а-яёіїєґ]", w):
        return w
    if any(ch in _UK_ONLY for ch in w):
        lang = "uk"
    elif any(ch in _RU_ONLY for ch in w):
        lang = "ru"
    return _morph(lang).parse(w)[0].normal_form.replace("ё", "е")


def lemmatize(text: str, lang: str | None = None) -> str:
    """Рядок лем для to_tsvector('simple', ...) + нормалізовані ідентифікатори як окремі токени."""
    text = normalize_text(text)
    lang = lang or detect_lang(text)
    lemmas = [_lemma(w.strip("'"), lang) for w in _WORD.findall(text) if w.strip("'")]
    lemmas += [i.lower().lstrip("@") for i in extract_ids(text)]
    return " ".join(lemmas)


def lemmatize_query(text: str) -> str:
    """Запит лематизуємо і українським, і російським словником: він шукає в обох мовах."""
    a, b = lemmatize(text, "uk").split(), lemmatize(text, "ru").split()
    out: list[str] = []
    for t in a + b:
        if t not in out:
            out.append(t)
    return " ".join(out)

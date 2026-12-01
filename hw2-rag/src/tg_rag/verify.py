"""Постперевірка: кожне число (з одиницею) і кожен ідентифікатор (гаманець, @-акаунт, номер картки)
у відповіді мають дослівно бути в процитованих джерелах."""

import re
from dataclasses import dataclass, field

# число: 120 000 / 2,0 / 0.05 / 25
_NUM = r"\d+(?:[  ]\d{3})*(?:[.,]\d+)?"
_UNITS = {
    "мм": "мм", "см": "см", "м": "м", "км/год": "км/год", "км": "км", "мкм": "мкм",
    "н·м": "нм", "нм": "нм", "н*м": "нм", "н.м": "нм", "n·m": "нм", "nm": "нм",
    "бар": "бар", "bar": "бар", "°c": "c", "° c": "c", "°": "°", "%": "%",
    "л": "л", "с": "с", "секунд": "с", "секунди": "с", "хв": "хв",
    "років": "рік", "роки": "рік", "рік": "рік", "місяців": "міс", "місяці": "міс", "міс": "міс",
    "шт": "шт", "кг": "кг", "км пробігу": "км",
    "₽": "rub", "руб": "rub", "рублей": "rub", "р.": "rub", "грн": "uah", "гривень": "uah", "$": "usd",
    "тыс": "k", "тис": "k", "млн": "mln", "млрд": "bln",
    "thousand": "k", "million": "mln", "billion": "bln",
}
_UNIT_RE = "|".join(sorted((re.escape(u) for u in _UNITS), key=len, reverse=True))
_NUM_UNIT = re.compile(rf"(?<![\w,.])({_NUM})(?:\s?({_UNIT_RE})(?![а-яіїєґa-z]))?", re.IGNORECASE)

# те, що не є фактичним числом відповіді
_CITATION = re.compile(r"\[\d+(?:\s*,\s*\d+)*\]")
_PAGE_REF = re.compile(r"(?:с\.|стор\.|сторінк\w*|розділ\w*|п\.|пункт\w*|рис\.)\s*\d+", re.IGNORECASE)


# дати не перевіряємо як числа: модель пише «10.09» чи «10 вересня», а в шапці фрагмента «2026-09-10»;
# дату й так прив'язує цитата [n] до конкретного поста
_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b|\b\d{1,2}\.\d{2}(?:\.\d{2,4})?\b(?!\s?(?:млн|млрд|тис|тыс|%|грн|₴|\$|руб|₽|billion|million|thousand|bn|m\b))"
                   r"|\b(?:19|20)\d{2}\b(?!\s?(?:млн|млрд|тис|тыс|грн|₴|\$|руб|₽|шт))"
                   r"|\b\d{1,2}(?:[–-]\d{1,2})?\s+(?:січ|лют|берез|квіт|трав|черв|лип|серп|верес|жовт|листоп|груд"
                   r"|январ|феврал|март|апрел|ма[яй]|июн|июл|август|сентябр|октябр|ноябр|декабр)\w*"
                   r"|\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2}\b",
                   re.IGNORECASE)


def norm_number(raw: str) -> str:
    raw = raw.strip()
    if re.fullmatch(r"\d{1,3}(?:,\d{3})+", raw):  # англійський роздільник тисяч: 400,000
        raw = raw.replace(",", "")
    s = re.sub(r"[  ]", "", raw).replace(",", ".")
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return s


def extract_numbers(text: str) -> list[tuple[str, str | None]]:
    text = _DATE.sub(" ", _PAGE_REF.sub(" ", _CITATION.sub(" ", text)))
    out = []
    for m in _NUM_UNIT.finditer(text):
        unit = m.group(2)
        out.append((norm_number(m.group(1)), _UNITS.get(unit.lower()) if unit else None))
    return out


@dataclass
class Verification:
    ok: bool
    unsupported: list[str] = field(default_factory=list)
    checked: int = 0


def verify_numbers(answer: str, sources: list[str]) -> Verification:
    src_pairs: set[tuple[str, str | None]] = set()
    for s in sources:
        src_pairs.update(extract_numbers(s))
    src_numbers = {n for n, _ in src_pairs}
    bare = {n for n, u in src_pairs if u is None}

    unsupported = []
    pairs = extract_numbers(answer)
    for num, unit in pairs:
        if num not in src_numbers:
            unsupported.append(num + (f" {unit}" if unit else ""))
            continue
        # число є, але з іншою одиницею (у джерелі «25 Н·м», у відповіді «25 мм») — помилка.
        # Якщо в джерелі число стоїть без одиниці (таблиця з одиницею в шапці), приймаємо.
        if unit and (num, unit) not in src_pairs and num not in bare:
            unsupported.append(f"{num} {unit}")
    return Verification(ok=not unsupported, unsupported=unsupported, checked=len(pairs))


def verify_ids(answer: str, sources: list[str]) -> list[str]:
    """Гаманці, @-акаунти й номери карток з відповіді, яких немає в джерелах (символ у символ)."""
    from .normalize import _CARD, _HANDLE, _TME, _WALLET, extract_ids

    src = set()
    for t in sources:
        src.update(extract_ids(t))
    strong = []
    for m in _WALLET.finditer(answer):
        strong.append(m.group(0))
    for m in _HANDLE.finditer(answer):
        strong.append("@" + m.group(1).lower())
    for m in _TME.finditer(answer):
        strong.append("@" + m.group(1).lower())
    for m in _CARD.finditer(answer):
        strong.append(re.sub(r"\D", "", m.group(0)))
    return sorted({i for i in strong if i not in src})

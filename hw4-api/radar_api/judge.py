"""Суддя важливості й новизни для ворожих постів + новизна сутностей кодом + калібрування на розмітці.

    uv run python -m radar_api.judge sample 60         # вибірка для розмітки (до судді, стратифікована за каналами)
    uv run python -m radar_api.judge run               # суддя на всіх кандидатах (збір або категорія потреби)
    uv run python -m radar_api.judge novelty           # таблиця сутностей: перша поява, чи була до вікна
    uv run python -m radar_api.judge calibrate         # згода судді з розміткою: accuracy, κ (зважена), за анотатором

Пріоритет у дайджесті = importance судді, +1 якщо сутність нова (уперше у вікні й не траплялась в історії каналів до
вікна). Новизну вирішує код, а не модель: модель лише каже, які сутності в пості.
"""
import asyncio
import json
import random
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime

from pydantic import BaseModel, Field, ValidationError, field_validator

from radar_api.config import ROOT, Settings
from radar_api.feed import FEED_FROM, db, history_text

JUDGE_VERSION = "judge-v1"
PROMPT = (ROOT / "prompts" / f"{JUDGE_VERSION}.txt").read_text(encoding="utf-8")
CATS = {"дрони", "РЕБ/РЕР", "зв'язок", "оптоволокно", "оптика й тепловізори", "транспорт", "медицина", "енергетика",
        "спорядження", "гроші", "інше"}
KINDS = {"equipment", "unit", "wallet", "card", "org", "direction", "person"}
TEXT_LIMIT = 1500


class Entity(BaseModel):
    name: str = Field(min_length=2, max_length=80)
    kind: str

    @field_validator("kind")
    @classmethod
    def k(cls, v):
        return v if v in KINDS else "equipment"


class Verdict(BaseModel):
    importance: int = Field(ge=0, le=3)
    category: str
    novel_claim: bool = False
    entities: list[Entity] = []
    amount: str | None = None
    why: str = Field(max_length=400)

    @field_validator("category")
    @classmethod
    def c(cls, v):
        return v if v in CATS else "інше"


def candidates(c, only_new: list[str] | None = None) -> list:
    q = ("SELECT url, channel, date, text FROM posts WHERE side='hostile' AND (fundraising=1 OR categories!='[]') "
         "AND url NOT IN (SELECT url FROM judged)")
    rows = c.execute(q).fetchall()
    if only_new is not None:
        s = set(only_new)
        rows = [r for r in rows if r["url"] in s]
    return rows


def parse(text: str) -> Verdict:
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        raise ValueError("немає JSON")
    return Verdict.model_validate(json.loads(m.group(0)))


async def judge_one(llm, row) -> tuple[Verdict, float, str]:
    msg = f"Канал: @{row['channel']} (ворожий)\nДата: {row['date'][:10]}\n\n<post>\n{row['text'][:TEXT_LIMIT]}\n</post>"
    messages = [{"role": "system", "content": PROMPT}, {"role": "user", "content": msg}]
    usd, last = 0.0, None
    for attempt in range(2):           # одна спроба виправлення, як в ДЗ1
        r = await llm.chat(messages, max_tokens=1500)   # Haiku з reasoning: 400 інколи йде лише на міркування
        usd += r.usd
        try:
            return parse(r.content), usd, r.model
        except (ValueError, ValidationError) as e:
            last = e
            messages += [{"role": "assistant", "content": r.content or ""},
                         {"role": "user", "content": f"Помилка формату: {str(e)[:200]}. Поверни лише JSON за форматом."}]
    raise ValueError(f"суддя не дав валідний JSON: {last}")


async def run(only_new: list[str] | None = None, concurrency: int = 24, log=print) -> dict:
    from radar_api import llm as llm_mod
    s = Settings()
    s.fallback_model = ""                 # пакетна оцінка не має сидіти на запасній моделі по хвилині на пост
    llm = llm_mod.build(s)
    c = db()
    rows = candidates(c, only_new)
    sem = asyncio.Semaphore(concurrency)
    stats = Counter()
    t0 = time.perf_counter()

    async def one(row):
        async with sem:
            try:
                v, usd, model = await judge_one(llm, row)
            except Exception as e:  # noqa: BLE001
                stats["failed"] += 1
                log(f"  ✗ {row['url']}: {str(e)[:120]}")
                return
            c.execute("INSERT OR REPLACE INTO judged VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                      (row["url"], v.importance, v.category, int(v.novel_claim),
                       json.dumps([e.model_dump() for e in v.entities], ensure_ascii=False), v.why, v.amount,
                       JUDGE_VERSION, model, usd, datetime.now().isoformat(timespec="seconds")))
            c.commit()                     # коротка транзакція: API читає базу паралельно
            stats["ok"] += 1
            stats["usd"] += usd
            if stats["ok"] % 200 == 0:
                log(f"  {stats['ok']}/{len(rows)}  ${stats['usd']:.3f}  {time.perf_counter() - t0:.0f} с")
    await asyncio.gather(*(one(r) for r in rows))
    c.commit()
    return {"judged": stats["ok"], "failed": stats["failed"], "usd": round(stats["usd"], 4),
            "seconds": round(time.perf_counter() - t0), "candidates": len(rows)}


# ---------------------------------------------------------------- новизна сутностей (код)

def entity_key(name: str) -> str:
    return re.sub(r"[^0-9a-zа-яіїєґё]+", " ", name.lower()).strip()


LINKISH = re.compile(r"^@|https?://|t\.me/|_bot\b", re.I)


def novelty(history: str | None = None) -> dict:
    """Перша поява кожної сутності у вікні та чи траплялась вона в історії ворожих каналів до вікна.
    Ключ — нормалізована назва; порівняння з історією — за ключем як підрядком (короткі ключі < 4 символів —
    неінформативні, їх вважаємо «старими»)."""
    c = db()
    first, mentions, chans, names, kinds = {}, Counter(), defaultdict(set), {}, {}
    for r in c.execute("SELECT j.url, j.entities, p.date, p.channel FROM judged j JOIN posts p USING(url) ORDER BY p.date"):
        for e in json.loads(r["entities"] or "[]"):
            k = entity_key(e["name"])
            if len(k) < 3 or (e.get("kind") not in ("wallet", "card") and LINKISH.search(e["name"])):
                continue            # @канал, бот чи посилання — це джерело/контакт, а не «нова техніка чи підрозділ»
            mentions[k] += 1
            chans[k].add(r["channel"])
            names.setdefault(k, e["name"])
            kinds.setdefault(k, e["kind"])
            first.setdefault(k, (r["date"], r["url"]))
    history = history if history is not None else history_text(FEED_FROM)
    c.execute("DELETE FROM entities")
    rows = []
    for k, (d, url) in first.items():
        seen = 1 if len(k) < 4 or k in history else 0
        rows.append((k, names[k], kinds[k], d, url, mentions[k], json.dumps(sorted(chans[k])), seen))
    c.executemany("INSERT INTO entities VALUES (?,?,?,?,?,?,?,?)", rows)
    c.commit()
    return {"entities": len(rows), "new_in_window": sum(1 for r in rows if not r[-1])}


# ---------------------------------------------------------------- калібрування

def sample(n: int = 60, seed: int = 17) -> list[dict]:
    """Стратифікована вибірка кандидатів: кожен канал представлений, великі канали не з'їдають вибірку."""
    c = db()
    rows = c.execute("SELECT url, channel, date, text FROM posts WHERE side='hostile' AND (fundraising=1 OR categories!='[]')"
                     " ORDER BY url").fetchall()
    by = defaultdict(list)
    for r in rows:
        by[r["channel"]].append(dict(r))
    rnd = random.Random(seed)
    for v in by.values():
        rnd.shuffle(v)
    out, i = [], 0
    while len(out) < n and any(by.values()):
        for ch in sorted(by):
            if by[ch] and len(out) < n:
                out.append(by[ch].pop())
        i += 1
    return out


def kappa(a: list[int], b: list[int], weights: str | None = None, k: int = 4) -> float:
    """Cohen's κ; weights='quadratic' — для порядкової шкали 0–3 (сусідні оцінки — часткова згода)."""
    n = len(a)
    if not n:
        return float("nan")
    w = [[((i - j) ** 2 / (k - 1) ** 2) if weights == "quadratic" else (0 if i == j else 1) for j in range(k)] for i in range(k)]
    obs = [[0] * k for _ in range(k)]
    for x, y in zip(a, b):
        obs[x][y] += 1
    pa = [sum(obs[i]) / n for i in range(k)]
    pb = [sum(obs[i][j] for i in range(k)) / n for j in range(k)]
    do = sum(w[i][j] * obs[i][j] / n for i in range(k) for j in range(k))
    de = sum(w[i][j] * pa[i] * pb[j] for i in range(k) for j in range(k))
    return round(1 - do / de, 3) if de else float("nan")


def calibrate() -> dict:
    c = db()
    out = {}
    for ann in [r[0] for r in c.execute("SELECT DISTINCT annotator FROM labels")]:
        rows = c.execute("SELECT l.importance li, l.novel ln, j.importance ji, j.novel_claim jn, l.url FROM labels l "
                         "JOIN judged j USING(url) WHERE l.annotator=?", (ann,)).fetchall()
        if not rows:
            continue
        li, ji = [r["li"] for r in rows], [r["ji"] for r in rows]
        bl, bj = [int(x >= 2) for x in li], [int(x >= 2) for x in ji]
        out[ann] = {
            "n": len(rows),
            "exact": round(sum(x == y for x, y in zip(li, ji)) / len(rows), 3),
            "within_1": round(sum(abs(x - y) <= 1 for x, y in zip(li, ji)) / len(rows), 3),
            "kappa_quadratic": kappa(li, ji, "quadratic"),
            "important_accuracy": round(sum(x == y for x, y in zip(bl, bj)) / len(rows), 3),
            "important_kappa": kappa(bl, bj, k=2),
            "judge_overrates": sum(y > x for x, y in zip(li, ji)),
            "judge_underrates": sum(y < x for x, y in zip(li, ji)),
            "novel_agreement": round(sum(int(r["ln"]) == int(r["jn"]) for r in rows) / len(rows), 3),
            "label_dist": dict(Counter(li)), "judge_dist": dict(Counter(ji)),
            "disagreements": [{"url": r["url"], "label": r["li"], "judge": r["ji"]} for r in rows if abs(r["li"] - r["ji"]) >= 2],
        }
    return out


# ---------------------------------------------------------------- перенесення між машинами (у git — data/*.jsonl)

DATA = ROOT / "data"
JUDGED_COLS = ["url", "importance", "category", "novel_claim", "entities", "why", "amount", "judge", "model", "usd", "at"]
LABEL_COLS = ["url", "annotator", "importance", "novel", "note", "at"]


def export(data=None) -> dict:
    """Вердикти судді й мітки з бази → data/*.jsonl (без текстів постів: лише url і оцінки), калібрування → evals/results."""
    data = data or DATA
    c = db()
    out = {}
    for name, table, cols, order in (("judged", "judged", JUDGED_COLS, "url"), ("labels", "labels", LABEL_COLS, "annotator, url")):
        rows = c.execute(f"SELECT {', '.join(cols)} FROM {table} ORDER BY {order}").fetchall()
        with (data / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            for r in rows:
                d = dict(r)
                if name == "judged":
                    d["entities"] = json.loads(d["entities"] or "[]")
                f.write(json.dumps(d, ensure_ascii=False) + "\n")
        out[name] = len(rows)
    res = ROOT / "evals" / "results" / "judge-calibration.json"
    res.write_text(json.dumps({"judge": JUDGE_VERSION, **calibrate()}, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


def import_(data=None) -> dict:
    """data/*.jsonl → база: щоб не платити за суддю вдруге. Наявні записи не перезаписуються."""
    data = data or DATA
    c = db()
    out = {}
    for name, cols in (("judged", JUDGED_COLS), ("labels", LABEL_COLS)):
        f = data / f"{name}.jsonl"
        if not f.exists():
            continue
        rows = []
        for line in f.open(encoding="utf-8"):
            d = json.loads(line)
            if name == "judged":
                d["entities"] = json.dumps(d.get("entities") or [], ensure_ascii=False)
            rows.append(tuple(d.get(k) for k in cols))
        before = c.total_changes
        c.executemany(f"INSERT OR IGNORE INTO {name} ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})", rows)
        out[name] = c.total_changes - before
    c.commit()
    return out


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "calibrate"
    if cmd == "sample":
        for r in sample(int(sys.argv[2]) if len(sys.argv) > 2 else 60):
            print(json.dumps({"url": r["url"], "date": r["date"][:10], "text": r["text"][:900]}, ensure_ascii=False))
    elif cmd == "run":
        print(json.dumps(asyncio.run(run()), ensure_ascii=False))
    elif cmd == "novelty":
        print(json.dumps(novelty(), ensure_ascii=False))
    elif cmd == "export":
        print(json.dumps(export(), ensure_ascii=False))
    elif cmd == "import":
        print(json.dumps(import_(), ensure_ascii=False))
    elif cmd == "calibrate":
        print(json.dumps(calibrate(), ensure_ascii=False, indent=1))

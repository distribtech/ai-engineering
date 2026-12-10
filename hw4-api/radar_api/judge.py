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
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime

from pydantic import BaseModel, Field, ValidationError, field_validator

from radar_api.config import ROOT, Settings
from radar_api.feed import FEED_FROM, db, history_text, identifiers, requisite_key

JUDGE_VERSION = "judge-v1"
PROMPT = (ROOT / "prompts" / f"{JUDGE_VERSION}.txt").read_text(encoding="utf-8")
CATS = {"дрони", "РЕБ/РЕР", "зв'язок", "оптоволокно", "оптика й тепловізори", "транспорт", "медицина", "енергетика",
        "спорядження", "гроші", "інше"}
KINDS = {"equipment", "unit", "wallet", "card", "org", "direction", "person"}   # + account, callsign — кодом (feed.identifiers)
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
    """Ворожі пости зі збором чи категорією, чий текст ще не оцінено: по одному на текст (найраніша публікація),
    копії отримають той самий вердикт через share_verdicts()."""
    q = ("SELECT url, channel, date, text, hash FROM posts WHERE side='hostile' AND (fundraising=1 OR categories!='[]') "
         "AND hash NOT IN (SELECT p.hash FROM judged j JOIN publications p ON p.url = j.url) ORDER BY date, url")
    rows = c.execute(q).fetchall()
    if only_new is not None:
        s = set(only_new)
        hashes = {r["hash"] for r in rows if r["url"] in s}
        rows = [r for r in rows if r["hash"] in hashes]
    seen, out = set(), []
    for r in rows:
        if r["hash"] not in seen:
            seen.add(r["hash"])
            out.append(r)
    return out


def share_verdicts(c) -> int:
    """Вердикт тексту — усім його ворожим публікаціям без вердикту (перепости, повтори): usd 0, модель та сама."""
    before = c.total_changes
    # вердикт найранішої оціненої публікації того самого тексту; корельований підзапит іде через індекс pub_hash
    c.execute("INSERT OR IGNORE INTO judged "
              "SELECT p.url, j.importance, j.category, j.novel_claim, j.entities, j.why, j.amount, j.judge, j.model, 0.0, j.at "
              "FROM publications p JOIN texts t ON t.hash = p.hash JOIN judged j ON j.url = ("
              "  SELECT o.url FROM publications o JOIN judged jo ON jo.url = o.url WHERE o.hash = p.hash ORDER BY o.date LIMIT 1) "
              "WHERE p.side='hostile' AND t.copies > 1 AND NOT EXISTS (SELECT 1 FROM judged x WHERE x.url = p.url)")
    c.commit()
    return c.total_changes - before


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


async def run(only_new: list[str] | None = None, concurrency: int = 24, log=print, model: str | None = None) -> dict:
    """model: None/auto — OpenRouter (з правилами запасної нижче); local:<назва> — лише локальна модель Ollama."""
    from radar_api import llm as llm_mod
    s = Settings()
    c = db()
    rows = candidates(c, only_new)
    # Запасна модель на GPU (Ollama) — якщо ключа OpenRouter немає, він вичерпаний, або постів небагато (живий збір).
    # Великий прогін при робочому ключі на неї не переходить: там збій провайдера — привід зупинитись, а не
    # годинами рахувати іншою моделлю. JUDGE_FALLBACK=1 — дозволити завжди, 0 — ніколи.
    mode = os.getenv("JUDGE_FALLBACK", "auto")
    allow = mode == "1" or (mode == "auto" and (not s.primary_key or len(rows) <= 200))
    if not allow:
        s.fallback_model = ""
    llm = llm_mod.build(s)
    if model and model != "auto":
        from radar_api.local import LocalModels
        llm = await LocalModels(s).llm(model)
        concurrency = min(concurrency, 4)          # Ollama паралелить мало (OLLAMA_NUM_PARALLEL), решта — у черзі
    elif not s.primary_key:
        concurrency = min(concurrency, 2)          # Ollama однаково рахує по черзі; більше — лише таймаути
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
    copies = share_verdicts(c)
    return {"judged": stats["ok"], "failed": stats["failed"], "usd": round(stats["usd"], 4),
            "seconds": round(time.perf_counter() - t0), "candidates": len(rows), "copies": copies}


# ---------------------------------------------------------------- новизна сутностей (код)

def entity_key(name: str) -> str:
    return re.sub(r"[^0-9a-zа-яіїєґё]+", " ", name.lower()).strip()


LINKISH = re.compile(r"^@|https?://|t\.me/|_bot\b", re.I)


def post_entities(row) -> list[tuple[str, str, str]]:
    """(ключ, назва, тип) сутностей поста, по одній на ключ. Спершу знайдене кодом у тексті (feed.identifiers: акаунти,
    позивні, картки, гаманці — у всіх ворожих постах), потім вердикт судді без @ніків і посилань. Картку чи гаманець
    з вердикту зводимо до того самого ключа (requisite_key). row: entities (JSON або None), text, channel."""
    out, seen = [], set()
    judged = []
    for e in json.loads(row["entities"] or "[]"):
        name = (e.get("name") or "").strip()
        if e.get("kind") in ("wallet", "card"):
            rk = requisite_key(name, e["kind"])
            if rk or not name.startswith("@"):                 # «@бот» з типом «картка» — це акаунт, його бере код
                judged.append({**e, "key": rk or entity_key(name)})
        elif not LINKISH.search(name):
            judged.append(e)
    for e in identifiers(row["text"], row["channel"]) + judged:
        name = (e.get("name") or "").strip()
        k = e.get("key") or entity_key(name)
        if len(k) >= 3 and k not in seen:
            seen.add(k)
            out.append((k, name, e.get("kind") or "other"))
    return out


def novelty(history: str | None = None) -> dict:
    """Перша поява кожної сутності у вікні та чи траплялась вона в історії ворожих каналів до вікна.
    Ключ — нормалізована назва; порівняння з історією — за ключем як підрядком (короткі ключі < 4 символів —
    неінформативні, їх вважаємо «старими»)."""
    c = db()
    first, mentions, chans, names, kinds, texts = {}, Counter(), defaultdict(set), {}, {}, defaultdict(set)
    for r in c.execute("SELECT p.url, j.entities, p.date, p.channel, p.text, p.hash FROM posts p LEFT JOIN judged j USING(url) "
                       "WHERE p.side='hostile' ORDER BY p.date"):
        for k, name, kind in post_entities(r):
            mentions[k] += 1
            texts[k].add(r["hash"])
            chans[k].add(r["channel"])
            names.setdefault(k, name)
            kinds.setdefault(k, kind)
            first.setdefault(k, (r["date"], r["url"]))
    history = history if history is not None else history_text(FEED_FROM)
    c.execute("DELETE FROM entities")
    rows = []
    exact = {"account", "card", "wallet"}
    hist_ids = {i["key"] for i in identifiers(history)} if any(kinds[k] in exact for k in first) else set()
    for k, (d, url) in first.items():
        if kinds[k] in exact:                                  # нік і реквізит — точний збіг з нормалізованим ключем
            seen = int(k in hist_ids)
        else:
            seen = 1 if len(k) < 4 or k in history else 0
        rows.append((k, names[k], kinds[k], d, url, mentions[k], json.dumps(sorted(chans[k])), seen,
                     len(texts[k]), mentions[k] - len(texts[k])))
    c.executemany("INSERT INTO entities VALUES (?,?,?,?,?,?,?,?,?,?)", rows)
    c.commit()
    return {"entities": len(rows), "new_in_window": sum(1 for r in rows if not r[7])}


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


def agreement(rows) -> dict:
    """rows: li, ln (мітка), ji, jn (суддя), url."""
    li, ji = [r["li"] for r in rows], [r["ji"] for r in rows]
    bl, bj = [int(x >= 2) for x in li], [int(x >= 2) for x in ji]
    n = len(rows)
    return {
        "n": n,
        "exact": round(sum(x == y for x, y in zip(li, ji)) / n, 3),
        "within_1": round(sum(abs(x - y) <= 1 for x, y in zip(li, ji)) / n, 3),
        "kappa_quadratic": kappa(li, ji, "quadratic"),
        "important_accuracy": round(sum(x == y for x, y in zip(bl, bj)) / n, 3),
        "important_kappa": kappa(bl, bj, k=2),
        "judge_overrates": sum(y > x for x, y in zip(li, ji)),
        "judge_underrates": sum(y < x for x, y in zip(li, ji)),
        "novel_agreement": round(sum(int(r["ln"]) == int(r["jn"]) for r in rows) / n, 3),
        "label_dist": dict(Counter(li)), "judge_dist": dict(Counter(ji)),
        "disagreements": [{"url": r["url"], "label": r["li"], "judge": r["ji"]} for r in rows if abs(r["li"] - r["ji"]) >= 2],
    }


def calibrate() -> dict:
    c = db()
    out = {}
    for ann in [r[0] for r in c.execute("SELECT DISTINCT annotator FROM labels")]:
        rows = c.execute("SELECT l.importance li, l.novel ln, j.importance ji, j.novel_claim jn, l.url FROM labels l "
                         "JOIN judged j USING(url) WHERE l.annotator=?", (ann,)).fetchall()
        if rows:
            out[ann] = agreement(rows)
    return out


# ---------------------------------------------------------------- інші моделі-судді на тій самій розмітці

ALT = """CREATE TABLE IF NOT EXISTS judged_alt (url TEXT, model TEXT, importance INTEGER, novel_claim INTEGER,
    category TEXT, seconds REAL, usd REAL, at TEXT, PRIMARY KEY (url, model))"""


async def try_model(model: str, concurrency: int = 4, progress=None) -> dict:
    """Той самий промпт judge-v1 іншою моделлю на всіх розмічених постах → judged_alt; основний дайджест не змінюється."""
    from radar_api import llm as llm_mod
    from radar_api.local import LocalModels
    s = Settings()
    s.fallback_model = ""
    llm = await LocalModels(s).llm(model) if model.startswith("local:") else llm_mod.build(s)
    c = db()
    c.execute(ALT)
    rows = c.execute("SELECT * FROM posts WHERE url IN (SELECT DISTINCT url FROM labels) ORDER BY url").fetchall()
    sem, done, failed, t0 = asyncio.Semaphore(concurrency), [0], [0], time.perf_counter()
    name = model.removeprefix("local:")

    async def one(row):
        async with sem:
            t = time.perf_counter()
            try:
                v, usd, _ = await judge_one(llm, row)
            except Exception:  # noqa: BLE001
                failed[0] += 1
            else:
                c.execute("INSERT OR REPLACE INTO judged_alt VALUES (?,?,?,?,?,?,?,?)",
                          (row["url"], name, v.importance, int(v.novel_claim), v.category, round(time.perf_counter() - t, 2),
                           usd, datetime.now().isoformat(timespec="seconds")))
                c.commit()
            done[0] += 1
            if progress:
                await progress(done[0], len(rows))
    await asyncio.gather(*(one(r) for r in rows))
    return {"model": name, "posts": len(rows), "failed": failed[0], "seconds": round(time.perf_counter() - t0, 1)}


def compare_models() -> dict:
    """Кожна модель-суддя проти кожного анотатора: основний суддя (judged) і ті, що перевірені через try_model."""
    c = db()
    c.execute(ALT)
    out = {}
    main_model = (c.execute("SELECT model FROM judged GROUP BY model ORDER BY COUNT(*) DESC LIMIT 1").fetchone() or ["?"])[0]
    for ann in [r[0] for r in c.execute("SELECT DISTINCT annotator FROM labels")]:
        res = []
        rows = c.execute("SELECT l.importance li, l.novel ln, j.importance ji, j.novel_claim jn, l.url FROM labels l "
                         "JOIN judged j USING(url) WHERE l.annotator=?", (ann,)).fetchall()
        if rows:
            res.append({"model": main_model, "main": True, "sec_per_post": None, **agreement(rows)})
        for (m,) in c.execute("SELECT DISTINCT model FROM judged_alt ORDER BY model").fetchall():
            rows = c.execute("SELECT l.importance li, l.novel ln, a.importance ji, a.novel_claim jn, l.url, a.seconds sec "
                             "FROM labels l JOIN judged_alt a USING(url) WHERE l.annotator=? AND a.model=?", (ann, m)).fetchall()
            if rows:
                res.append({"model": m, "main": False, "sec_per_post": round(sum(r["sec"] for r in rows) / len(rows), 1),
                            **agreement(rows)})
        out[ann] = res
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
    out["copies"] = share_verdicts(c)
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

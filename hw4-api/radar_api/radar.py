"""Ендпоінти веб-інтерфейсу «Радару»: дайджест, тренди, картки сутностей, канали й збір, розмітка й калібрування.

Тексти дружніх постів цей роутер не віддає ніколи: для них лише лічильники й категорії (SPEC, розділ 4).
"""
import asyncio
import json
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta, timezone

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query
from pydantic import BaseModel, Field

from radar_api import feed, judge
from radar_api.config import ROOT

EXCERPT = 420


class CollectRequest(BaseModel):
    channels: list[str] | None = Field(default=None, max_length=40, description="За замовчуванням — усі канали обох сторін")
    max_pages: int = Field(default=3, ge=1, le=10)
    judge_model: str | None = Field(default=None, pattern=r"^(auto|local:[\w.\-/]+(:[\w.\-]+)?)$",
                                    description="Хто оцінює нові пости: auto (OpenRouter) або local:<модель Ollama>")


class LabelIn(BaseModel):
    url: str = Field(pattern=r"^https://t\.me/[A-Za-z0-9_]{4,32}/\d{1,7}$")
    importance: int = Field(ge=0, le=3)
    novel: bool = False
    note: str = Field(default="", max_length=300)


_HISTORY: dict = {}


def history() -> str:
    if "text" not in _HISTORY:
        _HISTORY["text"] = feed.history_text(feed.FEED_FROM)
    return _HISTORY["text"]


def data_end(c, side: str | None = "hostile") -> str:
    """До якої дати зібрано більшість каналів: медіана останніх дат по каналах. Один докачаний живцем канал не
    робить тиждень «повним» — інакше дайджест за замовчуванням і тренди показували б майже порожній тиждень."""
    sql = "SELECT MAX(date) FROM publications" + (" WHERE side=?" if side else "") + " GROUP BY channel ORDER BY 1"
    lasts = [r[0] for r in c.execute(sql, (side,) if side else ()).fetchall() if r[0]]
    return lasts[(len(lasts) - 1) // 2][:10] if lasts else feed.FEED_FROM


def _period(c, d_from: str | None, d_to: str | None) -> tuple[str, str]:
    d_to = d_to or data_end(c)
    d_from = d_from or (date.fromisoformat(d_to) - timedelta(days=6)).isoformat()
    return d_from, d_to


def _new_keys(c) -> set[str]:
    return {r[0] for r in c.execute("SELECT key FROM entities WHERE seen_before_window=0")}


def _entities_view(raw: str, new: set[str], first: dict) -> list[dict]:
    out = []
    for e in json.loads(raw or "[]"):
        k = judge.entity_key(e["name"])
        out.append({**e, "key": k, "new": k in new, "first_seen": first.get(k)})
    return out


def make_router(api_key, limited, get_services, get_llm) -> APIRouter:
    r = APIRouter(prefix="/v1/radar", tags=["radar"])

    @r.get("/digest")
    def digest(d_from: str | None = Query(None, alias="from"), d_to: str | None = Query(None, alias="to"),
               limit: int = Query(25, ge=1, le=100), min_importance: int = Query(1, ge=0, le=3), key=Depends(api_key)):
        """Ворожі пости періоду за пріоритетом: importance судді + 1, якщо в пості сутність, нова для всієї історії."""
        c = feed.db()
        d_from, d_to = _period(c, d_from, d_to)
        new = _new_keys(c)
        first = {row[0]: row[1][:10] for row in c.execute("SELECT key, first_seen FROM entities")}
        rows = c.execute(
            "SELECT p.url, p.channel, p.date, p.text, p.hash, p.copies, j.importance, j.category, j.novel_claim, j.entities, "
            "j.why, j.amount FROM posts p JOIN judged j USING(url) WHERE p.side='hostile' AND p.date >= ? AND p.date < ? "
            "AND j.importance >= ? ORDER BY p.date, p.url", (d_from, d_to + " 99", min_importance)).fetchall()
        items, seen_text = [], {}
        for x in rows:
            if x["hash"] in seen_text:                 # той самий текст ще раз у періоді — це перепост, не новий пункт
                seen_text[x["hash"]]["also"].append({"url": x["url"], "channel": x["channel"], "date": x["date"][:16]})
                continue
            ents = _entities_view(x["entities"], new, first)
            fresh = [e for e in ents if e["new"] and e["first_seen"] and d_from <= e["first_seen"] <= d_to]
            prio = x["importance"] + (1 if fresh else 0)
            items.append({"url": x["url"], "channel": x["channel"], "date": x["date"][:16], "importance": x["importance"],
                          "priority": prio, "level": "високий" if prio >= 3 else "середній" if prio == 2 else "низький",
                          "category": x["category"], "novel_claim": bool(x["novel_claim"]), "why": x["why"],
                          "amount": x["amount"], "entities": ents, "new_entities": [e["name"] for e in fresh],
                          "excerpt": x["text"][:EXCERPT], "reposts": x["copies"] - 1, "also": []})
            seen_text[x["hash"]] = items[-1]
        items.sort(key=lambda i: i["date"], reverse=True)          # у межах пріоритету — найновіші вгорі
        items.sort(key=lambda i: (-i["priority"], -len(i["new_entities"])))
        total = dict(c.execute("SELECT side, COUNT(*) FROM posts WHERE date >= ? AND date < ? GROUP BY side",
                               (d_from, d_to + " 99")).fetchall())
        judged = c.execute("SELECT COUNT(*) FROM posts p JOIN judged j USING(url) WHERE p.date >= ? AND p.date < ?",
                           (d_from, d_to + " 99")).fetchone()[0]
        new_in_period = c.execute("SELECT COUNT(*) FROM entities WHERE seen_before_window=0 AND first_seen >= ? AND first_seen < ?",
                                  (d_from, d_to + " 99")).fetchone()[0]
        return {"from": d_from, "to": d_to, "posts": total, "judged": judged, "shown": min(limit, len(items)),
                "important": sum(1 for i in items if i["priority"] >= 2), "new_entities": new_in_period,
                "items": items[:limit], "spikes": trends_data(c, weeks=6)["spikes"]}

    def trends_data(c, weeks: int = 14) -> dict:
        rows = c.execute("SELECT date, side, categories, fundraising FROM posts").fetchall()
        by = defaultdict(Counter)                  # (side, week) -> категорія -> кількість
        fund = Counter()
        for x in rows:
            w = feed.week_of(x["date"])
            for cat in json.loads(x["categories"] or "[]"):
                by[(x["side"], w)][cat] += 1
            if x["fundraising"]:
                fund[(x["side"], w)] += 1
        last = data_end(c, None)                   # дати пізніше — лише окремі канали, зібрані живцем
        all_weeks = sorted(w for w in {w for _, w in by} if w <= feed.week_of(last))
        # остання неповна тиждень спотворює тренд: беремо лише тижні, де ≥ 4 днів даних
        if all_weeks and (date.fromisoformat(last) - date.fromisoformat(all_weeks[-1])).days < 3:
            all_weeks = all_weeks[:-1]
        all_weeks = all_weeks[-weeks:]
        cats = list(feed.CATEGORIES)
        series = {side: {cat: [by[(side, w)][cat] for w in all_weeks] for cat in cats} for side in ("hostile", "friendly")}
        spikes = []
        for cat in cats:
            s = series["hostile"][cat]
            if len(s) >= 5:
                base = sum(s[-5:-1]) / 4
                if s[-1] >= 8 and base and s[-1] >= 1.5 * base:
                    spikes.append({"category": cat, "week": all_weeks[-1], "count": s[-1], "baseline": round(base, 1),
                                   "change": f"+{round(100 * (s[-1] / base - 1))} %"})
        return {"weeks": all_weeks, "categories": cats, "series": series, "spikes": spikes,
                "fundraising": {side: [fund[(side, w)] for w in all_weeks] for side in ("hostile", "friendly")},
                "method": "категорії — словники основ слів (feed.CATEGORIES), без LLM; сплеск — тиждень ≥ 1.5× середнього 4 попередніх і ≥ 8 постів"}

    @r.get("/trends")
    def trends(weeks: int = Query(14, ge=4, le=30), key=Depends(api_key)):
        return trends_data(feed.db(), weeks)

    @r.get("/entities")
    def entities(q: str = Query("", max_length=80), only_new: bool = False, kind: str | None = None,
                 limit: int = Query(60, ge=1, le=300), key=Depends(api_key)):
        c = feed.db()
        sql, args = "SELECT * FROM entities WHERE 1=1", []
        if q:
            sql += " AND (key LIKE ? OR name LIKE ?)"
            args += [f"%{judge.entity_key(q)}%", f"%{q.strip()}%"]
        if only_new:
            sql += " AND seen_before_window=0"
        if kind:
            sql += f" AND kind IN ({','.join('?' * len(kind.split(',')))})"
            args += kind.split(",")
        sql += " ORDER BY texts DESC, mentions DESC, first_seen DESC LIMIT ?"
        args.append(limit)
        return [{**dict(x), "channels": json.loads(x["channels"]), "new": not x["seen_before_window"]}
                for x in c.execute(sql, args).fetchall()]

    @r.get("/terms")
    def terms(d_from: str | None = Query(None, alias="from", pattern=r"^\d{4}-\d{2}-\d{2}$"),
              d_to: str | None = Query(None, alias="to", pattern=r"^\d{4}-\d{2}-\d{2}$"),
              kind: str | None = Query(None, pattern=r"^[a-z,]{2,60}$"), limit: int = Query(80, ge=5, le=300),
              exclude: str = Query("", pattern=r"^[a-z,]{0,80}$"),
              key=Depends(api_key)):
        """Частота сутностей за період у ворожих постах (вердикти судді + акаунти й позивні кодом): гістограма, круги, хмара."""
        c = feed.db()
        d_from, d_to = d_from or feed.FEED_FROM, d_to or "2999-12-31"
        rows = c.execute("SELECT j.entities, p.channel, p.text, p.hash FROM posts p LEFT JOIN judged j ON p.url = j.url "
                         "WHERE p.side='hostile' AND p.date >= ? AND p.date < date(?, '+1 day')", (d_from, d_to)).fetchall()
        pubs, texts, chans, names, kinds = Counter(), defaultdict(set), defaultdict(set), defaultdict(Counter), defaultdict(Counter)
        for x in rows:
            for k, name, kd in judge.post_entities(x):
                pubs[k] += 1
                texts[k].add(x["hash"])
                chans[k].add(x["channel"])
                names[k][name] += 1
                kinds[k][kd] += 1
        count = Counter({k: len(v) for k, v in texts.items()})       # розмір = унікальні тексти, перепости окремо
        top_kind = {k: kinds[k].most_common(1)[0][0] for k in count}
        by_kind = Counter()
        for k, n in count.items():
            by_kind[top_kind[k]] += n
        new = _new_keys(c)
        items = [{"key": k, "name": names[k].most_common(1)[0][0], "kind": top_kind[k], "count": n,
                  "posts": pubs[k], "reposts": pubs[k] - n, "channels": len(chans[k]), "new": k in new}
                 for k, n in count.most_common()
                 if (not kind or top_kind[k] in kind.split(",")) and top_kind[k] not in exclude.split(",")][:limit]
        return {"from": d_from, "to": None if d_to == "2999-12-31" else d_to, "posts": len(rows), "texts": len({x["hash"] for x in rows}),
                "judged": sum(1 for x in rows if x["entities"] is not None), "distinct": len(count), "by_kind": dict(by_kind.most_common()), "items": items}

    @r.get("/entities/{ekey}")
    def entity(ekey: str, key=Depends(api_key)):
        c = feed.db()
        e = c.execute("SELECT * FROM entities WHERE key=?", (ekey,)).fetchone()
        if not e:
            raise HTTPException(404, "Сутність не знайдено")
        mentions, related, months, texts_seen = [], Counter(), Counter(), set()
        needle = e["name"].lstrip("@")[:40]                   # нік шукаємо і як «@нік», і як «t.me/нік»
        for x in c.execute("SELECT p.url, p.channel, p.date, p.text, p.hash, p.copies, j.importance, j.category, j.why, j.entities "
                           "FROM posts p LEFT JOIN judged j USING(url) WHERE p.side='hostile' AND (j.entities LIKE ? OR p.text LIKE ?) "
                           "ORDER BY p.date", (f"%{needle}%", f"%{needle}%")).fetchall():
            ents = judge.post_entities(x)
            if ekey not in [k for k, _, _ in ents]:
                continue
            months[x["date"][:7]] += 1
            if x["hash"] in texts_seen:                # перепост уже показаного тексту — лише в таймлайн
                continue
            texts_seen.add(x["hash"])
            mentions.append({"url": x["url"], "channel": x["channel"], "date": x["date"][:10], "importance": x["importance"],
                             "category": x["category"], "why": x["why"] or "", "excerpt": x["text"][:EXCERPT],
                             "reposts": x["copies"] - 1})
            for k, name, kd in ents:
                if k != ekey:
                    related[(k, name, kd)] += 1
        return {**dict(e), "mention_count": e["mentions"], "channels": json.loads(e["channels"]), "new": not e["seen_before_window"],
                "timeline": dict(sorted(months.items())), "mentions": mentions[-50:],
                "related": [{"key": k, "name": n, "kind": kd, "together": v} for (k, n, kd), v in related.most_common(12)]}

    @r.get("/channels")
    def channels(key=Depends(api_key)):
        c = feed.db()
        stats = {x["channel"]: dict(x) for x in c.execute(
            "SELECT channel, COUNT(*) posts, MAX(date) last, SUM(source='live') live FROM posts GROUP BY channel")}
        judged = dict(c.execute("SELECT p.channel, COUNT(*) FROM judged j JOIN posts p USING(url) GROUP BY p.channel").fetchall())
        # перепостили: публікації інших каналів з текстом, уперше виданим цим каналом, або «переслано з» його назви
        reposted = defaultdict(set)
        for x in c.execute("SELECT o.channel src, q.url FROM publications q JOIN texts t ON t.hash = q.hash "
                           "JOIN publications o ON o.url = t.first_url WHERE q.channel != o.channel "
                           "UNION SELECT ch.username, q.url FROM publications q JOIN channels ch ON q.forwarded_from = ch.title "
                           "WHERE q.channel != ch.username"):
            reposted[x["src"]].add(x["url"])
        copied = dict(c.execute("SELECT q.channel, COUNT(*) FROM publications q JOIN texts t ON t.hash = q.hash "
                                "WHERE t.first_url != q.url GROUP BY q.channel").fetchall())
        out = []
        for ch in c.execute("SELECT * FROM channels ORDER BY side DESC, folder, username"):
            s = stats.get(ch["username"], {})
            out.append({**dict(ch), "posts": s.get("posts", 0), "last": (s.get("last") or "")[:16], "live": s.get("live") or 0,
                        "judged": judged.get(ch["username"], 0),
                        "reposted": len(reposted.get(ch["username"], ())), "copies": copied.get(ch["username"], 0)})
        return out

    @r.post("/collect", status_code=202)
    async def collect(req: CollectRequest, bg: BackgroundTasks, key=Depends(limited), s=Depends(get_services)):
        c = feed.db()
        known = [x[0] for x in c.execute("SELECT username FROM channels")]
        chans = req.channels or known
        bad = [x for x in chans if x not in known]
        if bad:
            raise HTTPException(422, f"Невідомі канали: {bad}")
        if req.judge_model and req.judge_model != "auto":
            try:
                await s.local.llm(req.judge_model)
            except Exception as e:  # noqa: BLE001
                raise HTTPException(422, f"Модель {req.judge_model} недоступна: {e}") from e
        jid = await s.store.job_create("collect", key.name, {"channels": chans, "judge_model": req.judge_model or "auto"})
        bg.add_task(run_collect, jid, chans, req.max_pages, s, req.judge_model)
        return {"job_id": jid, "status": "queued", "status_url": f"/v1/jobs/{jid}"}

    async def run_collect(jid: str, chans: list[str], max_pages: int, s, judge_model: str | None = None):
        """Збір → суддя для нових ворожих постів → перерахунок новизни. Збір синхронний (requests) — у потоці."""
        await s.store.job_update(jid, {"status": "running", "total": len(chans) + 2, "progress": 0})
        results, new_urls = [], []
        try:
            for i, ch in enumerate(chans):
                try:
                    res = await asyncio.to_thread(feed.collect, ch, max_pages, lambda *_: None)
                except Exception as e:  # noqa: BLE001 — один канал не валить увесь збір
                    res = {"channel": ch, "error": str(e)[:200]}
                new_urls += res.get("new_urls", [])
                results.append({k: v for k, v in res.items() if k != "new_urls"})
                await s.store.job_update(jid, {"progress": i + 1, "result": results})
            hostile_new = [u for u in new_urls if feed.db().execute("SELECT side FROM posts WHERE url=?", (u,)).fetchone()[0] == "hostile"]
            jr = await judge.run(only_new=hostile_new, concurrency=12, log=lambda *_: None, model=judge_model) if hostile_new else {"judged": 0, "usd": 0}
            await s.store.job_update(jid, {"progress": len(chans) + 1})
            nv = await asyncio.to_thread(judge.novelty, history())
            results.append({"judge": jr, "novelty": nv, "new_posts": len(new_urls)})
            await s.store.job_update(jid, {"status": "done", "progress": len(chans) + 2, "result": results,
                                           "usd": jr.get("usd", 0), "finished": datetime.now(timezone.utc).isoformat(timespec="seconds")})
        except Exception as e:  # noqa: BLE001
            await s.store.job_update(jid, {"status": "failed", "error": str(e)[:300], "result": results})

    # ------------------------------------------------------------ розмітка (сліпа: без оцінки судді й чужої мітки)
    @r.get("/labels/next")
    def label_next(annotator: str = Query("human", pattern=r"^[a-z0-9_-]{2,20}$"), key=Depends(api_key)):
        c = feed.db()
        pool = c.execute("SELECT l.url FROM labels l WHERE l.annotator='claude' AND l.url NOT IN "
                         "(SELECT url FROM labels WHERE annotator=?) ORDER BY l.url", (annotator,)).fetchall()
        done = c.execute("SELECT COUNT(*) FROM labels WHERE annotator=?", (annotator,)).fetchone()[0]
        total = c.execute("SELECT COUNT(*) FROM labels WHERE annotator='claude'").fetchone()[0]
        if not pool:
            return {"done": done, "total": total, "post": None}
        p = c.execute("SELECT url, channel, date, text FROM posts WHERE url=?", (pool[0][0],)).fetchone()
        return {"done": done, "total": total, "post": {**dict(p), "date": p["date"][:16]}}

    @r.post("/labels")
    def label_save(lab: LabelIn, annotator: str = Query("human", pattern=r"^[a-z0-9_-]{2,20}$"), key=Depends(api_key)):
        if annotator == "claude":
            raise HTTPException(422, "Мітки claude не змінюються через UI")
        c = feed.db()
        if not c.execute("SELECT 1 FROM posts WHERE url=?", (lab.url,)).fetchone():
            raise HTTPException(404, "Пост не знайдено")
        c.execute("INSERT OR REPLACE INTO labels VALUES (?,?,?,?,?,?)", (lab.url, annotator, lab.importance, int(lab.novel),
                                                                         lab.note, datetime.now().isoformat(timespec="seconds")))
        c.commit()
        return {"saved": True}

    @r.get("/calibration")
    def calibration(key=Depends(api_key)):
        res = judge.calibrate()
        c = feed.db()
        both = c.execute("SELECT a.importance, b.importance FROM labels a JOIN labels b USING(url) "
                         "WHERE a.annotator='claude' AND b.annotator='human'").fetchall()
        agree = None
        if both:
            a, b = [x[0] for x in both], [x[1] for x in both]
            agree = {"n": len(both), "exact": round(sum(x == y for x, y in zip(a, b)) / len(both), 3),
                     "kappa_quadratic": judge.kappa(a, b, "quadratic")}
        return {"judge": judge.JUDGE_VERSION, "by_annotator": res, "claude_vs_human": agree,
                "note": "мітки claude — LLM-анотатор за тією ж рубрикою (не людина); людські — вкладка «Розмітка»"}

    class TryModel(BaseModel):
        model: str = Field(pattern=r"^(auto|local:[\w.\-/]+(:[\w.\-]+)?)$")

    @r.get("/calibration/models")
    def calibration_models(key=Depends(api_key)):
        """Моделі-судді на тій самій розмітці: основний суддя дайджесту й перевірені через POST /calibration/models."""
        return {"judge": judge.JUDGE_VERSION, "by_annotator": judge.compare_models()}

    @r.post("/calibration/models", status_code=202)
    async def calibration_try(req: TryModel, bg: BackgroundTasks, key=Depends(limited), s=Depends(get_services)):
        """Прогнати модель (зазвичай локальну, $0) на розмічених постах тим самим промптом; дайджест не змінюється."""
        if key.group == "public":
            raise HTTPException(403, "Публічний ключ не запускає моделі")
        if req.model != "auto":
            try:
                await s.local.llm(req.model)
            except Exception as e:  # noqa: BLE001
                raise HTTPException(422, f"Модель {req.model} недоступна: {e}") from e
        jid = await s.store.job_create("try_model", key.name, {"model": req.model})

        async def work():
            await s.store.job_update(jid, {"status": "running", "progress": 0})

            async def progress(done, total):
                await s.store.job_update(jid, {"progress": done, "total": total})
            try:
                res = await judge.try_model(req.model, progress=progress)
                await s.store.job_update(jid, {"status": "done", "result": [res], "progress": res["posts"],
                                               "finished": datetime.now(timezone.utc).isoformat(timespec="seconds")})
            except Exception as e:  # noqa: BLE001
                await s.store.job_update(jid, {"status": "failed", "error": str(e)[:300]})
        bg.add_task(work)
        return {"job_id": jid, "status": "queued", "status_url": f"/v1/jobs/{jid}"}

    @r.get("/pipeline")
    def pipeline_view(key=Depends(api_key)):
        """Етапи для вкладки «Пайплайн» (radar_api/pipeline.py) і живі цифри кожного з бази радару."""
        from radar_api.pipeline import STAGES
        c = feed.db()
        q = lambda sql: c.execute(sql).fetchone()
        side = dict(c.execute("SELECT side, COUNT(*) FROM channels GROUP BY side").fetchall())
        pubs, texts = q("SELECT COUNT(*), COUNT(DISTINCT hash) FROM publications")
        kinds = dict(c.execute("SELECT kind, COUNT(*) FROM entities GROUP BY kind").fetchall())
        cands = q("SELECT COUNT(DISTINCT hash) FROM posts WHERE side='hostile' AND (fundraising=1 OR categories!='[]')")[0]
        judged, usd = q("SELECT COUNT(*), ROUND(SUM(usd), 2) FROM judged")
        judged_texts = q("SELECT COUNT(DISTINCT p.hash) FROM judged j JOIN publications p ON p.url = j.url")[0]
        ents, new = q("SELECT COUNT(*), SUM(seen_before_window=0) FROM entities")
        first, last = q("SELECT MIN(date), MAX(date) FROM publications")
        labels = q("SELECT COUNT(DISTINCT url) FROM labels")[0]
        cal = ROOT / "evals" / "results" / "judge-calibration.json"
        kappa = json.loads(cal.read_text(encoding="utf-8")).get("claude", {}).get("kappa_quadratic") if cal.exists() else None
        stats = {
            "collect": [f"{sum(side.values())} каналів: {side.get('hostile', 0)} ворожих, {side.get('friendly', 0)} дружніх"],
            "ingest": [f"{pubs} публікацій → {texts} унікальних текстів", f"{pubs - texts} копій (перепостів)"],
            "features": [f"акаунтів {kinds.get('account', 0)} · позивних {kinds.get('callsign', 0)}",
                         f"карток {kinds.get('card', 0)} · гаманців {kinds.get('wallet', 0)}"],
            "judge": [f"оцінено {judged_texts} з {cands} текстів-кандидатів", f"${usd or 0}; {judged - judged_texts} копій — тим самим вердиктом"],
            "entities": [f"{ents} сутностей, з них {new or 0} нових"],
            "radar": [f"дані {(first or '')[:10]} — {(last or '')[:10]}"],
            "eval": [f"{labels} постів розмічено" + (f", κ квадратичний {kappa:.2f}" if kappa is not None else "")],
        }
        return {"stages": STAGES, "stats": stats}

    @r.get("/summary")
    def summary(key=Depends(api_key)):
        c = feed.db()
        return {"posts": feed.stats(), "judged": c.execute("SELECT COUNT(*), ROUND(SUM(usd), 4) FROM judged").fetchone()[:],
                "entities": c.execute("SELECT COUNT(*), SUM(seen_before_window=0) FROM entities").fetchone()[:],
                "labels": dict(c.execute("SELECT annotator, COUNT(*) FROM labels GROUP BY annotator").fetchall())}

    return r

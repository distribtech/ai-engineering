"""Redis: кеш відповідей, ліміт запитів, добовий бюджет на ключ, фонові задачі, дії на підтвердження.

Чому Redis, а не словник у процесі: стан спільний для кількох worker'ів uvicorn і переживає перезапуск API.
"""
import hashlib
import json
import time
import uuid
from datetime import datetime, timezone

from redis.asyncio import Redis

PREFIX = "radar"


def norm_query(q: str) -> str:
    """Нормалізація для ключа кешу: регістр, пробіли, кінцеві розділові знаки. «Що нового?» і «що  нового» — одне."""
    return " ".join(q.lower().split()).strip(" ?!.")


def cache_key(question: str, *, model: str, system_version: str, tools_version: str, group: str,
              corpus: str, memory: str = "") -> str:
    """Ключ містить усе, від чого залежить відповідь: запит, модель, версії промпту й описів інструментів,
    групу доступу (public не має бачити відповідь, зібрану з повних текстів для osint-analyst), версію корпусу
    і профіль пам'яті аналітика."""
    raw = json.dumps({"q": norm_query(question), "m": model, "s": system_version, "t": tools_version, "g": group,
                      "c": corpus, "mem": memory}, ensure_ascii=False, sort_keys=True)
    return f"{PREFIX}:cache:" + hashlib.sha256(raw.encode()).hexdigest()


def seconds_to_utc_midnight(now: float | None = None) -> int:
    t = datetime.fromtimestamp(now or time.time(), timezone.utc)
    return max(1, 86400 - (t.hour * 3600 + t.minute * 60 + t.second))


class Store:
    def __init__(self, redis: Redis):
        self.r = redis

    # ------------------------------------------------------------ кеш
    async def cache_get(self, key: str) -> dict | None:
        raw = await self.r.get(key)
        return json.loads(raw) if raw else None

    async def cache_set(self, key: str, value: dict, ttl: int):
        await self.r.set(key, json.dumps(value, ensure_ascii=False), ex=ttl)
        await self.r.set(key + ":stale", json.dumps(value, ensure_ascii=False), ex=ttl * 8)   # для деградації

    async def cache_stale(self, key: str) -> dict | None:
        raw = await self.r.get(key + ":stale")
        return json.loads(raw) if raw else None

    # ------------------------------------------------------------ ліміт запитів: фіксоване вікно 60 с
    async def hit_rate(self, key_name: str, limit: int, window: int = 60) -> tuple[bool, int, int]:
        """(дозволено, скільки вже, через скільки секунд вікно скинеться). INCR і EXPIRE NX — в одній транзакції
        MULTI/EXEC: якщо процес впаде між ними, ключ без TTL не заблокує клієнта назавжди."""
        k = f"{PREFIX}:rate:{key_name}:{int(time.time() // window)}"
        async with self.r.pipeline(transaction=True) as p:
            p.incr(k)
            p.expire(k, window, nx=True)
            p.ttl(k)
            count, _, ttl = await p.execute()
        return count <= limit, count, max(int(ttl), 1)

    # ------------------------------------------------------------ бюджет у $ на добу (UTC)
    def _budget_key(self, key_name: str) -> str:
        return f"{PREFIX}:budget:{key_name}:{datetime.now(timezone.utc):%Y-%m-%d}"

    async def spent(self, key_name: str) -> float:
        return float(await self.r.get(self._budget_key(key_name)) or 0)

    async def add_spent(self, key_name: str, usd: float) -> float:
        k = self._budget_key(key_name)
        async with self.r.pipeline(transaction=True) as p:
            p.incrbyfloat(k, usd)
            p.expire(k, 2 * 86400, nx=True)
            total, _ = await p.execute()
        return float(total)

    async def reserve(self, key_name: str, amount: float, daily: float) -> bool:
        """Резерв до виклику моделі: INCRBYFLOAT атомарний, тож з 20 одночасних запитів ліміт перейде не більше ніж
        на один резерв, і той одразу відкочується. Без резерву всі 20 бачили б «витрачено мало» і проходили."""
        total = await self.add_spent(key_name, amount)
        if total > daily + 1e-9:
            await self.add_spent(key_name, -amount)
            return False
        return True

    async def settle(self, key_name: str, reserved: float, actual: float) -> float:
        """Після запиту: замість резерву лишається фактична вартість."""
        return await self.add_spent(key_name, actual - reserved)

    # ------------------------------------------------------------ фонові задачі
    async def job_create(self, kind: str, owner: str, params: dict) -> str:
        jid = uuid.uuid4().hex[:12]
        await self.job_update(jid, {"id": jid, "kind": kind, "owner": owner, "params": params, "status": "queued",
                                    "progress": 0, "created": datetime.now(timezone.utc).isoformat(timespec="seconds")})
        await self.r.sadd(f"{PREFIX}:jobs:active", jid)
        return jid

    async def job_update(self, jid: str, fields: dict, ttl: int = 7 * 86400):
        cur = await self.job_get(jid) or {}
        cur.update(fields)
        await self.r.set(f"{PREFIX}:job:{jid}", json.dumps(cur, ensure_ascii=False), ex=ttl)
        if cur.get("status") in ("done", "failed", "interrupted"):
            await self.r.srem(f"{PREFIX}:jobs:active", jid)

    async def job_get(self, jid: str) -> dict | None:
        raw = await self.r.get(f"{PREFIX}:job:{jid}")
        return json.loads(raw) if raw else None

    async def jobs_interrupted_on_start(self) -> list[str]:
        """BackgroundTasks живуть у процесі API: після перезапуску незавершені задачі не продовжаться. Чесно
        позначаємо їх interrupted, щоб клієнт не чекав вічно, і він може запустити задачу знову."""
        ids = [j.decode() if isinstance(j, bytes) else j for j in await self.r.smembers(f"{PREFIX}:jobs:active")]
        for jid in ids:
            await self.job_update(jid, {"status": "interrupted", "error": "сервер перезапущено під час виконання; "
                                                                           "запустіть задачу ще раз"})
        return ids

    async def jobs_by_state(self) -> dict:
        ids = [j.decode() if isinstance(j, bytes) else j for j in await self.r.smembers(f"{PREFIX}:jobs:active")]
        out = {"queued": 0, "running": 0}
        for jid in ids:
            j = await self.job_get(jid)
            if j and j["status"] in out:
                out[j["status"]] += 1
        return out

    # ------------------------------------------------------------ дії на підтвердження людиною
    async def action_put(self, owner: str, tool: str, args: dict, trace_id: str, ttl: int = 3600) -> str:
        aid = uuid.uuid4().hex[:12]
        await self.r.set(f"{PREFIX}:action:{aid}", json.dumps(
            {"id": aid, "owner": owner, "tool": tool, "args": args, "trace_id": trace_id, "status": "pending"},
            ensure_ascii=False), ex=ttl)
        return aid

    async def action_get(self, aid: str) -> dict | None:
        raw = await self.r.get(f"{PREFIX}:action:{aid}")
        return json.loads(raw) if raw else None

    async def action_set(self, aid: str, rec: dict):
        await self.r.set(f"{PREFIX}:action:{aid}", json.dumps(rec, ensure_ascii=False), ex=86400)

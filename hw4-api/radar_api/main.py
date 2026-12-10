"""API «Радару зборів»: клієнт → ключ, ліміт, бюджет → кеш → guard_in → агент ДЗ3 → guard_out → відповідь / SSE.

    uv run uvicorn radar_api.main:app --port 8040        # документація: http://127.0.0.1:8040/docs
    curl -H "X-API-Key: $KEY" -d '{"question":"..."}' -H 'content-type: application/json' localhost:8040/v1/ask
"""
import asyncio
import hmac
import json
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timezone

from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException, Request
from pydantic import BaseModel, Field
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from radar_api import config
from radar_api.agent import RadarAgent
from radar_api.config import ApiKey, Settings
from radar_api.hw3 import LIMITS, tools, warm_tool_threads
from radar_api.llm import FallbackLLM, ProviderDown
from radar_api.local import LocalModels, NoTools, UnknownModel
from radar_api.obs import Metrics, ProviderAlert, Trace, TraceSink, instrument_retrieval
from radar_api.schemas import (ActionResult, AskRequest, AskResponse, DigestRequest, Job, JobAccepted)
from radar_api.store import Store, cache_key, seconds_to_utc_midnight

DIGEST_Q = ("Що нового й важливого опублікував канал {ch} у {month_uk}: нова техніка, потреби фронту (на що збирають), "
            "гроші (суми, реквізити). 3–5 пунктів, у кожному дата й посилання на пост. Шукай з фільтром channel={ch} "
            "і датами {date_from}–{date_to}.")
MIN_RESERVE = 0.0005        # менше — не вистачить навіть на один крок моделі
MONTHS = {"2026-08": ("серпні 2026", "2026-08-01", "2026-08-31"), "2026-09": ("вересні 2026", "2026-09-01", "2026-09-30"),
          "2026-10": ("жовтні 2026", "2026-10-01", "2026-10-31")}


@dataclass
class Services:
    settings: Settings
    store: Store
    llm: FallbackLLM
    agent: RadarAgent
    metrics: Metrics
    alert: ProviderAlert
    sink: TraceSink
    corpus: str
    redis: object = None
    mcp: dict | None = None
    local: LocalModels | None = None

    def __post_init__(self):
        if self.local is None:       # метрики викликів локальних моделей — в ті самі лічильники з provider="local"
            self.local = LocalModels(self.settings, lambda kind, provider, code: self.metrics.llm_calls.labels(provider, kind).inc())


def build_services(settings: Settings) -> Services:
    """Усе важке створюється один раз: Redis-клієнт, два AsyncOpenAI, MCP-сервери для груп доступу, моделі пошуку."""
    from redis.asyncio import Redis

    from radar_api import llm as llm_mod
    from radar_api.hw3 import Faults, MCPBridge, MemoryStore, faults, tools_channels

    metrics = Metrics()
    alert = ProviderAlert(metrics, config.LOGS / "alerts.jsonl", settings.alert_window_s, settings.alert_min_calls,
                          settings.alert_error_share, settings.alert_cooldown_s, settings.alert_webhook, settings.alert_chat_id)
    llm = llm_mod.build(settings)
    llm.on_event = make_llm_listener(metrics, alert, llm)
    redis = Redis.from_url(settings.redis_url)
    groups = sorted({k.group for k in settings.api_keys.values()} | {"osint-analyst"})
    mcp = {g: MCPBridge(g) for g in groups}
    memory = MemoryStore(config.ROOT / "output" / "memory.json", channels=set(tools_channels()))
    agent = RadarAgent(llm, mcp, memory, metrics, system_version=settings.system_version,
                       tools_version=settings.tools_version, watchlist_db=config.ROOT / "output" / "watchlist.db",
                       faults=Faults(faults.from_env()))
    return Services(settings, Store(redis), llm, agent, metrics, alert, TraceSink(config.LOGS / "traces.jsonl"),
                    config.corpus_version(), redis, mcp)


def make_llm_listener(metrics: Metrics, alert: ProviderAlert, llm):
    def on_event(kind: str, provider: str, code: str):
        metrics.llm_calls.labels(provider, kind).inc()
        if kind == "error":
            metrics.provider_errors.labels(provider, code).inc()
        if kind == "fallback":
            metrics.fallbacks.inc()
        if kind in ("ok", "error") or (kind == "skipped" and code == "breaker"):
            alert.observe(provider, kind == "ok")      # пропуск через breaker — теж відмова: основна лежить
        for name, st in llm.state().items():
            metrics.breaker_open.labels(name).set(1 if st["breaker_open"] else 0)
    return on_event


def create_app(services: Services | None = None, warmup: bool = True) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if services is None:
            s = build_services(Settings())
            if warmup:   # embeddings і reranker вантажаться ~20 с: до першого запиту, не в його таймаут
                await asyncio.to_thread(warm_tool_threads)
                instrument_retrieval()
            app.state.services = s
        else:
            app.state.services = services
        st = app.state.services
        interrupted = await st.store.jobs_interrupted_on_start()
        if interrupted:
            st.sink.write({"trace_id": "startup", "stage": "jobs_interrupted", "jobs": interrupted})
        yield
        if services is None:
            for b in (st.mcp or {}).values():
                b.close()
            await st.redis.aclose()

    app = FastAPI(title="Радар зборів — API", version="0.4.0", lifespan=lifespan)

    @app.middleware("http")
    async def count(request: Request, call_next):
        st = getattr(request.app.state, "services", None)
        t = time.perf_counter()
        if st:
            st.metrics.inflight.inc()
        try:
            resp = await call_next(request)
        finally:
            if st:
                st.metrics.inflight.dec()
        if st and request.url.path.startswith("/v1/"):
            ep = request.scope.get("route").path if request.scope.get("route") else request.url.path
            st.metrics.requests.labels(ep, str(resp.status_code)).inc()
            st.metrics.request_seconds.labels(ep).observe(time.perf_counter() - t)
        return resp

    # ------------------------------------------------------------ залежності
    def get_services(request: Request) -> Services:
        return request.app.state.services

    def get_llm(request: Request):
        """Тести підміняють модель: app.dependency_overrides[get_llm] = lambda: FakeLLM(...)"""
        return request.app.state.services.llm

    async def api_key(x_api_key: str = Header(default="", alias="X-API-Key"),
                      s: Services = Depends(get_services)) -> ApiKey:
        for k, v in s.settings.api_keys.items():
            if x_api_key and hmac.compare_digest(k, x_api_key):
                return v
        raise HTTPException(401, "Потрібен заголовок X-API-Key з дійсним ключем")

    async def limited(key: ApiKey = Depends(api_key), s: Services = Depends(get_services)) -> ApiKey:
        ok, count, reset = await s.store.hit_rate(key.name, s.settings.rate_per_minute)
        if not ok:
            s.metrics.rate_limited.labels("rate").inc()
            raise HTTPException(429, f"Ліміт {s.settings.rate_per_minute} запитів за хвилину вичерпано",
                                headers={"Retry-After": str(reset)})
        spent = await s.store.spent(key.name)
        s.metrics.budget_used.labels(key.name).set(spent / s.settings.daily_usd if s.settings.daily_usd else 0)
        if spent >= s.settings.daily_usd:
            s.metrics.rate_limited.labels("budget").inc()
            raise HTTPException(429, f"Добовий бюджет ключа ${s.settings.daily_usd} вичерпано (витрачено ${spent:.4f})",
                                headers={"Retry-After": str(seconds_to_utc_midnight())})
        return key

    app.state.get_llm = get_llm
    app.state.get_services = get_services
    from radar_api.radar import make_router      # веб-інтерфейс «Радару»: дайджест, тренди, сутності, збір, розмітка
    app.include_router(make_router(api_key, limited, get_services, get_llm))

    @app.get("/", include_in_schema=False)
    async def ui():
        return FileResponse(config.ROOT / "radar_api" / "static" / "index.html")

    # ------------------------------------------------------------ вибір моделі: auto або локальна з Ollama
    async def pick(req: AskRequest, s: Services, default):
        try:
            return await s.local.llm(req.model, tools=True) or default
        except UnknownModel as e:
            raise HTTPException(422, f"Модель {e} не встановлена в Ollama") from e
        except NoTools as e:
            raise HTTPException(422, f"Модель {e} не вміє викликати інструменти (пошук) — у «Радарі» використовуються лише "
                                     f"моделі з інструментами (qwen3, gemma4…)") from e

    class ModelAction(BaseModel):
        name: str = Field(pattern=r"^[\w.\-/]+(:[\w.\-]+)?$", max_length=80)

    @app.get("/v1/models")
    async def models(key: ApiKey = Depends(api_key), s: Services = Depends(get_services)):
        """auto (OpenRouter → запасна) і локальні моделі Ollama: розмір, чи завантажена, скільки VRAM; GPU загалом."""
        out = await s.local.list()
        st = s.llm.state()
        auto = {"id": "auto", "name": f"{s.settings.primary_model} → {s.settings.fallback_model}",
                "available": bool(s.settings.primary_key) or bool(s.settings.fallback_model),
                "primary_key": bool(s.settings.primary_key),
                "primary_breaker_open": st.get("primary", {}).get("breaker_open", False)}
        return {"auto": auto, **out}

    @app.post("/v1/models/{action}")
    async def model_action(action: str, body: ModelAction, key: ApiKey = Depends(limited), s: Services = Depends(get_services)):
        """Завантажити модель у GPU (keep_alive 30 хв) або вивантажити. Публічному ключу — ні: це ресурс сервера."""
        if key.group == "public":
            raise HTTPException(403, "Публічний ключ не керує моделями")
        if action not in ("load", "unload"):
            raise HTTPException(404, "Дія: load або unload")
        try:
            await (s.local.load(body.name) if action == "load" else s.local.unload(body.name))
        except UnknownModel as e:
            raise HTTPException(422, f"Модель {e} не встановлена в Ollama") from e
        except Exception as e:  # noqa: BLE001
            raise HTTPException(503, f"Ollama: {type(e).__name__}: {str(e)[:200]}") from e
        return await s.local.list()

    # ------------------------------------------------------------ спільна логіка /ask і /ask/stream
    async def run_ask(req: AskRequest, key: ApiKey, s: Services, llm, endpoint: str, emit=None) -> tuple[dict, Trace]:
        trace = Trace(key.name, endpoint, s.sink)
        ck = cache_key(req.question, model=req.model if req.model and req.model != "auto" else s.settings.primary_model, system_version=s.settings.system_version,
                       tools_version=s.settings.tools_version, group=key.group, corpus=s.corpus,
                       memory=s.agent.memory.block(key.name) if s.agent.memory else "")
        if not req.no_cache:
            with trace.span("cache") as sp:
                hit = await s.store.cache_get(ck)
                sp.update(result="hit" if hit else "miss")
            s.metrics.cache.labels("hit" if hit else "miss").inc()
            if hit:
                if emit:
                    await emit("token", hit["answer"])
                trace.finish(cached=True, usd=0, stop=hit["stop"], question=req.question)
                return {**hit, "cached": True, "usd": 0.0, "seconds": 0.0, "pending_actions": [], "guard": []}, trace
        remaining = s.settings.daily_usd - await s.store.spent(key.name)
        reserved = round(min(LIMITS["max_usd"], remaining), 6)
        if reserved < MIN_RESERVE or not await s.store.reserve(key.name, reserved, s.settings.daily_usd):
            s.metrics.rate_limited.labels("budget").inc()
            trace.finish(question=req.question, stop="budget")
            raise HTTPException(429, f"Добовий бюджет ключа ${s.settings.daily_usd} вичерпано або зарезервовано "
                                     f"іншими запитами", headers={"Retry-After": str(seconds_to_utc_midnight())})
        limits = {"max_usd": reserved}       # ліміт агента = резерв: запит не витратить більше, ніж зарезервовано
        spent_box = {"usd": 0.0}
        try:
            out = await s.agent.ask(req.question, user=key.name, group=key.group, trace=trace, emit=emit,
                                    limits=limits, store=s.store, llm=llm)
        except ProviderDown as e:
            trace.add("model", error=str(e)[:300])
            stale = await s.store.cache_stale(ck)
            if stale:
                s.metrics.degraded.labels("stale_cache").inc()
                if emit:
                    await emit("token", stale["answer"])
                trace.finish(degraded="stale_cache", question=req.question)
                return {**stale, "cached": True, "degraded": "stale_cache", "usd": 0.0, "seconds": 0.0,
                        "pending_actions": [], "guard": []}, trace
            s.metrics.degraded.labels("unavailable").inc()
            trace.finish(degraded="unavailable", question=req.question, error=str(e)[:300])
            local = req.model not in (None, "auto")
            raise HTTPException(503, f"Локальна модель {req.model.removeprefix('local:')} не відповіла: {str(e)[:160]}" if local
                                else "Моделі зараз недоступні (основна й запасна). Спробуйте за хвилину.",
                                headers={"Retry-After": "60", "X-Trace-Id": trace.id}) from e
        else:
            spent_box["usd"] = out["usd"]
        finally:
            total = await s.store.settle(key.name, reserved, spent_box["usd"])
            s.metrics.budget_used.labels(key.name).set(total / s.settings.daily_usd if s.settings.daily_usd else 0)
        if out["usd"]:
            s.metrics.cost.labels(key.name).inc(out["usd"])
        for stage, ms in trace.stage_ms().items():
            s.metrics.stage_seconds.labels(stage).observe(ms / 1000)
        statuses = {c["status"] for c in out["tool_calls"]}
        cacheable = (out["stop"] == "answer" and not out.get("blocked") and not out["pending_actions"]
                     and not out["partial"] and set(out["providers"]) <= {"primary"}
                     and not statuses & {"error", "unavailable", "schema_error", "blocked", "pending", "denied"}
                     and not any(c["name"] in tools.SIDE_EFFECTS | {"remember"} for c in out["tool_calls"]))
        model = out["providers"][-1] if out["providers"] else None
        result = {"answer": out["answer"], "sources": out.get("sources", []), "trace_id": trace.id, "cached": False,
                  "degraded": "no", "partial": out["partial"], "stop": out["stop"].split(":")[0],
                  "model": {"primary": s.settings.primary_model, "fallback": s.settings.fallback_model,
                            "local": (req.model or "").removeprefix("local:")}.get(model, model),
                  "usd": out["usd"], "seconds": out.get("seconds", 0.0), "guard": out["guard"],
                  "pending_actions": out["pending_actions"]}
        if cacheable:
            await s.store.cache_set(ck, {k: result[k] for k in ("answer", "sources", "trace_id", "stop", "model", "partial")},
                                    s.settings.cache_ttl)
        trace.finish(question=req.question, answer=out["answer"], stop=out["stop"], usd=out["usd"],
                     tokens_in=out["tokens_in"], tokens_out=out["tokens_out"], cached_tokens=out["cached_tokens"],
                     providers=out["providers"], tool_calls=[{k: c[k] for k in ("name", "status", "ms", "attempts")}
                                                             for c in out["tool_calls"]],
                     guard=out["guard"], cacheable=cacheable, dont_know=out.get("dont_know"))
        return result, trace

    # ------------------------------------------------------------ ендпоінти
    @app.get("/health")
    async def health(s: Services = Depends(get_services)):
        try:
            redis_ok = bool(await s.store.r.ping())
        except Exception:  # noqa: BLE001
            redis_ok = False
        return {"ok": redis_ok, "redis": redis_ok, "models": s.llm.state(), "corpus": s.corpus}

    @app.get("/metrics")
    async def metrics(s: Services = Depends(get_services)):
        for state, n in (await s.store.jobs_by_state()).items():
            s.metrics.jobs.labels(state).set(n)
        return PlainTextResponse(generate_latest(s.metrics.registry), media_type=CONTENT_TYPE_LATEST)

    @app.post("/v1/ask", response_model=AskResponse)
    async def ask(req: AskRequest, key: ApiKey = Depends(limited), s: Services = Depends(get_services),
                  llm=Depends(get_llm)):
        result, trace = await run_ask(req, key, s, await pick(req, s, llm), "/v1/ask")
        return JSONResponse(AskResponse(**result).model_dump(), headers={"X-Trace-Id": trace.id})

    @app.post("/v1/ask/stream")
    async def ask_stream(req: AskRequest, request: Request, key: ApiKey = Depends(limited),
                         s: Services = Depends(get_services), llm=Depends(get_llm)):
        """SSE: meta → token… (tool, step) → done | error. Перший токен — у радар_ttft_seconds."""
        llm = await pick(req, s, llm)
        queue: asyncio.Queue = asyncio.Queue()
        t0 = time.perf_counter()
        first = {"sent": False}

        async def emit(event: str, data):
            if event == "token" and not first["sent"]:
                first["sent"] = True
                s.metrics.ttft_seconds.observe(time.perf_counter() - t0)
            await queue.put((event, data))

        async def work():
            try:
                result, trace = await run_ask(req, key, s, llm, "/v1/ask/stream", emit)
                await queue.put(("done", AskResponse(**result).model_dump()))
            except HTTPException as e:
                await queue.put(("error", {"status": e.status_code, "detail": e.detail,
                                           "retry_after": (e.headers or {}).get("Retry-After")}))
            except Exception as e:  # noqa: BLE001 — клієнт отримує подію error, а не обірване з'єднання
                await queue.put(("error", {"status": 500, "detail": f"{type(e).__name__}"}))
            finally:
                await queue.put(None)

        task = asyncio.create_task(work())

        async def events():
            try:
                yield sse("meta", {"model": (req.model or "").removeprefix("local:") if req.model not in (None, "auto")
                                   else s.settings.primary_model})
                while True:
                    item = await queue.get()
                    if item is None:
                        break
                    yield sse(*item)
            finally:
                if not task.done():      # клієнт пішов: зупиняємо агента, щоб не платити за відповідь, яку не прочитають
                    task.cancel()
        return StreamingResponse(events(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.get("/v1/traces/{trace_id}")
    async def get_trace(trace_id: str, key: ApiKey = Depends(api_key), s: Services = Depends(get_services)):
        rec = s.sink.get(trace_id)
        if not rec or rec.get("key") != key.name:
            raise HTTPException(404, "Trace не знайдено")
        return rec

    # ------------------------------------------------------------ фонова задача: дайджест каналів за місяць
    @app.post("/v1/jobs/digest", status_code=202, response_model=JobAccepted)
    async def digest(req: DigestRequest, bg: BackgroundTasks, key: ApiKey = Depends(limited),
                     s: Services = Depends(get_services), llm=Depends(get_llm)):
        hostile = [c for c in config.channels_by_side().get("hostile", [])]
        chans = req.channels or hostile
        unknown = [c for c in chans if c not in hostile]
        if unknown:
            raise HTTPException(422, f"Дайджест лише для ворожих каналів корпусу; невідомі або дружні: {unknown}")
        jid = await s.store.job_create("digest", key.name, {"month": req.month, "channels": chans})
        bg.add_task(run_digest, jid, req.month, chans, key, s, llm)
        return JobAccepted(job_id=jid, status="queued", status_url=f"/v1/jobs/{jid}")

    async def run_digest(jid: str, month: str, chans: list[str], key: ApiKey, s: Services, llm):
        month_uk, d1, d2 = MONTHS[month]
        await s.store.job_update(jid, {"status": "running", "total": len(chans)})
        results, usd = [], 0.0
        try:
            for i, ch in enumerate(chans):
                if await s.store.spent(key.name) >= s.settings.daily_usd:
                    raise RuntimeError("добовий бюджет ключа вичерпано під час дайджесту")
                q = DIGEST_Q.format(ch=ch, month_uk=month_uk, date_from=d1, date_to=d2)
                r, trace = await run_ask(AskRequest(question=q), key, s, llm, "job:digest")
                usd += r["usd"]
                results.append({"channel": ch, "answer": r["answer"], "sources": r["sources"], "trace_id": trace.id})
                await s.store.job_update(jid, {"progress": i + 1, "result": results, "usd": round(usd, 5)})
            await s.store.job_update(jid, {"status": "done", "finished": _now()})
        except Exception as e:  # noqa: BLE001
            await s.store.job_update(jid, {"status": "failed", "error": str(e)[:300], "finished": _now()})

    @app.get("/v1/jobs/{job_id}", response_model=Job)
    async def job(job_id: str, key: ApiKey = Depends(api_key), s: Services = Depends(get_services)):
        j = await s.store.job_get(job_id)
        if not j or j["owner"] != key.name:
            raise HTTPException(404, "Задачу не знайдено")
        return Job(**{k: v for k, v in j.items() if k in Job.model_fields})

    # ------------------------------------------------------------ людина підтверджує побічну дію
    @app.post("/v1/actions/{action_id}/{decision}", response_model=ActionResult)
    async def decide(action_id: str, decision: str, key: ApiKey = Depends(api_key), s: Services = Depends(get_services)):
        if decision not in ("confirm", "reject"):
            raise HTTPException(404, "Невідома дія: confirm або reject")
        a = await s.store.action_get(action_id)
        if not a or a["owner"] != key.name:
            raise HTTPException(404, "Дію не знайдено")
        if a["status"] != "pending":
            raise HTTPException(409, f"Дію вже оброблено: {a['status']}")
        if decision == "reject":
            await s.store.action_set(action_id, {**a, "status": "rejected"})
            return ActionResult(id=action_id, status="rejected")
        if a["tool"] != "add_to_watchlist":
            raise HTTPException(422, "Підтверджувати можна лише add_to_watchlist")
        args = tools.WatchArgs.model_validate(a["args"])
        result = await asyncio.to_thread(tools.add_to_watchlist, args, s.agent.watchlist_db)
        await s.store.action_set(action_id, {**a, "status": "done", "result": result})
        s.sink.write({"trace_id": a["trace_id"], "stage": "action_confirmed", "key": key.name, "action": action_id,
                      "result": result})
        return ActionResult(id=action_id, status="done", result=result)

    return app


def sse(event: str, data) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


app = create_app()

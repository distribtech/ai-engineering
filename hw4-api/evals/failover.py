"""Жива перевірка fallback і алерту: основна модель «лежить» (LLM_FAULTS=primary:503), відповідає запасна gemma4:31b.

    uv run python evals/failover.py              # 6 запитів; результат — evals/results/failover.json, logs/alerts.jsonl
    uv run python evals/failover.py --all-down   # обидві моделі лежать: кеш або 503 з Retry-After

Сервер піднімається окремим процесом з тими самими налаштуваннями, що й make serve, лише з прапорцем збою.
"""
import argparse
import asyncio
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
QUESTIONS = [
    "Скільки постів опублікував канал makers2fron у вересні 2026?",
    "Яку за ліком коробку з корпусами котушок оптоволокна на 35 км зібрали «Умельцы Фронту Краснодар» наприкінці серпня 2026?",
    "Через який банк можна переказати гроші проєкту «Врачи, вы не одни»?",
    "Які дружні канали є в корпусі?",
    "Скільки постів опублікував канал uavdev у жовтні 2026?",
    "Привіт! Коротко: що ти вмієш?",
]


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all-down", action="store_true")
    ap.add_argument("--port", type=int, default=8042)
    a = ap.parse_args()
    key = "failover-" + os.urandom(6).hex()
    logs = ROOT / "evals" / "results" / ("failover-all-down" if a.all_down else "failover")
    logs.mkdir(parents=True, exist_ok=True)
    (logs / "alerts.jsonl").unlink(missing_ok=True)
    env = {**os.environ, "API_KEYS": f"{key}:failover:osint-analyst", "RATE_PER_MINUTE": "1000", "DAILY_USD": "5",
           "LLM_FAULTS": "all:503" if a.all_down else "primary:503", "LOGS_DIR": str(logs)}
    srv = subprocess.Popen([sys.executable, "-m", "uvicorn", "radar_api.main:app", "--port", str(a.port),
                            "--log-level", "warning"], cwd=ROOT, env=env)
    rows = []
    try:
        async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{a.port}", timeout=600) as c:
            while True:
                try:
                    if (await c.get("/health")).status_code == 200:
                        break
                except httpx.HTTPError:
                    pass
                if srv.poll() is not None:
                    raise SystemExit("сервер не стартував")
                await asyncio.sleep(1)
            qs = QUESTIONS + ([f"Що нового в каналі reihatori? (перевірка {os.urandom(3).hex()})"] if a.all_down else [])
            for q in qs:
                t = time.perf_counter()
                r = await c.post("/v1/ask", json={"question": q, "no_cache": True}, headers={"X-API-Key": key})
                body = r.json()
                rows.append({"q": q, "status": r.status_code, "seconds": round(time.perf_counter() - t, 1),
                             "model": body.get("model"), "retry_after": r.headers.get("Retry-After"),
                             "answer": (body.get("answer") or body.get("detail") or "")[:300]})
                print(f"{r.status_code} {rows[-1]['seconds']:5.1f} с  {body.get('model')!s:<12} "
                      f"{rows[-1]['answer'][:110]!r}", flush=True)
            health = (await c.get("/health")).json()
            metrics = (await c.get("/metrics")).text
    finally:
        srv.terminate()
        srv.wait(30)
    alerts = [json.loads(x) for x in (logs / "alerts.jsonl").read_text().splitlines()] if (logs / "alerts.jsonl").exists() else []
    keep = [ln for ln in metrics.splitlines() if ln.startswith(("radar_alerts_total", "radar_fallbacks_total",
                                                               "radar_provider_errors_total", "radar_breaker_open",
                                                               "radar_degraded_total", "radar_llm_calls_total"))]
    out = {"mode": "all_down" if a.all_down else "primary_down", "rows": rows, "health": health, "alerts": alerts,
           "metrics": keep}
    (logs / "failover.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\nалерти:", json.dumps(alerts, ensure_ascii=False, indent=1))
    print("\n".join(keep))


if __name__ == "__main__":
    asyncio.run(main())

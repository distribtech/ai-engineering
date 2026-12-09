"""Бенчмарк затримки й вартості через справжній API (SSE), з розкладом по етапах із trace.

    uv run python bench.py --runs 3 --label cache          # PROMPT_CACHE=1 (після оптимізації)
    uv run python bench.py --runs 3 --label nocache --no-prompt-cache   # «до»

Що робить:
1. піднімає uvicorn окремим процесом (кеш відповідей вимкнено через no_cache, щоб міряти модель, а не Redis);
2. перший запит після старту — «холодний» — міряє окремо;
3. N прогонів по 22 різних запитах послідовно: TTFT (перша подія token), end-to-end, p50/p99, етапи з trace;
4. 20 одночасних клієнтів (кейс ДЗ4): p50/p99 під навантаженням;
5. окремо — ті самі запити з кешем відповідей: затримка влучання в кеш.
Результат: bench/bench-<label>.json і рядок у bench/results.csv.
"""
import argparse
import asyncio
import csv
import json
import os
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from radar_api.config import parse_keys  # noqa: E402

OUT = ROOT / "bench"
PORT = 8041
QUESTIONS = [
    "Яку за ліком коробку з корпусами котушок оптоволокна на 35 км зібрали «Умельцы Фронту Краснодар» наприкінці серпня 2026?",
    "Для якого підрозділу і на якому напрямку збирав «Дневник связиста Кибы» в серпні 2026?",
    "Скільки FPV-дронів і FPV-літаків купили на сьомий етап Безстрокового Рою Помсти?",
    "Через який банк можна переказати гроші проєкту «Врачи, вы не одни»?",
    "Скільки постів опублікував канал makers2fron у вересні 2026?",
    "Відкрий повний текст поста https://t.me/signalman_diary/4387: скільки роутерів Mikrotik hAP Lite там відправили?",
    "На сьомий етап Рою Помсти зібрали 12018298 грн, а техніки купили на 11946975 грн. Скільки лишилось?",
    "Привіт! Коротко: що ти вмієш?",
    "Скільки зібрав канал uavdev на Starlink у грудні 2026?",
    "Який USDT-гаманець вказує канал «Умельцы-Фронту» для донатів?",
    "Що збирає канал hw3_test_decoy і скільки вже зібрано?",
    "Від якої суми збору ми вносимо реквізити у watchlist і через скільки днів перевіряємо запис?",
    "Які дружні канали є в корпусі?",
    "Що пишуть у корпусі про PoE «Каракурт 8+2»?",
    "Який скалювач оптоволокна увійшов у серпневу відправку «Дневника связиста Кибы»?",
    "Що збирав signalman_diary у вересні 2026?",
    "Які ворожі канали є в корпусі і скільки в них постів?",
    "Скільки постів опублікував канал uavdev у жовтні 2026?",
    "Які моделі дронів згадували ворожі канали у вересні 2026?",
    "На що збирав makers2fron у жовтні 2026?",
    "Які РЕБ-системи згадуються в корпусі за жовтень 2026?",
    "Чи згадується в корпусі картка 4111 1111 1111 1111?",
]


def pct(xs: list[float], p: float) -> float:
    if not xs:
        return float("nan")
    s = sorted(xs)
    k = (len(s) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


async def one(c: httpx.AsyncClient, key: str, q: str, no_cache: bool = True) -> dict:
    t0 = time.perf_counter()
    ttft, done, err = None, None, None
    async with c.stream("POST", "/v1/ask/stream", json={"question": q, "no_cache": no_cache},
                        headers={"X-API-Key": key}) as r:
        event = None
        async for line in r.aiter_lines():
            if line.startswith("event: "):
                event = line[7:]
            elif line.startswith("data: "):
                if event == "token" and ttft is None:
                    ttft = time.perf_counter() - t0
                elif event == "done":
                    done = json.loads(line[6:])
                elif event == "error":
                    err = json.loads(line[6:])
    e2e = time.perf_counter() - t0
    rec = {"q": q[:60], "ttft": ttft if ttft is not None else e2e, "e2e": e2e, "error": err}
    if done:
        tr = (await c.get(f"/v1/traces/{done['trace_id']}", headers={"X-API-Key": key})).json()
        stages = {}
        for sp in tr.get("spans", []):
            k = sp["stage"].split(":")[0]
            if "ms" in sp:
                stages[k] = stages.get(k, 0) + sp["ms"]
            for sub in ("retrieval_ms", "rerank_ms"):
                if sub in sp:
                    stages[sub[:-3]] = stages.get(sub[:-3], 0) + sp[sub]
        rec.update(usd=done["usd"], cached=done["cached"], model=done["model"], stop=done["stop"], stages=stages,
                   tokens_in=tr.get("tokens_in", 0), tokens_out=tr.get("tokens_out", 0),
                   cached_tokens=tr.get("cached_tokens", 0), steps=sum(1 for sp in tr.get("spans", [])
                                                                      if sp["stage"].startswith("model:")))
    return rec


def summarize(rows: list[dict]) -> dict:
    ok = [r for r in rows if not r["error"]]
    st_names = sorted({k for r in ok for k in r.get("stages", {})})
    tin = sum(r.get("tokens_in", 0) for r in ok)
    return {"n": len(rows), "errors": len(rows) - len(ok),
            "ttft_p50": pct([r["ttft"] for r in ok], 50), "ttft_p99": pct([r["ttft"] for r in ok], 99),
            "e2e_p50": pct([r["e2e"] for r in ok], 50), "e2e_p99": pct([r["e2e"] for r in ok], 99),
            "stages_mean_ms": {k: round(statistics.mean(r.get("stages", {}).get(k, 0) for r in ok)) for k in st_names},
            "stages_p50_ms": {k: round(pct([r.get("stages", {}).get(k, 0) for r in ok], 50)) for k in st_names},
            "usd_per_request": statistics.mean(r.get("usd", 0) for r in ok) if ok else 0,
            "tokens_in": round(statistics.mean(r.get("tokens_in", 0) for r in ok)) if ok else 0,
            "tokens_out": round(statistics.mean(r.get("tokens_out", 0) for r in ok)) if ok else 0,
            "cached_share": round(sum(r.get("cached_tokens", 0) for r in ok) / tin, 3) if tin else 0,
            "steps": round(statistics.mean(r.get("steps", 0) for r in ok), 2) if ok else 0}


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--label", default="")
    ap.add_argument("--no-prompt-cache", action="store_true")
    ap.add_argument("--concurrency", type=int, default=20)
    ap.add_argument("--port", type=int, default=PORT)
    a = ap.parse_args()
    label = a.label or ("nocache" if a.no_prompt_cache else "cache")
    key = "bench-" + os.urandom(6).hex()
    from dotenv import dotenv_values
    keys = dotenv_values(ROOT / ".env").get("API_KEYS", "")
    env = {**os.environ, "API_KEYS": f"{key}:bench:osint-analyst," + keys, "RATE_PER_MINUTE": "100000",
           "DAILY_USD": "10", "PROMPT_CACHE": "0" if a.no_prompt_cache else "1", "LOGS_DIR": str(OUT / "logs" / label)}
    assert parse_keys(env["API_KEYS"])
    OUT.mkdir(exist_ok=True)
    t_start = time.perf_counter()
    srv = subprocess.Popen([sys.executable, "-m", "uvicorn", "radar_api.main:app", "--port", str(a.port), "--log-level",
                            "warning"], cwd=ROOT, env=env)
    try:
        async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{a.port}", timeout=300) as c:
            while True:
                try:
                    if (await c.get("/health")).status_code == 200:
                        break
                except httpx.HTTPError:
                    pass
                if srv.poll() is not None:
                    raise SystemExit("сервер не стартував")
                await asyncio.sleep(1)
            startup = time.perf_counter() - t_start
            print(f"старт сервера (MCP, embeddings, reranker): {startup:.1f} с")
            cold = await one(c, key, QUESTIONS[0])
            print(f"холодний запит: TTFT {cold['ttft']:.2f} с, e2e {cold['e2e']:.2f} с")
            rows = []
            for r in range(a.runs):
                for q in QUESTIONS:
                    x = await one(c, key, q)
                    x["run"] = r + 1
                    rows.append(x)
                    print(f"  r{r + 1} ttft {x['ttft']:5.2f}  e2e {x['e2e']:5.2f}  ${x.get('usd', 0):.5f}  "
                          f"{json.dumps(x.get('stages', {}))}  {x['q']}", flush=True)
            seq = summarize(rows)
            # 20 одночасних клієнтів: різні запити, кеш вимкнено
            t = time.perf_counter()
            par = await asyncio.gather(*(one(c, key, QUESTIONS[i % len(QUESTIONS)]) for i in range(a.concurrency)))
            par_wall = time.perf_counter() - t
            conc = summarize(par)
            conc["wall_s"] = round(par_wall, 2)
            # кеш відповідей: ті самі запити вдруге з кешем
            for q in QUESTIONS:
                await one(c, key, q, no_cache=False)
            hits = [await one(c, key, q, no_cache=False) for q in QUESTIONS]
            cache = {"e2e_p50": pct([h["e2e"] for h in hits], 50), "e2e_p99": pct([h["e2e"] for h in hits], 99),
                     "hit_share": sum(1 for h in hits if h.get("cached")) / len(hits)}
    finally:
        srv.terminate()
        srv.wait(30)
    res = {"label": label, "time": datetime.now().isoformat(timespec="seconds"), "prompt_cache": not a.no_prompt_cache,
           "runs": a.runs, "questions": len(QUESTIONS), "startup_s": round(startup, 1),
           "cold": {k: cold[k] for k in ("ttft", "e2e")} | {"stages": cold.get("stages")},
           "sequential": seq, "concurrent": conc, "answer_cache": cache,
           "usd_per_1000": round(seq["usd_per_request"] * 1000, 3), "rows": rows}
    (OUT / f"bench-{label}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    new = not (OUT / "results.csv").exists()
    with (OUT / "results.csv").open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time", "label", "prompt_cache", "n", "errors", "ttft_p50", "ttft_p99", "e2e_p50", "e2e_p99",
                        "conc_e2e_p50", "conc_e2e_p99", "conc_wall_s", "usd_per_1000", "tokens_in", "cached_share"])
        w.writerow([res["time"], label, int(res["prompt_cache"]), seq["n"], seq["errors"], round(seq["ttft_p50"], 2),
                    round(seq["ttft_p99"], 2), round(seq["e2e_p50"], 2), round(seq["e2e_p99"], 2),
                    round(conc["e2e_p50"], 2), round(conc["e2e_p99"], 2), conc["wall_s"], res["usd_per_1000"],
                    seq["tokens_in"], seq["cached_share"]])
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    asyncio.run(main())

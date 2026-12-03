"""CLI: rag migrate | mask | ingest | export | ask | bench | eval | lint | summary | gate | calibrate."""

import asyncio
import json
import uuid
from pathlib import Path

import typer

from .config import get_settings

app = typer.Typer(no_args_is_help=True, add_completion=False)


@app.command()
def migrate() -> None:
    """Створити схему БД."""
    from .db import migrate as run

    for name in run():
        typer.echo(f"applied {name}")


@app.command()
def mask(no_llm: bool = typer.Option(False, "--no-llm", help="лише регулярні вирази, без локальної LLM")) -> None:
    """Замаскувати дружні пости -> data/processed/friendly_posts.jsonl (йде в git і в CI)."""
    from .ingest.pipeline import build_friendly

    typer.echo(json.dumps(build_friendly(use_llm=not no_llm), ensure_ascii=False))


@app.command()
def ingest(force: bool = False,
           chunking: str = typer.Option("post", help="post (пост = chunk) | fixed (базова лінія для порівняння)"),
           pdf: bool = typer.Option(True, help="індексувати також PDF")) -> None:
    """Проіндексувати корпус: пости каналів (manifest.jsonl) і PDF (pdf_manifest.json)."""
    from .ingest.pipeline import ingest_channels, ingest_pdfs

    stats, dd = ingest_channels(force=force, chunking=chunking)
    if pdf:
        stats += ingest_pdfs(force=force)
    for st in stats:
        ocr = f", OCR стор.: {st.ocr_pages} (відхилено {st.ocr_rejected})" if st.ocr_pages else ""
        typer.echo(f"{st.status:9} {st.doc_key} v{st.version}: {st.pages} пост./стор., {st.chunks} chunk{ocr}")
    typer.echo(f"дедуплікація: {json.dumps(dd, ensure_ascii=False)}")


@app.command()
def export(out: Path = typer.Option(Path("data/chunks.jsonl")),
           chunking: str = typer.Option("post", help="post (пости + розділи PDF) | fixed")) -> None:
    """Вивантажити активні chunk з метаданими в JSONL (без embeddings): файл чанків ДЗ, крок 1."""
    from .db import connection

    sql = """SELECT d.doc_key, d.title, d.format, d.side, d.channel, d.period, d.source_url,
                    d.content_hash AS doc_hash, d.version, c.chunk_index, c.chunk_type, c.section_title,
                    c.page_from, c.page_to, c.post_date, c.post_url, c.articles_norm, c.content_hash, c.content
             FROM chunks c JOIN documents d ON d.id = c.document_id
             WHERE d.is_active AND d.chunking = ANY(%s)
             ORDER BY d.doc_key, c.chunk_index"""
    n = 0
    with connection() as conn, conn.cursor() as cur, out.open("w", encoding="utf-8") as f:
        cur.execute(sql, (["post", "section"] if chunking == "post" else [chunking],))
        for row in cur:
            d = dict(row)
            d["chunk_id"] = f"{d['doc_key']}#{d['chunk_index']}"
            d["post_date"] = str(d["post_date"]) if d["post_date"] else None
            d["ids"] = d.pop("articles_norm")
            f.write(json.dumps({"chunk_id": d.pop("chunk_id"), **d}, ensure_ascii=False) + "\n")
            n += 1
    typer.echo(f"{out}: {n} chunk")


@app.command()
def ask(question: str,
        side: str = typer.Option(None, help="hostile | friendly | reference"),
        channel: str = typer.Option(None), date_from: str = typer.Option(None), date_to: str = typer.Option(None),
        no_llm: bool = typer.Option(False, "--no-llm", help="лише пошук, без LLM"),
        session: str = typer.Option(None)) -> None:
    """Поставити питання з терміналу."""
    from .retrieval import Filters

    flt = Filters(sides=[side] if side else None, channels=[channel] if channel else None,
                  date_from=date_from, date_to=date_to)
    if no_llm:
        from .normalize import extract_ids
        from .retrieval import retrieve

        r = retrieve(question, extract_ids(question), flt)
        typer.echo(f"max_score={r.max_score:.3f}")
        for i, c in enumerate(r.candidates, 1):
            typer.echo(f"\n[{i}] {c.rerank_score:.3f} {c.doc_key} #{c.page_from} {c.chunk_type} ranks={c.ranks}\n{c.content[:400]}")
        return

    from .pipeline import ChatRequest, Pipeline

    async def run():
        req = ChatRequest(session or f"cli-{uuid.uuid4().hex[:8]}", question, filters=flt)
        async for ev in Pipeline().run(req):
            kind, data = ev["event"], ev["data"]
            if kind == "token":
                typer.echo(data["text"], nl=False)
            elif kind == "retract":
                typer.echo("\n[retract: попередній текст відкликано]")
            elif kind == "refusal":
                typer.echo(data["text"])
            elif kind == "citations":
                typer.echo("\n\nДжерела:")
                for c in data["citations"]:
                    typer.echo(f"  [{c['n']}] {c['title']}  {c['url']}")
            elif kind == "done":
                res = ev["result"]
                typer.echo(f"\n\n-- trace {data['trace_id']}, outcome={data['outcome']}, "
                           f"cost=${res.usage.cost_usd}, latency={json.dumps(res.latency_ms)}")

    asyncio.run(run())


@app.command()
def bench(questions: Path = typer.Option(Path("eval/questions.jsonl")),
          out: Path = typer.Option(Path("eval/retrieval_bench.md"))) -> None:
    """Якість пошуку без LLM: recall@k і MRR для конфігурацій (вектор / BM25 / hybrid / hybrid+rerank)
    і для двох стратегій chunking (пост / фіксований розмір)."""
    from .bench import run_bench

    typer.echo(run_bench(questions, out))


@app.command("eval")
def run_eval(questions: Path = typer.Option(Path("eval/questions.jsonl")),
             threshold: float = typer.Option(None), limit: int = typer.Option(None),
             judge: bool = typer.Option(True, help="LLM-суддя для faithfulness"),
             concurrency: int = typer.Option(4), tag: str = typer.Option(""),
             repeat: int = typer.Option(1, min=1, help="прогнати кожне питання N разів: pass@1, flaky"),
             save_baseline: bool = typer.Option(False, "--save-baseline",
                                                help="записати цей звіт як eval/baseline.json"),
             gate: bool = typer.Option(False, "--gate", help="порівняти з baseline, exit 1 при регресії"),
             skip: list[str] = typer.Option([], "--skip", help="префікс метрик, які gate не порівнює (у CI: latency)")) -> None:
    """Прогнати eval-набір і записати звіт у eval/reports."""
    from .evaluation import main, run_gate
    from .evaluation import save_baseline as save

    path = asyncio.run(main(questions, threshold, limit, judge, concurrency, tag, repeat))
    if gate and not run_gate(path, tuple(skip)):
        raise typer.Exit(1)
    if save_baseline:
        save(path)


@app.command("lint")
def lint_cmd(questions: Path = typer.Option(Path("eval/questions.jsonl"))) -> None:
    """Перевірити тестсет без виклику моделі: джерела, сторінки, числа, еталони (exit 1, якщо є проблеми)."""
    from .evaluation import lint, load_items

    issues = lint(load_items(questions, None))
    for msg in issues:
        print(msg)
    print(f"{len(issues)} проблем" if issues else "тестсет чистий")
    if issues:
        raise typer.Exit(1)


@app.command("summary")
def summary_cmd(report: Path = typer.Argument(None, help="звіт eval/reports/*.json; за замовчуванням останній"),
                skip: list[str] = typer.Option([], "--skip", help="префікс метрик, які gate не порівнює")) -> None:
    """Markdown-підсумок прогону (gate, метрики за розділами підготовки, проблемні кейси) для CI."""
    from .evaluation import latest_report
    from .evaluation.ci_summary import main as render

    typer.echo(render(report or latest_report(), tuple(skip)))


@app.command("gate")
def run_gate_cmd(report: Path = typer.Argument(None, help="звіт eval/reports/*.json; за замовчуванням останній"),
                 save_baseline: bool = typer.Option(False, "--save-baseline",
                                                    help="не порівнювати, а записати звіт як baseline"),
                 skip: list[str] = typer.Option([], "--skip", help="префікс метрик, які не порівнюємо (у CI: latency)")) -> None:
    """Порівняти звіт eval з eval/baseline.json (exit 1 при регресії).

    Регресія: метрика погіршилась понад допуск або кейс, що проходив у baseline, тепер не проходить."""
    from .evaluation import latest_report, run_gate, save_baseline as save

    path = report or latest_report()
    if save_baseline:
        save(path)
        return
    if not run_gate(path, tuple(skip)):
        raise typer.Exit(1)


@app.command()
def calibrate(dump: bool = typer.Option(False, "--dump", help="дописати відповіді зі звіту в eval/labels.jsonl"),
              report: Path = typer.Option(None, help="звіт для --dump; за замовчуванням останній"),
              all_runs: bool = typer.Option(False, "--all-runs", help="для --dump: відповіді з усіх повторів")) -> None:
    """Порівняти LLM-суддю (faithfulness) з розміткою людини в eval/labels.jsonl."""
    from .calibration import dump as do_dump, run
    from .evaluation import latest_report

    if dump:
        do_dump(report or latest_report(), all_runs)
        return
    if not run():
        raise typer.Exit(1)


if __name__ == "__main__":
    app()

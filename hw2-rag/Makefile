# Усе однією командою: make run  (потрібні Docker, uv, ключ OPENROUTER_API_KEY у .env)
.PHONY: run db install corpus index bench eval test

run: db install corpus index bench eval

db:
	docker compose up -d --wait

install:
	uv sync --group dev

# сирі документи й PDF уже в git; скрипти докачують лише те, чого бракує
corpus:
	uv run python scripts/fetch_html.py --from-manifest
	uv run python scripts/fetch_pdfs.py

index:
	uv run rag migrate
	uv run rag ingest
	uv run rag ingest --chunking fixed --no-pdf   # базова лінія для порівняння chunking
	uv run rag export                             # data/chunks.jsonl

bench:
	uv run rag bench

eval:
	uv run rag lint
	uv run rag eval --gate --skip latency

test:
	uv run --group dev pytest -q

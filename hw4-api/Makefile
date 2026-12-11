# Усе однією командою: make run  (потрібні Docker, uv, ключ OPENROUTER_API_KEY і API_KEYS у .env; індекс ДЗ2 — make -C ../hw2-rag db index)
.PHONY: run install redis test serve eval bench up down radar radar-judge

run: install redis test eval

install:
	uv sync --group dev

redis:
	docker start radar-redis 2>/dev/null || docker run -d --name radar-redis -p 6390:6379 -v $(CURDIR)/../.data/redis:/data redis:7-alpine

test:
	uv run pytest -q

serve: redis
	uv run uvicorn radar_api.main:app --port 8040

eval:
	uv run python evals/run.py --suite all --tag final --min-pass 0.9

bench:
	uv run python bench.py --runs 3

# усе в Docker: API + Redis + pgvector + індексатор
up:
	docker compose up --build -d --wait

down:
	docker compose down

# «Радар»: стрічка з Collector → output/radar.db, вердикти судді й мітки з data/ (без повторної оплати), новизна, калібрування
radar:
	uv run python -m radar_api.feed load
	uv run python -m radar_api.judge import
	uv run python -m radar_api.judge novelty
	uv run python -m radar_api.judge calibrate

# суддя для постів без вердикту (нові з живого збору), потім експорт у data/ для git (~$0.0004 за пост)
radar-judge:
	uv run python -m radar_api.judge run
	uv run python -m radar_api.judge novelty
	uv run python -m radar_api.judge export

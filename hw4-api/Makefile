# Усе однією командою: make run  (потрібні Docker, uv, ключ OPENROUTER_API_KEY і API_KEYS у .env; індекс ДЗ2 — make -C ../hw2-rag db index)
.PHONY: run install redis test serve eval bench up down

run: install redis test eval

install:
	uv sync --group dev

redis:
	docker start radar-redis 2>/dev/null || docker run -d --name radar-redis -p 6390:6379 redis:7-alpine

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

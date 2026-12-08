# Усе однією командою: make run  (потрібні Docker, uv і ключ OPENROUTER_API_KEY у .env)
# Агент шукає в індексі ДЗ2, тож спершу піднімаємо базу ДЗ2 і будуємо індекс (embeddings уже в кеші git).
.PHONY: run install index test eval ask chat mcp

run: install index test eval

install:
	uv sync --group dev

index:
	cd ../hw2-rag && docker compose up -d --wait && uv sync && uv run rag migrate && uv run rag ingest

test:
	uv run pytest -q

eval:
	uv run python agent.py --lint
	uv run python agent.py --eval --min-pass 0.9

ask:
	uv run python agent.py --ask "$(Q)"

chat:
	uv run python agent.py --chat

# MCP-сервер окремо (stdio): напр. для MCP Inspector або Claude Desktop
mcp:
	uv run python mcp_server/server.py

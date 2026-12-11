# Курсовий проєкт «Радар зборів»: уся система однією командою.
#   make serve   API локально на GPU (для демо: відповідь ~4 с); потрібні індекс ДЗ2 на 5445 і Ollama — за бажанням
#   make up      API + Redis + pgvector + індексатор у Docker на CPU (перший раз ~10 хв; пошук ~1.5 хв на запит)
#   make radar   дані веб-інтерфейсу: стрічка з Collector + вердикти судді з git (без оплати); потім make serve
#   make demo    сценарій пітчу проти запущеного API
#   make test    офлайн-тести всіх модулів (ДЗ2–ДЗ4), без ключів і мережі
#   make check   документи: посилання, функції з PIPELINE.md є в коді, конфіг Collector (те саме робить CI)
#   make stop    зупинити контейнери pgvector і Redis (дані лишаються в ../.data/), див. START.md
#   make eval    evals на справжній моделі: задачі агента + атаки (потрібен індекс ДЗ2 на 5445 і ключ)
.PHONY: serve stop up down demo test check eval radar

serve:
	$(MAKE) -C ../hw2-rag db
	$(MAKE) -C ../hw4-api serve


stop:
	docker stop tgrag-db-1 radar-redis

up:
	docker compose -f ../hw4-api/compose.yaml up --build -d --wait

down:
	docker compose -f ../hw4-api/compose.yaml down

radar:
	$(MAKE) -C ../hw4-api radar

demo:
	./demo.sh

test:
	cd ../hw2-rag && uv run --group dev pytest -q
	cd ../hw3-agent && uv run --group dev pytest -q
	cd ../hw4-api && uv run --group dev pytest -q

check:
	python3 check_docs.py

eval:
	$(MAKE) -C ../hw4-api eval

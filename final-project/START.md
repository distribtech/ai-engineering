# Як підняти все локально (і вимкнути)

Шпаргалка для цієї машини (GPU, uv, Docker). Автостарту немає: контейнери з `restart=no`, у cron і systemd
нічого з проєкту немає, тож після перезавантаження все піднімається вручну.

## Що є і де лежать дані

| Сервіс | Порт | Як запускається | Дані |
|---|---|---|---|
| pgvector з індексом ДЗ2 (`tgrag-db-1`) | 5445 | `make -C ../hw2-rag db` (docker compose) | `.data/pgdata/` у корені репо |
| Redis радару (`radar-redis`) | 6390 | `make -C ../hw4-api redis` | `.data/redis/` у корені репо |
| Radar API + веб-інтерфейс | 8040 | `make serve` (на передньому плані) | `hw4-api/output/radar.db`, логи `hw4-api/logs/` |
| TG Collector | 8770 | `.venv/bin/python app.py` у `tools/tg-collector` | `tools/tg-collector/output/`, `config.json` |
| Ollama, запасна модель `gemma4:31b` | 11434 | системний сервіс, стартує сам | моделі Ollama |

`.data/` — у `.gitignore`: це файли Postgres і Redis, вони великі й залежать від машини. Файли належать користувачу
контейнера (uid 999), тому видаляти їх — через Docker:
`docker run --rm -v "$PWD/../.data:/d" alpine rm -rf /d/pgdata /d/redis`.

Ключі — у `hw4-api/.env` (шаблон `hw4-api/.env.example`): `OPENROUTER_API_KEY`, `API_KEYS`.

## Запуск

```bash
cd final-project

make serve        # pgvector (5445) + Redis (6390) + API на 8040; готово, коли відповідає /health (~20 с)
                  # вікно лишити відкритим, Ctrl+C — зупинити API

# у другому терміналі — Collector (за потреби)
cd ../tools/tg-collector && .venv/bin/python app.py      # http://127.0.0.1:8770
```

Перевірка:

```bash
curl -s 127.0.0.1:8040/health
docker ps --format '{{.Names}}\t{{.Status}}'             # tgrag-db-1, radar-redis
```

Інтерфейс: http://127.0.0.1:8040/?key=<перший ключ з API_KEYS> (ключ запам'ятається в браузері).

### Якщо даних немає (новий комп'ютер або порожня `.data/`)

```bash
make -C ../hw2-rag db index     # схема й індекс ДЗ2 у pgvector; embeddings з кешу в git
make radar                      # hw4-api/output/radar.db: стрічка з Collector + вердикти судді з git, без оплати
```

Без GPU — усе в Docker: `make up` / `make down` (див. [README](README.md#запуск)).

## Вимкнення

```bash
# API і Collector — Ctrl+C у їхніх терміналах, або:
fuser -k 8040/tcp 8770/tcp           # процеси, що слухають порти API і Collector
make stop                        # зупиняє tgrag-db-1 і radar-redis (дані в .data/ лишаються)
```

Ollama не чіпаємо: це спільний системний сервіс (`sudo systemctl disable --now ollama`, якщо треба вимкнути зовсім).

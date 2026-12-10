# Пайплайн «Радару зборів»

Те саме наживо, з цифрами з бази, — вкладка **«Пайплайн»** у веб-інтерфейсі «Радару» (http://127.0.0.1:8040/#pipeline).

Як пост з Telegram стає пунктом дайджесту, сутністю в «Термінах» чи цитатою у відповіді агента. Номери — етапи
AI-інженерії, у блоках — модуль і його функції. Дві лінії: офлайн-конвеєр радару (пости → вердикти → сутності) і
онлайн-запит аналітика (питання → агент → відповідь з джерелами). Пунктир — оцінка якості й нагляд над обома.

```mermaid
flowchart TB
    COL["<b>1 · Збір даних</b><br/>tools/tg-collector · scraper.Fetcher.page<br/>35 каналів, сторона hostile / friendly<br/>→ posts.jsonl у git"]

    subgraph OFF["Офлайн-конвеєр радару · hw4-api/radar_api"]
        direction LR
        ING["<b>2 · Ingestion і preprocessing</b><br/>feed.py<br/>load · post_row · clean<br/>fingerprint · insert_posts<br/>→ texts + publications"]
        FEAT["<b>3 · Ознаки кодом, без LLM</b><br/>feed.py<br/>categorize · is_fundraising<br/>identifiers · requisites · luhn"]
        JUDGE["<b>4 · LLM-збагачення</b><br/>judge.py<br/>candidates · judge_one · run<br/>share_verdicts<br/>Haiku 5.5, prompts/judge-v1"]
        KNOW["<b>5 · Знання про сутності</b><br/>judge.py<br/>post_entities · entity_key<br/>novelty → entities"]
        RAPI["<b>Видача радару</b><br/>radar.py<br/>/digest · /terms · /entities<br/>/trends · /channels · /collect"]
        ING --> FEAT --> JUDGE --> KNOW --> RAPI
    end

    subgraph ON["Онлайн-запит «Питання» · ДЗ2 + ДЗ3 + ДЗ4"]
        direction LR
        IDX["<b>6 · Індексація</b><br/>hw2 ingest/pipeline<br/>ingest_channels · dedup (MinHash)<br/>mask_post_text · bge-m3 → pgvector"]
        GIN["<b>8 · Gateway і guard_in</b><br/>hw4 main.py · Store (Redis)<br/>ключ · ліміт · бюджет · кеш<br/>mask_for_model_input · scan_injection"]
        AGT["<b>7 · Reasoning</b><br/>RadarAgent · hw3 tools.py<br/>search_posts · calculate<br/>add_to_watchlist · MCP osint-registry"]
        RET["<b>6 · Retrieval</b><br/>hw2 retrieval.retrieve<br/>hybrid_search → rrf_merge → rerank"]
        LLM["<b>8 · Failover</b><br/>llm.FallbackLLM<br/>Haiku 5.5 → Ollama на GPU<br/>→ кеш / 503"]
        GOUT["<b>8 · guard_out</b><br/>check_output · StreamGuard<br/>→ JSON / SSE"]
        IDX --> GIN --> AGT --> RET --> LLM --> GOUT
    end

    UI["<b>Продукт</b> · static/index.html<br/>Дайджест · Питання · Сутності · Терміни · Тренди · Канали · Розмітка · Службове"]

    subgraph QA["Якість і нагляд"]
        direction LR
        EVAL["<b>9 · Evaluation і калібрування</b><br/>judge.sample · calibrate · kappa<br/>try_model · compare_models<br/>hw2 regression.gate · hw3 evals · CI"]
        OBS["<b>10 · Observability</b><br/>obs.Trace · TraceSink<br/>Metrics → /metrics · ProviderAlert"]
    end

    COL --> OFF
    OFF ~~~ ON
    COL --> ON
    OFF --> UI
    ON --> UI
    ON ~~~ QA
    QA -.-> OFF
    QA -.-> ON
```

## Етапи, модулі й що вони дають

| Етап AI-інженерії | Модуль | Функції | Результат | Як перевірено |
|---|---|---|---|---|
| Збір даних | `tools/tg-collector` | `scraper.Fetcher.page` | `posts.jsonl` у git, 35 каналів | ручна перевірка сторони каналу |
| Живий збір | `hw4-api/radar_api/feed.py` | `collect` (фонова задача 202 + job) | нові публікації після останнього id | вручну: кнопка «Зібрати» у вкладці «Канали» (окремого офлайн-тесту немає — потрібна мережа) |
| Ingestion і preprocessing | `feed.py` | `load`, `post_row`, `clean`, `fingerprint`, `insert_posts` | 16 287 публікацій → 15 152 тексти (1 135 копій) | `test_duplicate_text_stored_once_and_counted_as_repost`, `test_migrates_old_posts_table` |
| Ознаки кодом | `feed.py` | `categorize`, `is_fundraising`, `identifiers`, `requisites`, `luhn` | категорії, акаунти, позивні, картки, гаманці | `test_requisites_cards_phones_wallets`, `test_identifiers_accounts_and_callsigns` |
| LLM-збагачення | `judge.py` | `candidates`, `judge_one`, `run`, `share_verdicts` | 6 442 вердикти, $1.36, один вердикт на текст | схема `Verdict` (pydantic), калібрування нижче |
| Знання про сутності | `judge.py` | `post_entities`, `entity_key`, `novelty` | 6 666 сутностей, 3 419 нових | `test_novelty_marks_only_unseen_entities` |
| Індексація й retrieval | `hw2-rag/src/tg_rag` | `ingest_channels`, `dedup`, `mask_post_text`, `get_embedder`, `retrieve` → `hybrid_search` → `rrf_merge` → `rerank` | pgvector + FTS, контекст з цитатами | evals ДЗ2 з gate у CI |
| Reasoning | `hw3-agent`, `hw4-api/radar_api/agent.py` | `RadarAgent`, `search_posts`, `calculate`, `add_to_watchlist`, `MemoryStore`, MCP `osint-registry` | відповідь з джерелами або «не знаю» | `hw3-agent/evals/checks.py` |
| Serving і guardrails | `hw4-api/radar_api` | `main.py`, `Store`, `mask_for_model_input`, `scan_injection`, `check_output`, `StreamGuard` | `/v1/ask`, `/v1/ask/stream`, `/v1/radar/*` | 55 офлайн-тестів, evals атак |
| Failover | `llm.py`, `local.py` | `FallbackLLM`, `build`, `LocalModels` | Haiku → Ollama на GPU → кеш / 503 | `test_dead_key_falls_back_and_opens_breaker_at_once`, `test_both_providers_down_gives_503_or_stale_cache` |
| Evaluation і калібрування | `judge.py`, вкладка «Розмітка» | `sample`, `calibrate`, `kappa`, `agreement`, `try_model`, `compare_models` | κ квадратичний 0.75, «важливо» κ 0.64 | `evals/results/judge-calibration.json` |
| Observability | `obs.py` | `Trace`, `TraceSink`, `Metrics`, `ProviderAlert` | trace по етапах, `/metrics`, алерт | вкладка «Службове» |
| Продукт | `static/index.html` | 8 вкладок | дайджест, картки сутностей, «Терміни», тренди | скриншоти в демо |

Детальніше про кожен шар — [README ДЗ4](../hw4-api/README.md#архітектура), про retrieval — [README ДЗ2](../hw2-rag/README.md).

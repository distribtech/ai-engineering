"""Пайплайн «Радару» для вкладки «Пайплайн»: етапи AI-інженерії, модулі й функції. Той самий зміст, що в
final-project/PIPELINE.md. Імена тут перевіряє CI (final-project/check_docs.py): кожна функція з funcs має бути
визначена в одному з файлів modules. Без імпортів — модуль читається й поза застосунком."""

# lane: src — джерело, off — офлайн-конвеєр радару, on — онлайн-запит «Питання», qa — якість і нагляд
STAGES = [
    {"id": "collect", "n": "1", "lane": "src", "title": "Збір даних",
     "modules": ["tools/tg-collector/scraper.py", "hw4-api/radar_api/feed.py"],
     "funcs": ["Fetcher", "collect"],
     "what": "Пости публічних каналів через веб-версію t.me/s — без акаунта й API-ключів. Сторона каналу "
             "(ворожий / дружній) задається в config.json і визначає, що далі показувати, а що маскувати. "
             "Живий збір — кнопка «Зібрати» у «Каналах» (фонова задача 202 + статус).",
     "check": "сторону кожного каналу перевіряє CI (check_docs.py); живий збір — вручну, потрібна мережа"},
    {"id": "ingest", "n": "2", "lane": "off", "title": "Ingestion і preprocessing",
     "modules": ["hw4-api/radar_api/feed.py"],
     "funcs": ["load", "post_row", "clean", "fingerprint", "insert_posts"],
     "what": "Вікно з 01.08.2026, пости ≥ 80 символів. Текст очищується й зберігається один раз; публікація — лише "
             "посилання на нього. Відбиток не зважає на регістр, емодзі й пунктуацію, але зважає на цифри: "
             "шаблонний збір з іншою карткою — інший текст.",
     "check": "test_duplicate_text_stored_once_and_counted_as_repost, test_migrates_old_posts_table"},
    {"id": "features", "n": "3", "lane": "off", "title": "Ознаки кодом, без LLM",
     "modules": ["hw4-api/radar_api/feed.py"],
     "funcs": ["categorize", "is_fundraising", "identifiers", "requisites", "luhn"],
     "what": "Категорії потреб (словники RU/UK), ознака збору, @акаунти, позивні, картки з перевіркою Луна, "
             "СБП-телефони лише поруч зі словами про переказ, крипта, платіжні посилання. Відтворювано й безкоштовно.",
     "check": "test_requisites_cards_phones_wallets, test_identifiers_accounts_and_callsigns"},
    {"id": "judge", "n": "4", "lane": "off", "title": "LLM-збагачення: суддя",
     "modules": ["hw4-api/radar_api/judge.py"],
     "funcs": ["candidates", "judge_one", "run", "share_verdicts", "Verdict"],
     "what": "Haiku 5.5 за промптом judge-v1: важливість 0–3, категорія, «пост про новинку», до 6 сутностей, сума, "
             "«чому». Відповідь — схема pydantic, одна спроба виправлення. Один вердикт на текст, копії отримують його "
             "безкоштовно.",
     "check": "калібрування на 60 постах (етап 9); схема Verdict"},
    {"id": "entities", "n": "5", "lane": "off", "title": "Знання про сутності",
     "modules": ["hw4-api/radar_api/judge.py"],
     "funcs": ["post_entities", "entity_key", "novelty"],
     "what": "Сутності з коду й від судді зводяться до одного ключа. Нова — якщо її немає в усій історії ворожих "
             "каналів до 01.08.2026 (148 МБ): вирішує код, а не модель.",
     "check": "test_novelty_marks_only_unseen_entities"},
    {"id": "radar", "n": "", "lane": "off", "title": "Видача радару",
     "modules": ["hw4-api/radar_api/radar.py"],
     "funcs": ["make_router"],
     "what": "/digest — пріоритет = важливість + 1 за нову сутність; /terms, /entities, /trends, /channels, /collect. "
             "Дружні канали в дайджест і до моделі не потрапляють.",
     "check": "test_digest_ranks_new_entity_first_and_hides_friendly"},
    {"id": "index", "n": "6", "lane": "on", "title": "Індексація",
     "modules": ["hw2-rag/src/tg_rag"],
     "funcs": ["ingest_channels", "dedup", "mask_post_text", "get_embedder"],
     "what": "Чанк = пост, дедуплікація (точна + MinHash), маскування за стороною каналу, bge-m3 у pgvector і FTS.",
     "check": "тести й evals ДЗ2 з порогом у CI"},
    {"id": "gateway", "n": "8", "lane": "on", "title": "Gateway і guard_in",
     "modules": ["hw4-api/radar_api"],
     "funcs": ["ApiKey", "Store", "mask_for_model_input", "scan_injection"],
     "what": "Ключ, ліміт запитів, денний бюджет, кеш у Redis. Персональні дані маскуються до моделі, ін'єкції в "
             "запиті шукаються до виклику.",
     "check": "test_missing_or_wrong_key_is_401, test_pii_masked_before_model_and_in_logs_but_tool_gets_real_value, "
              "test_input_injection_blocked_and_model_not_called"},
    {"id": "agent", "n": "7", "lane": "on", "title": "Reasoning: агент",
     "modules": ["hw4-api/radar_api/agent.py", "hw3-agent"],
     "funcs": ["RadarAgent", "search_posts", "calculate", "add_to_watchlist", "MemoryStore"],
     "what": "Цикл агента з лімітами кроків і токенів. Інструменти: пошук, калькулятор, список спостереження "
             "(лише через підтвердження людиною), пам'ять. MCP osint-registry з правами за групою.",
     "check": "evals ДЗ3 (hw3-agent/evals/checks.py)"},
    {"id": "retrieval", "n": "6", "lane": "on", "title": "Retrieval",
     "modules": ["hw2-rag/src/tg_rag/retrieval.py"],
     "funcs": ["retrieve", "hybrid_search", "rrf_merge", "rerank"],
     "what": "FTS + ідентифікатори + bge-m3, злиття RRF, cross-encoder reranker. Контекст з номерами джерел.",
     "check": "evals ДЗ2: recall, faithfulness, gate"},
    {"id": "failover", "n": "8", "lane": "on", "title": "Failover",
     "modules": ["hw4-api/radar_api/llm.py", "hw4-api/radar_api/local.py"],
     "funcs": ["FallbackLLM", "build", "LocalModels"],
     "what": "Haiku 5.5 → локальна модель в Ollama на GPU → кеш або 503. Мертвий ключ одразу відкриває breaker.",
     "check": "test_dead_key_falls_back_and_opens_breaker_at_once, test_both_providers_down_gives_503_or_stale_cache"},
    {"id": "guard_out", "n": "8", "lane": "on", "title": "guard_out",
     "modules": ["hw4-api/radar_api/guardrails.py"],
     "funcs": ["check_output", "StreamGuard"],
     "what": "Посилання, яких не було в джерелах, замінюються позначкою; персональні дані маскуються; відповідь з "
             "цитатою системного промпту блокується. У стрімі StreamGuard не розриває телефон між подіями. Далі JSON або SSE.",
     "check": "test_output_guard_replaces_invented_links, test_output_guard_blocks_system_prompt_leak, "
              "test_stream_guard_never_splits_a_phone_between_events"},
    {"id": "eval", "n": "9", "lane": "qa", "title": "Evaluation і калібрування",
     "modules": ["hw4-api/radar_api/judge.py", "hw2-rag/src/tg_rag/evaluation/regression.py"],
     "funcs": ["sample", "calibrate", "kappa", "agreement", "try_model", "compare_models", "gate"],
     "what": "Сліпа розмітка стратифікованої вибірки у вкладці «Розмітка», κ квадратичний і для «важливо ≥ 2», "
             "порівняння судді з локальними моделями. Регресійний gate ДЗ2 у CI.",
     "check": "evals/results/judge-calibration.json"},
    {"id": "obs", "n": "10", "lane": "qa", "title": "Observability",
     "modules": ["hw4-api/radar_api/obs.py"],
     "funcs": ["Trace", "TraceSink", "Metrics", "ProviderAlert"],
     "what": "Trace кожного запиту по етапах у мс, метрики Prometheus на /metrics, алерт черговому при збоях "
             "провайдера. Видно у вкладці «Службове».",
     "check": "test_alert_fires_once_on_primary_failures_and_writes_log, test_metrics_four_signals_exposed"},
]

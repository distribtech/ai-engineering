CREATE EXTENSION IF NOT EXISTS vector;

-- документ: «канал × місяць» (HTML з t.me) або аналітичний PDF
CREATE TABLE IF NOT EXISTS documents (
    id            BIGSERIAL PRIMARY KEY,
    doc_key       TEXT NOT NULL,              -- стабільний ключ: uavdev_2026-09, kse_foundation_q1_2026
    file_name     TEXT NOT NULL,
    title         TEXT NOT NULL,
    source_url    TEXT,
    format        TEXT NOT NULL CHECK (format IN ('html', 'pdf')),
    side          TEXT NOT NULL CHECK (side IN ('hostile', 'friendly', 'reference')),
    channel       TEXT,                       -- для HTML: username каналу
    period        TEXT,                       -- YYYY-MM для каналів, рік/дата для PDF
    published     DATE,                       -- дата документа (для PDF) або перший день місяця
    content_hash  TEXT NOT NULL,
    version       INT NOT NULL DEFAULT 1,
    is_active     BOOLEAN NOT NULL DEFAULT TRUE,
    storage_path  TEXT NOT NULL,
    page_count    INT NOT NULL,               -- для HTML: кількість постів
    chunking      TEXT NOT NULL DEFAULT 'post',
    uploaded_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE UNIQUE INDEX IF NOT EXISTS documents_one_active ON documents (doc_key, chunking) WHERE is_active;

-- page_from/page_to: для PDF — сторінки, для постів — id поста (post_id), щоб метрики
-- «документ + сторінка» однаково працювали для обох форматів
CREATE TABLE IF NOT EXISTS chunks (
    id             BIGSERIAL PRIMARY KEY,
    document_id    BIGINT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index    INT NOT NULL,
    page_from      INT NOT NULL,
    page_to        INT NOT NULL,
    section_title  TEXT,
    chunk_type     TEXT NOT NULL CHECK (chunk_type IN ('post', 'text', 'table', 'figure_caption', 'fixed')),
    side           TEXT NOT NULL,
    channel        TEXT,
    post_date      TIMESTAMPTZ,
    post_url       TEXT,
    content        TEXT NOT NULL,
    content_lemmas TEXT NOT NULL,
    tsv            TSVECTOR GENERATED ALWAYS AS (to_tsvector('simple', content_lemmas)) STORED,
    articles_norm  TEXT[] NOT NULL DEFAULT '{}',  -- ідентифікатори: гаманці, @-акаунти, коди моделей
    embedding      VECTOR(1024) NOT NULL,
    content_hash   TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS chunks_embedding ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS chunks_tsv ON chunks USING GIN (tsv);
CREATE INDEX IF NOT EXISTS chunks_articles ON chunks USING GIN (articles_norm);
CREATE INDEX IF NOT EXISTS chunks_document ON chunks (document_id);
CREATE INDEX IF NOT EXISTS chunks_filters ON chunks (side, channel, post_date);

-- дублікати, які не потрапили в індекс: точні (хеш) і майже-дублікати (MinHash)
CREATE TABLE IF NOT EXISTS duplicates (
    id          BIGSERIAL PRIMARY KEY,
    doc_key     TEXT NOT NULL,
    post_id     INT NOT NULL,
    post_url    TEXT,
    kind        TEXT NOT NULL CHECK (kind IN ('exact', 'near')),
    original    TEXT NOT NULL,              -- url поста, який лишився в індексі
    similarity  REAL
);

CREATE TABLE IF NOT EXISTS ocr_review_queue (
    id          BIGSERIAL PRIMARY KEY,
    document_id BIGINT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    page        INT NOT NULL,
    confidence  REAL NOT NULL,
    status      TEXT NOT NULL DEFAULT 'pending',
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS messages (
    id         BIGSERIAL PRIMARY KEY,
    session_id TEXT NOT NULL,
    role       TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content    TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS messages_session ON messages (session_id, id);

CREATE TABLE IF NOT EXISTS traces (
    id              BIGSERIAL PRIMARY KEY,
    session_id      TEXT NOT NULL,
    question        TEXT NOT NULL,
    intent          JSONB,
    rewritten_query TEXT,
    query_articles  TEXT[],
    candidates      JSONB,
    outcome         TEXT,
    answer          TEXT,
    citations       JSONB,
    verification    JSONB,
    usage           JSONB,
    cost_usd        NUMERIC(12, 6),
    latency_ms      JSONB,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS feedback (
    id         BIGSERIAL PRIMARY KEY,
    trace_id   BIGINT NOT NULL REFERENCES traces(id) ON DELETE CASCADE,
    useful     BOOLEAN NOT NULL,
    comment    TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

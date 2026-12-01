from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore")

    database_url: str = "postgresql://rag:rag@localhost:5445/tgrag"

    # моделі відповіді й судді: OpenRouter (OpenAI-сумісний API)
    openrouter_api_key: str | None = None
    openrouter_url: str = "https://openrouter.ai/api/v1"
    llm_answer_model: str = "anthropic/claude-haiku-5.5"
    llm_fast_model: str = "anthropic/claude-haiku-5.5"
    llm_judge_model: str = "anthropic/claude-haiku-5.5"
    llm_timeout: float = 120.0
    llm_reasoning_effort: str = "low"  # minimal | low | medium | high (OpenRouter reasoning.effort)

    embedding_model: str = "BAAI/bge-m3"
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    device: str | None = None  # None = автовибір (cuda/mps/cpu)

    # локальна модель (Ollama): резерв, коли OpenRouter недоступний, і маскування дружніх постів
    local_llm_model: str | None = None
    local_llm_url: str = "http://localhost:11434"
    local_llm_timeout: float = 300.0
    remote_retry_after_s: float = 60.0
    mask_llm_model: str = "gemma4:31b"

    # ingestion
    chunk_max_chars: int = 1800  # ~450-600 токенів; довші пости ріжемо за абзацами
    chunk_min_chars: int = 40  # коротші пости («+», «Channel photo updated») не індексуємо
    chunk_overlap_paragraphs: int = 1
    fixed_chunk_chars: int = 2400  # базова лінія для порівняння: фіксований розмір без меж постів
    fixed_chunk_overlap: int = 200
    near_dup_threshold: float = 0.85  # Jaccard за MinHash для майже-дублікатів (репостів з правками)
    table_max_rows: int = 25
    ocr_min_text_chars: int = 40
    ocr_min_confidence: float = 60.0
    header_footer_ratio: float = 0.6

    # пошук
    fts_top_k: int = 30
    vector_top_k: int = 30
    rrf_k: int = 60
    rerank_top_n: int = 30
    context_top_k: int = 8
    context_budget_tokens: int = 3000  # бюджет на фрагменти в промпті відповіді
    rerank_threshold: float = 0.1  # відкалібровано на eval (REPORT.md, «Поріг rerank»): 0.2 різав питання з точними назвами
    history_turns: int = 6

    data_dir: Path = ROOT / "data"


@lru_cache
def get_settings() -> Settings:
    return Settings()

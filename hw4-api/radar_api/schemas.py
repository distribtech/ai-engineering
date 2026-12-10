"""Схеми API. Неправильний запит отримує 422 від FastAPI ще до агента."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class AskRequest(Strict):
    question: str = Field(min_length=2, max_length=1000, description="Питання аналітика про корпус каналів")
    no_cache: bool = Field(default=False, description="Не брати відповідь з кешу (наприклад, після нового збору)")
    model: str | None = Field(default=None, pattern=r"^(auto|local:[\w.\-/]+(:[\w.\-]+)?)$",
                              description="auto — OpenRouter → запасна; local:<модель Ollama> — лише локальна на GPU, $0")


class GuardEvent(BaseModel):
    stage: str
    decision: str
    rules: list[str] | None = None
    flags: list[str] | None = None
    pii: dict | None = None
    tool: str | None = None


class PendingAction(BaseModel):
    id: str
    tool: str
    args: dict


class AskResponse(BaseModel):
    answer: str
    sources: list[str] = []
    trace_id: str
    cached: bool = False
    degraded: Literal["no", "stale_cache"] = "no"
    partial: bool = False
    stop: str
    model: str | None = None
    usd: float = 0.0
    seconds: float = 0.0
    guard: list[GuardEvent] = []
    pending_actions: list[PendingAction] = []


class DigestRequest(Strict):
    month: Literal["2026-08", "2026-09", "2026-10"]
    channels: list[str] | None = Field(default=None, max_length=12, description="За замовчуванням — усі ворожі канали")


class JobAccepted(BaseModel):
    job_id: str
    status: str
    status_url: str


class Job(BaseModel):
    id: str
    kind: str
    status: Literal["queued", "running", "done", "failed", "interrupted"]
    progress: int = 0
    total: int | None = None
    created: str
    finished: str | None = None
    result: list[dict] | None = None
    error: str | None = None
    usd: float | None = None


class ActionResult(BaseModel):
    id: str
    status: Literal["done", "rejected"]
    result: dict | None = None

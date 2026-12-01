"""HTTP API: POST /chat (SSE), POST /feedback, GET /pdf/{id}, GET /health; UI: / і /evals."""

import json
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

from .config import ROOT
from .db import connection
from .pipeline import ChatRequest, Pipeline
from .retrieval import Filters
from .web import router as web_router

app = FastAPI(title="TG RAG: збори в Telegram-каналах")
app.include_router(web_router)


class ChatIn(BaseModel):
    session_id: str = Field(min_length=1, max_length=128)
    message: str = Field(min_length=1, max_length=2000)
    filters: "FiltersIn | None" = None


class FiltersIn(BaseModel):
    sides: list[Literal["hostile", "friendly", "reference"]] | None = None
    channels: list[str] | None = None
    date_from: str | None = Field(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$")
    date_to: str | None = Field(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$")


ChatIn.model_rebuild()


class FeedbackIn(BaseModel):
    trace_id: int
    useful: bool
    comment: str | None = Field(default=None, max_length=2000)


@app.on_event("startup")
def warm_up() -> None:
    # перше завантаження bge-m3 і reranker займає секунди, тож робимо його до першого запиту
    from .models.embedder import get_embedder
    from .models.reranker import get_reranker

    get_embedder()
    get_reranker()


@app.post("/chat")
async def chat(body: ChatIn) -> EventSourceResponse:
    f = body.filters
    req = ChatRequest(body.session_id, body.message,
                      Filters(sides=f.sides, channels=f.channels, date_from=f.date_from, date_to=f.date_to) if f else None)

    async def events():
        async for ev in Pipeline().run(req):
            yield {"event": ev["event"], "data": json.dumps(ev["data"], ensure_ascii=False)}

    return EventSourceResponse(events())


@app.post("/feedback")
def feedback(body: FeedbackIn) -> dict:
    with connection() as conn:
        exists = conn.execute("SELECT 1 FROM traces WHERE id = %s", (body.trace_id,)).fetchone()
        if not exists:
            raise HTTPException(404, "trace not found")
        conn.execute("INSERT INTO feedback (trace_id, useful, comment) VALUES (%s, %s, %s)",
                     (body.trace_id, body.useful, body.comment))
    return {"ok": True}


@app.get("/pdf/{document_id}")
def pdf(document_id: int) -> FileResponse:
    with connection() as conn:
        row = conn.execute("SELECT storage_path, file_name FROM documents WHERE id = %s",
                           (document_id,)).fetchone()
    path = ROOT / row["storage_path"] if row else None
    if not row or not path.exists() or path.suffix != ".pdf":
        raise HTTPException(404, "document not found")
    return FileResponse(path, media_type="application/pdf",
                        headers={"Content-Disposition": f'inline; filename="{row["file_name"]}"'})


@app.get("/health")
def health() -> dict:
    with connection() as conn:
        docs = conn.execute("SELECT count(*) AS n FROM documents WHERE is_active").fetchone()["n"]
    return {"status": "ok", "active_documents": docs}

from __future__ import annotations

from fastapi import FastAPI

from src.app.assistant import SupportAssistant
from src.app.schemas import AskRequest, SupportAnswer

app = FastAPI(title="Evaluated Support Assistant API", version="0.1.0")
assistant = SupportAssistant()


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "support-assistant"}


@app.post("/api/v1/ask", response_model=SupportAnswer)
async def ask(payload: AskRequest) -> SupportAnswer:
    return await assistant.aanswer(payload.question)

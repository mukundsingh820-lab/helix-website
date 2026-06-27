"""
HELIX API — FastAPI wrapper around helix_core.py
Run locally:  uvicorn main:app --reload --port 8000
Deploy on Render: see render.yaml / start command in README
"""
import os
import uuid

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

import helix_core as core

app = FastAPI(title="HELIX API", version="1.0.0")

# Allow your Vercel frontend (and localhost for dev) to call this API
FRONTEND_ORIGINS = os.getenv("FRONTEND_ORIGINS", "*").split(",")

app.add_middleware(
    CORSMiddleware,
    allow_origins=FRONTEND_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    message: str
    session_id: str | None = None


class ChatResponse(BaseModel):
    reply: str
    session_id: str


class HistoryItem(BaseModel):
    role: str
    content: str


@app.get("/")
def root():
    return {"status": "ok", "service": "HELIX API"}


@app.get("/health")
def health():
    return {"status": "healthy", "groq_configured": bool(core.GROQ_API_KEY)}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    if not req.message or not req.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty")

    session_id = req.session_id or str(uuid.uuid4())
    try:
        reply = core.handle_user_message(session_id, req.message.strip())
    except Exception as exc:
        core.logger.error(f"Chat handling failed: {exc}")
        raise HTTPException(status_code=500, detail=f"Internal error: {exc}")

    return ChatResponse(reply=reply, session_id=session_id)


@app.get("/history/{session_id}", response_model=list[HistoryItem])
def history(session_id: str, limit: int = 20):
    msgs = core.load_recent(session_id, limit=limit)
    return [HistoryItem(role=m["role"], content=m["content"]) for m in msgs]


@app.delete("/history/{session_id}")
def clear_history(session_id: str):
    core.clear_memory(session_id)
    return {"status": "cleared", "session_id": session_id}

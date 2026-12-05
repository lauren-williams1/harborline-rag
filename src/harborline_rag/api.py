"""Milestone 9 - API: FastAPI service around the Assistant.

Endpoints
  GET  /health       release, fallback mode, index id (for load balancers and monitoring)
  POST /chat         full JSON response
  POST /chat/stream  Server-Sent Events: meta -> token... -> done

Run:  uvicorn harborline_rag.api:app --app-dir src

Request shape is validated by pydantic (a string, 1-2000 characters). Content is NOT
inspected here; sensitive-data handling happens in the router and pii.py.

IMPORTANT about streaming: the answer must be validated BEFORE any of it is shown, so the
stream starts only after generation and validation finish. "Time to first token" here is
therefore the whole pipeline time, not the model's first token. That is the honest cost of
validate-then-show, and it is why the 2-second target (open issue OI-1) needs either a
faster model/pipeline or a looser definition. The `done` event reports ttft against the budget.

Privacy: this service never logs request bodies itself. Make sure your server, proxy and
monitoring stack don't either.
"""
from __future__ import annotations

import json
import re
import time
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from .audit import AuditError
from .config import AppConfig, get_config
from .pipeline import Assistant, build_assistant


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def create_app(assistant: Optional[Assistant] = None, cfg: Optional[AppConfig] = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Build the assistant at startup so a missing index or bad config fails the deploy,
        # not the first customer request.
        if getattr(app.state, "assistant", None) is None:
            app.state.cfg = cfg or get_config()
            app.state.assistant = build_assistant(app.state.cfg)
        yield

    app = FastAPI(title="Harborline Virtual Assistant", lifespan=lifespan)
    if assistant is not None:
        app.state.assistant = assistant
        app.state.cfg = cfg or assistant.cfg

    @app.get("/health")
    def health() -> dict:
        a: Assistant = app.state.assistant
        return {
            "status": "ok",
            "release_version": a.cfg.env.release_version,
            "prompt_version": a.cfg.release.prompt_version,
            "fallback_mode": a.fallback_mode,
            "index_id": a.index_id,
        }

    @app.post("/chat")
    def chat(req: ChatRequest) -> dict:
        try:
            return app.state.assistant.respond(req.question).to_dict()
        except AuditError:
            # Fail closed: no audit record means no answer.
            raise HTTPException(status_code=503, detail="Service temporarily unavailable")

    @app.post("/chat/stream")
    def chat_stream(req: ChatRequest) -> StreamingResponse:
        a: Assistant = app.state.assistant
        budget = a.cfg.latency_budget_ms.time_to_first_token_p99

        def events():
            t0 = time.perf_counter()
            try:
                resp = a.respond(req.question)
            except AuditError:
                yield _sse("error", {"detail": "Service temporarily unavailable"})
                return
            yield _sse("meta", {
                "request_id": resp.request_id, "route": resp.route, "reason": resp.reason,
                "handoff": resp.handoff, "sources": resp.sources, "confidence": resp.confidence,
            })
            ttft = None
            for piece in re.findall(r"\S+\s*", resp.answer):
                if ttft is None:
                    ttft = round((time.perf_counter() - t0) * 1000, 2)
                yield _sse("token", {"text": piece})
            yield _sse("done", {
                "ttft_ms": ttft, "ttft_budget_ms": budget,
                "within_ttft_budget": ttft is not None and ttft <= budget,
                "latency_ms": resp.latency_ms,
            })

        return StreamingResponse(events(), media_type="text/event-stream")

    return app


app = create_app()

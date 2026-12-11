"""FastAPI service.

    uvicorn app.main:app
    curl -s localhost:8000/triage -H 'content-type: application/json' \\
         -d '{"subject": "Refund", "body": "I was charged SGD 310 twice, please refund one."}'
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from . import model_store
from .config import load_settings
from .llm import make_llm
from .pipeline import TriagePipeline
from .schemas import TicketIn, TriageResponse

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("triage")

state: dict = {}


def build_pipeline() -> TriagePipeline:
    settings = load_settings()
    model = model_store.load_or_train(settings.model_path, settings.data_path)
    llm = make_llm(settings)
    pipe = TriagePipeline(model, llm, settings)
    log.info("model trained %s on %s tickets; escalate below %.3f; LLM: %s (max share %.0f%%, timeout %.1fs)",
             model.meta.get("trained_at"), model.meta.get("n_train"), pipe.escalate_below,
             llm.name if llm else "disabled", settings.llm_max_share * 100, settings.llm_timeout_s)
    return pipe


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["pipeline"] = build_pipeline()
    # warm-up so the first real request does not pay one-off costs
    state["pipeline"].triage(TicketIn(body="How do I reset my password?"))
    state["pipeline"].budget.reset()
    yield
    state.clear()


app = FastAPI(title="Ticket triage", version="1.0.0", lifespan=lifespan)


@app.post("/triage", response_model=TriageResponse)
def triage(ticket: TicketIn) -> TriageResponse:
    # sync endpoint: FastAPI runs it in a worker thread, so CPU work and the
    # (rare) blocking LLM call do not block the event loop.
    return state["pipeline"].triage(ticket)


@app.get("/health")
def health() -> dict:
    pipe: TriagePipeline = state["pipeline"]
    meta = pipe.model.meta
    return {
        "status": "ok",
        "model_trained_at": meta.get("trained_at"),
        "model_n_train": meta.get("n_train"),
        "escalate_below": pipe.escalate_below,
        "llm": pipe.llm.name if pipe.llm else None,
        "llm_share_so_far": round(pipe.budget.used_share, 4),
        "tickets_seen": pipe.budget.tickets,
    }

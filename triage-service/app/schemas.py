from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Team = Literal["Account", "Billing", "Sales", "Shipping", "Technical"]
Priority = Literal["P1", "P2", "P3", "P4"]
Action = Literal["auto_reply", "human"]


class TicketIn(BaseModel):
    model_config = ConfigDict(extra="ignore")

    ticket_id: str | None = Field(default=None, max_length=64)
    subject: str | None = Field(default=None, max_length=1000)
    body: str = Field(default="", max_length=50000)
    created_at: datetime | None = None

    @model_validator(mode="after")
    def _has_text(self) -> "TicketIn":
        if not (self.body or "").strip() and not (self.subject or "").strip():
            raise ValueError("a ticket needs a non-blank body or subject")
        return self


class TriageResponse(BaseModel):
    ticket_id: str | None = None
    team: Team
    priority: Priority
    action: Action
    confidence: float = Field(ge=0.0, le=1.0)
    handled_by: Literal["model", "llm"]
    reason: str = Field(max_length=500)

    model_config = ConfigDict(json_schema_extra={"example": {
        "ticket_id": "TKT-100014", "team": "Billing", "priority": "P2", "action": "human",
        "confidence": 0.91, "handled_by": "model",
        "reason": "Billing/P2: refund/charge dispute of 58.33 ...; customer threatens chargeback",
    }})

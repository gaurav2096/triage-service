"""Routing: light model -> (LLM if unsure and within budget) -> safety gate.

    confidence >= escalate_below      -> light model decides            handled_by=model
    confidence <  escalate_below
        LLM configured + budget left  -> LLM decides (policy re-applied) handled_by=llm
        otherwise / LLM fails         -> human, light model's best guess for routing

Whoever decides, the policy layer is applied last, and an auto-reply needs
both "keys": the decider says auto_reply AND the confidence clears the bar
(for the LLM path the light model must also lean towards auto_reply). A wrong
auto-reply is the expensive mistake (the customer gets a canned answer to a
problem nobody looked at); a needless human review only costs agent time.
"""
from __future__ import annotations

import logging
from dataclasses import replace

from .budget import LLMBudget
from .config import Settings
from .llm import LLMClient
from .model import LightModel, LightPrediction
from .policy import decide_action, describe, escalate_priority
from .preprocess import prepare
from .schemas import TicketIn, TriageResponse

log = logging.getLogger(__name__)


class TriagePipeline:
    def __init__(self, model: LightModel, llm: LLMClient | None = None, settings: Settings | None = None):
        self.model = model
        self.llm = llm
        if settings is not None and settings.auto_approval_limit is not None:
            self.model.policy = replace(self.model.policy, auto_approval_limit=settings.auto_approval_limit)
        self.escalate_below = (settings.escalate_below if settings and settings.escalate_below is not None
                               else model.thresholds.get("escalate_below", 0.8))
        self.llm_min_conf = settings.llm_min_confidence if settings else 0.7
        self.budget = LLMBudget(share=settings.llm_max_share if settings else 0.25,
                                burst=settings.llm_burst if settings else 5.0)

    # ----------------------------------------------------------------- main
    def triage(self, ticket: TicketIn) -> TriageResponse:
        prep = prepare(ticket.subject, ticket.body)
        lp = self.model.predict(prep)
        self.budget.register_ticket()

        if lp.confidence >= self.escalate_below:
            return self._from_light(ticket, lp)

        if self.llm is None:
            return self._defer(ticket, lp, "no LLM configured")
        if not self.budget.try_acquire():
            return self._defer(ticket, lp, "LLM budget for this period used up")

        result = self.llm.classify(prep)
        if result.verdict is None:
            return self._defer(ticket, lp, f"LLM unavailable ({result.error})")
        return self._from_llm(ticket, prep, lp, result.verdict)

    # ------------------------------------------------------------ branches
    def _from_light(self, ticket: TicketIn, lp: LightPrediction) -> TriageResponse:
        head = f"{lp.team}/{lp.priority}"
        notes = describe(lp.signals, self.model.policy)
        terms = f" (key terms: {', '.join(lp.key_terms)})" if lp.key_terms else ""
        if lp.action == "auto_reply":
            reason = f"{head}: routine request covered by a standard reply{terms}"
        elif notes:
            reason = f"{head}: " + "; ".join(notes)
        else:
            reason = f"{head}: needs an agent to act or investigate{terms}"
        return self._response(ticket, lp.team, lp.priority, lp.action, lp.confidence, "model", reason)

    def _defer(self, ticket: TicketIn, lp: LightPrediction, why: str) -> TriageResponse:
        terms = f", key terms: {', '.join(lp.key_terms)}" if lp.key_terms else ""
        reason = (f"Low confidence ({lp.confidence:.2f} < {self.escalate_below:.2f}) and {why}: "
                  f"sent to a human. Best guess {lp.team}/{lp.priority}{terms}")
        return self._response(ticket, lp.team, lp.priority, "human", lp.confidence, "model", reason)

    def _from_llm(self, ticket: TicketIn, prep, lp: LightPrediction, v) -> TriageResponse:
        sig = prep.signals
        policy = self.model.policy
        priority = escalate_priority(v.priority, sig, policy, base_is_final=True)
        action, _ = decide_action(v.action, priority, sig, policy)

        agree = (v.team == lp.team) + (priority == lp.priority)
        # Heuristic until LLM outputs are logged with outcomes and calibrated:
        # self-reported confidence, discounted when the two models disagree.
        conf = v.confidence * (1.0, 0.85, 0.7)[2 - agree]

        notes = []
        if action == "auto_reply" and (conf < self.llm_min_conf or lp.p_auto_reply < 0.5):
            action = "human"
            notes.append("auto-reply needs both models to agree")
        if conf < 0.5:
            action = "human"
            notes.append("low confidence")
        notes += describe(sig, policy)
        reason = f"{v.team}/{priority}: {v.reason}".rstrip(". ")
        if notes:
            reason += "; " + "; ".join(dict.fromkeys(notes))
        return self._response(ticket, v.team, priority, action, conf, "llm", reason)

    @staticmethod
    def _response(ticket, team, priority, action, conf, handled_by, reason) -> TriageResponse:
        resp = TriageResponse(ticket_id=ticket.ticket_id, team=team, priority=priority, action=action,
                              confidence=round(float(min(max(conf, 0.0), 1.0)), 3),
                              handled_by=handled_by, reason=reason[:500])
        log.info("triage %s", resp.model_dump_json())
        return resp

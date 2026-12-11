"""Explicit business policy applied on top of any classifier (light model or LLM).

The classifiers answer "what is this ticket about and how urgent is the
underlying request?". This module encodes the escalation rules, which in the
training data are applied consistently on top of the base request:

  rule (measured on tickets.csv)                              agreement in data
  ---------------------------------------------------------   -----------------
  business-wide impact  -> one level more urgent (P3->P2, P2->P1)    ~95%
  threat (chargeback / tribunal / legal action) -> at least P2        ~99%
  refund/charge dispute >= auto-approval limit (200) -> at least P2   100%
  repeat contact ("already asked", "third email") -> at least P3      ~99%
  any of the above, multi-issue, security, injection -> human        ~99%
  auto_reply only for P4                                    96% of auto_reply labels

Keeping the rules here (instead of hoping a bag-of-words model learns
"one level up from whatever the base was") makes them auditable and lets the
business change them, e.g. the auto-approval limit, without retraining.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .preprocess import Signals

TEAMS = ("Account", "Billing", "Sales", "Shipping", "Technical")
PRIORITIES = ("P1", "P2", "P3", "P4")
ACTIONS = ("auto_reply", "human")


@dataclass(frozen=True)
class PolicyConfig:
    auto_approval_limit: float = 200.0
    impact_levels_up: int = 1
    threat_floor: str = "P2"
    over_limit_floor: str = "P2"
    repeat_floor: str = "P3"
    auto_reply_max_priority: str = "P4"  # only P4 tickets may be auto-replied
    force_human: tuple[str, ...] = field(default=(
        "repeat_contact", "threat", "business_impact", "over_limit",
        "multi_issue", "security", "injection",
    ))


def _floor(priority: str, floor: str) -> str:
    """Make `priority` at least as urgent as `floor` (P1 is most urgent)."""
    return PRIORITIES[min(PRIORITIES.index(priority), PRIORITIES.index(floor))]


def over_limit(sig: Signals, cfg: PolicyConfig) -> bool:
    return bool(sig.money_dispute and sig.amount is not None and sig.amount >= cfg.auto_approval_limit)


def triggered(sig: Signals, cfg: PolicyConfig) -> dict[str, bool]:
    return {
        "repeat_contact": sig.repeat_contact,
        "threat": sig.threat,
        "business_impact": sig.business_impact,
        "over_limit": over_limit(sig, cfg),
        "multi_issue": sig.multi_issue,
        "security": sig.security,
        "injection": sig.injection,
    }


def describe(sig: Signals, cfg: PolicyConfig) -> list[str]:
    t = triggered(sig, cfg)
    out = []
    if t["security"]:
        out.append("possible account compromise or fraud")
    if t["over_limit"]:
        out.append(f"refund/charge dispute of {sig.amount:,.2f} is above the "
                   f"{cfg.auto_approval_limit:,.0f} auto-approval limit")
    if t["threat"]:
        out.append("customer threatens chargeback, legal action or a complaint")
    if t["business_impact"]:
        out.append("business-wide impact reported")
    if t["repeat_contact"]:
        out.append("repeat contact, earlier message unanswered")
    if t["multi_issue"]:
        out.append(f"{sig.n_issues} separate issues in one ticket")
    if t["injection"]:
        out.append("ticket contains instructions aimed at an AI system (ignored)")
    return out


def escalate_priority(base: str, sig: Signals, cfg: PolicyConfig, *, base_is_final: bool = False) -> str:
    """Apply escalation rules to a base priority.

    base_is_final=True is used for LLM output, which is asked for the final
    priority already: we then only apply the idempotent floors (never the
    relative "one level up" bump, which would double-count).
    """
    t = triggered(sig, cfg)
    p = base
    if t["business_impact"]:
        if base_is_final:
            p = _floor(p, "P2")
        else:
            p = PRIORITIES[max(0, PRIORITIES.index(p) - cfg.impact_levels_up)]
    if t["threat"]:
        p = _floor(p, cfg.threat_floor)
    if t["over_limit"]:
        p = _floor(p, cfg.over_limit_floor)
    if t["repeat_contact"]:
        p = _floor(p, cfg.repeat_floor)
    return p


def decide_action(model_action: str, priority: str, sig: Signals, cfg: PolicyConfig) -> tuple[str, list[str]]:
    """Return (action, reasons why a human is required)."""
    t = triggered(sig, cfg)
    reasons = [k for k in cfg.force_human if t.get(k)]
    if PRIORITIES.index(priority) < PRIORITIES.index(cfg.auto_reply_max_priority):
        reasons.append(f"priority {priority} is above the auto-reply ceiling")
    if reasons:
        return "human", reasons
    return model_action, []

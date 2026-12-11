import random

from app.budget import LLMBudget


def test_never_exceeds_share_even_if_every_ticket_wants_the_llm():
    b = LLMBudget(share=0.25, burst=5)
    for n in range(1, 1001):
        b.register_ticket()
        b.try_acquire()
        assert b.calls <= 0.25 * n + 1e-9
    assert b.calls == 250


def test_bursty_traffic_stays_within_share():
    rng = random.Random(0)
    b = LLMBudget(share=0.25, burst=5)
    for _ in range(5000):
        b.register_ticket()
        if rng.random() < 0.4:  # 40% of tickets would like the LLM
            b.try_acquire()
    assert b.used_share <= 0.25


def test_first_tickets_cannot_spend_unearned_budget():
    b = LLMBudget(share=0.25)
    b.register_ticket()
    assert not b.try_acquire()

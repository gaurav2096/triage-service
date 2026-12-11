from app.policy import PolicyConfig, decide_action, escalate_priority
from app.preprocess import Signals

CFG = PolicyConfig()


def test_business_impact_raises_one_level():
    sig = Signals(business_impact=True)
    assert escalate_priority("P3", sig, CFG) == "P2"
    assert escalate_priority("P2", sig, CFG) == "P1"
    assert escalate_priority("P1", sig, CFG) == "P1"


def test_floors_are_floors_not_bumps():
    assert escalate_priority("P3", Signals(threat=True), CFG) == "P2"
    assert escalate_priority("P2", Signals(threat=True), CFG) == "P2"   # not P1
    assert escalate_priority("P4", Signals(repeat_contact=True), CFG) == "P3"
    assert escalate_priority("P2", Signals(repeat_contact=True), CFG) == "P2"


def test_auto_approval_limit_is_configurable():
    sig = Signals(money_dispute=True, amount=350.0)
    assert escalate_priority("P3", sig, CFG) == "P2"
    assert escalate_priority("P3", sig, PolicyConfig(auto_approval_limit=500)) == "P3"
    # an amount without a dispute (e.g. "what is this charge?") does not escalate
    assert escalate_priority("P4", Signals(amount=900.0), CFG) == "P4"


def test_llm_output_is_not_double_bumped():
    sig = Signals(business_impact=True)
    # the LLM already returns the final priority; impact only acts as a P2 floor
    assert escalate_priority("P2", sig, CFG, base_is_final=True) == "P2"
    assert escalate_priority("P3", sig, CFG, base_is_final=True) == "P2"


def test_risky_tickets_never_auto_reply():
    for sig in (Signals(threat=True), Signals(multi_issue=True, n_issues=2), Signals(security=True),
                Signals(injection=True), Signals(repeat_contact=True)):
        action, reasons = decide_action("auto_reply", "P4", sig, CFG)
        assert action == "human" and reasons


def test_auto_reply_only_for_p4():
    assert decide_action("auto_reply", "P4", Signals(), CFG) == ("auto_reply", [])
    action, _ = decide_action("auto_reply", "P3", Signals(), CFG)
    assert action == "human"

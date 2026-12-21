import csv
import json

import pytest

from baccarat_assistant.logger import ShoeLogger
from baccarat_assistant.rules import Action, Outcome
from baccarat_assistant.state_machine import HandStateMachine, ShoeManager


def play(m, cards):
    st = None
    for c in cards:
        if m.hand.committed:
            m.new_hand()
        st = m.deal(c)
    return st


def slots(m):
    return {s: (c.code if c else None) for s, c in m.hand.slots.items()}


def test_alias():
    assert ShoeManager is HandStateMachine


def test_full_hand_flow_guidance():
    m = HandStateMachine()
    assert m.guidance().action is Action.DEAL_PLAYER_1
    assert m.deal("2").guidance.slot == "B1"
    assert m.deal("3").guidance.slot == "P2"
    assert m.deal("3").guidance.slot == "B2"
    st = m.deal("K")
    assert st.guidance.action is Action.DEAL_PLAYER_3  # P5 B3
    st = m.deal("4")  # P3 = 4, banker 3 draws unless 8
    assert st.guidance.action is Action.DEAL_BANKER_3
    st = m.deal("2")  # P9 B5
    assert st.complete and st.committed
    assert st.result.outcome is Outcome.PLAYER
    assert len(m.history) == 1


def test_natural_completes_after_four_cards():
    m = HandStateMachine()
    st = play(m, ["9", "2", "K", "3"])
    assert st.complete and st.result.natural and st.result.outcome is Outcome.PLAYER


def test_deal_out_of_order_rejected():
    m = HandStateMachine()
    with pytest.raises(ValueError):
        m.deal("5", slot="B1")


def test_new_hand_and_new_shoe():
    m = HandStateMachine()
    play(m, ["9", "2", "K", "3"])
    with pytest.raises(RuntimeError):
        m.deal("5")
    st = m.new_hand()
    assert st.hand_number == 2 and not st.complete
    play(m, ["4", "5", "3", "4"])
    assert len(m.history) == 2
    old = m.shoe_id
    new = m.new_shoe()
    assert new != old and m.history == [] and m.hand.number == 1


def test_confidence_warning():
    m = HandStateMachine(confidence_threshold=0.8)
    m.deal("AS", confidence=0.95)
    st = m.deal("KH", confidence=0.6)
    assert len(st.warnings) == 1 and "B1" in st.warnings[0]
    m.override("B1", "KH")  # dealer confirms -> warning clears
    assert m.warnings() == []


def test_override_before_completion_changes_third_card_requirement():
    m = HandStateMachine()
    play(m, ["2", "3", "3", "K"])  # P5 B3 -> needs P3
    assert m.next_slot() == "P3"
    st = m.override("P1", "4")  # P 4+3 = 7 stands; banker 3 draws
    assert slots(m)["P3"] is None
    assert m.next_slot() == "B3"
    assert any("B3 is now required" in x for x in st.messages)
    st = m.deal("5")
    assert st.complete and st.result.outcome is Outcome.BANKER


def test_override_removes_invalid_third_cards_after_completion():
    m = HandStateMachine()
    play(m, ["2", "3", "3", "K", "5", "2"])  # P5+5=0? 2+3=5 +5 =0 ; B3 +2 =5
    assert m.hand.committed
    assert slots(m)["P3"] == "5" and slots(m)["B3"] == "2"
    st = m.override("P1", "4")  # P 4+3 = 7 stands -> P3 invalid; banker 3 draws (player stood)
    s = slots(m)
    assert s["P3"] is None and s["B3"] == "2"
    assert m.hand.committed and len(m.history) == 1
    assert m.hand.slots["P1"].overridden


def test_override_after_completion_requires_new_third_card_withdraws_hand():
    m = HandStateMachine()
    play(m, ["2", "3", "3", "K", "8"])  # P5, P3=8 -> banker 3 stands. TIE 3-3
    assert m.hand.committed and len(m.history) == 1
    st = m.override("P3", "2")  # banker 3 draws vs 2
    assert not m.hand.committed and len(m.history) == 0
    assert m.next_slot() == "B3"
    assert any("withdrawn" in x for x in st.messages)
    st = m.deal("4")
    assert st.committed and len(m.history) == 1
    assert m.history[0].outcome is Outcome.TIE  # P7 B7


def test_override_natural_invalidates_third_cards():
    m = HandStateMachine()
    play(m, ["2", "3", "3", "K", "8"])
    m.override("B1", "9")  # banker 9 natural
    s = slots(m)
    assert s["P3"] is None
    assert m.history[0].natural and m.history[0].outcome is Outcome.BANKER


def test_override_previous_hand_by_number():
    m = HandStateMachine()
    play(m, ["9", "2", "K", "3"])  # hand 1 player natural
    m.new_hand()
    m.deal("5")  # hand 2 in progress
    st = m.override("P1", "8", hand_number=1)  # hand1: P8 B5 -> still Player
    assert st.affected_hand == 1
    assert m.history[0].outcome is Outcome.PLAYER and m.history[0].player_total == 8
    assert m.hand.number == 2 and m.hand.slots["P1"].code == "5"
    audits = m.committed_hands[1].overrides
    assert audits[-1].after_commit and audits[-1].old_card == "9"


def test_override_clear_initial_slot():
    m = HandStateMachine()
    play(m, ["2", "3", "3"])
    m.override("B1", None)
    assert m.next_slot() == "B1"


def test_unknown_slot_and_hand():
    m = HandStateMachine()
    with pytest.raises(ValueError):
        m.override("X9", "2")
    with pytest.raises(ValueError):
        m.override("P1", "2", hand_number=42)


def test_csv_and_json_logging(tmp_path):
    logger = ShoeLogger(tmp_path)
    m = HandStateMachine(logger=logger, shoe_id="test-shoe", confidence_threshold=0.75)
    play(m, ["9S", "2H", "KD", "3C"])
    m.override("B2", "4C")
    m.new_hand()
    m.deal("5", confidence=0.5)
    play(m, ["5", "3", "4"])

    records = logger.read_jsonl("test-shoe")
    assert [r["record_type"] for r in records] == ["hand", "correction", "hand"]
    first = records[0]
    for key in ("timestamp", "shoe_id", "hand_number", "player_cards", "banker_cards",
                "player_total", "banker_total", "outcome", "natural", "confidences", "overrides"):
        assert key in first
    assert first["outcome"] == "PLAYER" and first["natural"] is True
    corr = records[1]
    assert corr["revision"] == 1 and corr["overrides"][0]["slot"] == "B2"
    assert corr["overrides"][0]["old_card"] == "3C"
    assert records[2]["confidences"]["P1"] == 0.5

    with logger.csv_path("test-shoe").open() as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 3
    assert rows[0]["player_cards"] == "9S KD"
    assert json.loads(rows[1]["overrides"])[0]["new_card"] == "4C"


def test_deal_detected_fixed_roi():
    m = HandStateMachine()
    st = m.deal_detected({"P1": ("4", 0.9), "B1": ("5", 0.9), "P2": ("3", 0.9), "B2": ("4", 0.9)})
    assert st.committed and st.result.natural

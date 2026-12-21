import itertools

import pytest

from baccarat_assistant.rules import Action, BaccaratRules as R, Card, Outcome, hand_total


# ------------------------------------------------------------------- cards
@pytest.mark.parametrize(
    "rank,value",
    [("A", 1)] + [(str(n), n) for n in range(2, 10)] + [("10", 0), ("J", 0), ("Q", 0), ("K", 0)],
)
def test_card_values(rank, value):
    assert Card(rank).value == value


def test_card_validation_and_normalisation():
    assert Card("a", "s").code == "AS"
    assert Card("t").rank == "10"
    assert Card("K", "♥").suit == "H"
    for bad in ("1x", "11", "Z", ""):
        with pytest.raises(ValueError):
            Card(bad)
    with pytest.raises(ValueError):
        Card("A", "X")
    with pytest.raises(ValueError):
        Card("A", confidence=1.5)


@pytest.mark.parametrize(
    "code,rank,suit",
    [("AS", "A", "S"), ("kh", "K", "H"), ("7D", "7", "D"), ("10C", "10", "C"),
     ("10", "10", None), ("9", "9", None), ("T", "10", None), ("tc", "10", "C")],
)
def test_card_parse(code, rank, suit):
    c = Card.parse(code)
    assert (c.rank, c.suit) == (rank, suit)


def test_card_defaults():
    c = Card("5")
    assert c.confidence == 1.0 and c.overridden is False and c.suit is None


# ------------------------------------------------------------------ totals
@pytest.mark.parametrize(
    "cards,total",
    [(["7", "8"], 5), (["K", "Q"], 0), (["9", "9", "9"], 7), (["A", "9"], 0),
     (["6", "7", "K"], 3), (["10", "J", "A"], 1)],
)
def test_hand_total_mod10(cards, total):
    assert hand_total(cards) == total
    assert R.hand_total([Card.parse(c) for c in cards]) == total


# ------------------------------------------------------------- next_action
def test_initial_deal_order():
    assert R.next_action([], []).action is Action.DEAL_PLAYER_1
    assert R.next_action(["A"], []).action is Action.DEAL_BANKER_1
    assert R.next_action(["A"], ["2"]).action is Action.DEAL_PLAYER_2
    assert R.next_action(["A", "3"], ["2"]).action is Action.DEAL_BANKER_2


@pytest.mark.parametrize("p,b", [(["4", "4"], ["2", "3"]), (["2", "3"], ["4", "5"]), (["9", "K"], ["8", "A"])])
def test_naturals_both_stand(p, b):
    g = R.next_action(p, b)
    assert g.action is Action.HAND_COMPLETE
    assert R.is_natural([Card.parse(c) for c in p], [Card.parse(c) for c in b])


def test_player_draws_0_to_5_stands_6_7():
    for total in range(0, 6):
        assert R.player_draws_third(total)
    for total in (6, 7):
        assert not R.player_draws_third(total)
    # Player 5 vs Banker 3 -> player third
    assert R.next_action(["2", "3"], ["A", "2"]).action is Action.DEAL_PLAYER_3
    # Player 6 vs Banker 7 -> both stand
    assert R.next_action(["2", "4"], ["3", "4"]).action is Action.HAND_COMPLETE
    # Player 7 vs Banker 6 -> both stand
    assert R.next_action(["3", "4"], ["2", "4"]).action is Action.HAND_COMPLETE


def test_banker_when_player_stands():
    for b in range(0, 6):
        assert R.banker_draws_third(b, None)
    for b in (6, 7):
        assert not R.banker_draws_third(b, None)
    # Player 6 (stands), Banker 5 -> banker third
    assert R.next_action(["2", "4"], ["2", "3"]).action is Action.DEAL_BANKER_3
    # Player 7 (stands), Banker 6 -> complete
    assert R.next_action(["3", "4"], ["3", "3"]).action is Action.HAND_COMPLETE
    # after banker third dealt -> complete
    assert R.next_action(["2", "4"], ["2", "3", "9"]).action is Action.HAND_COMPLETE


def expected_banker_draw(b, p3):
    """Independent statement of the published tableau."""
    table = {
        0: set(range(10)), 1: set(range(10)), 2: set(range(10)),
        3: {0, 1, 2, 3, 4, 5, 6, 7, 9},
        4: {2, 3, 4, 5, 6, 7},
        5: {4, 5, 6, 7},
        6: {6, 7},
        7: set(),
    }
    return p3 in table[b]


RANK_FOR_VALUE = {0: "K", 1: "A", 2: "2", 3: "3", 4: "4", 5: "5", 6: "6", 7: "7", 8: "8", 9: "9"}


def banker_two_cards(total):
    # total 0 -> K,K ; otherwise split as (total, K)
    return ["K", "K"] if total == 0 else [RANK_FOR_VALUE[total], "K"]


TABLEAU = list(itertools.product(range(0, 8), range(0, 10)))
assert len(TABLEAU) == 80


@pytest.mark.parametrize("b,p3", TABLEAU)
def test_banker_tableau_all_80_combinations(b, p3):
    assert R.banker_draws_third(b, p3) is expected_banker_draw(b, p3)
    # Through next_action: Player starts with 5 (draws), gets third card p3.
    player = ["2", "3", RANK_FOR_VALUE[p3]]
    banker = banker_two_cards(b)
    g = R.next_action(player, banker)
    if expected_banker_draw(b, p3):
        assert g.action is Action.DEAL_BANKER_3
        assert R.next_action(player, banker + ["4"]).action is Action.HAND_COMPLETE
    else:
        assert g.action is Action.HAND_COMPLETE


def test_guidance_slot_mapping():
    assert Action.DEAL_PLAYER_1.slot == "P1"
    assert Action.DEAL_BANKER_3.slot == "B3"
    assert Action.HAND_COMPLETE.slot is None
    assert "PLAYER" in R.next_action([], []).instruction


# ---------------------------------------------------------------- outcomes
def test_outcomes():
    assert R.outcome(["4", "5"], ["2", "3"]) is Outcome.PLAYER
    assert R.outcome(["2", "3"], ["4", "5"]) is Outcome.BANKER
    assert R.outcome(["2", "5"], ["3", "4"]) is Outcome.TIE


def test_evaluate_pairs_and_naturals():
    res = R.evaluate(["KS", "KH"], ["9D", "9C"])
    assert res.natural and res.player_pair and res.banker_pair
    assert res.outcome is Outcome.BANKER
    assert (res.player_total, res.banker_total) == (0, 8)
    res = R.evaluate(["4S", "4H"], ["2D", "3C"])
    assert res.player_pair and not res.banker_pair  # same rank, different suits


def test_evaluate_rejects_incomplete_or_illegal():
    with pytest.raises(ValueError):
        R.evaluate(["2", "3"], ["A", "2"])  # player must draw
    with pytest.raises(ValueError):
        R.evaluate(["4", "4", "2"], ["2", "3"])  # natural, third card not allowed
    with pytest.raises(ValueError):
        R.evaluate(["2", "4"], ["2", "3"])  # banker must draw

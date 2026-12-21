import pytest

from baccarat_assistant.roadmap import HandRecord, RoadmapTracker
from baccarat_assistant.rules import Outcome as O


def tracker(seq, **flags):
    return RoadmapTracker(HandRecord(i + 1, o) for i, o in enumerate(seq))


def test_bead_plate_column_major():
    seq = [O.PLAYER, O.BANKER, O.TIE, O.PLAYER, O.BANKER, O.TIE, O.PLAYER, O.BANKER]
    cells = tracker(seq).bead_plate()
    coords = [(c.row, c.col) for c in cells]
    assert coords == [(0, 0), (1, 0), (2, 0), (3, 0), (4, 0), (5, 0), (0, 1), (1, 1)]
    assert [c.outcome for c in cells] == seq


def test_bead_plate_flags():
    t = RoadmapTracker([HandRecord(1, O.BANKER, natural=True, banker_pair=True),
                        HandRecord(2, O.PLAYER, player_pair=True)])
    c1, c2 = t.bead_plate()
    assert c1.natural and c1.banker_pair and not c1.player_pair
    assert c2.player_pair and not c2.natural


def test_big_road_streak_columns():
    seq = [O.BANKER, O.BANKER, O.PLAYER, O.PLAYER, O.PLAYER, O.BANKER]
    cells = tracker(seq).big_road()
    assert [(c.row, c.col) for c in cells] == [(0, 0), (1, 0), (0, 1), (1, 1), (2, 1), (0, 2)]


def test_big_road_ties_mark_last_cell():
    seq = [O.PLAYER, O.TIE, O.TIE, O.PLAYER, O.BANKER, O.TIE]
    cells = tracker(seq).big_road()
    assert len(cells) == 3
    assert cells[0].ties == 2 and (cells[0].row, cells[0].col) == (0, 0)
    assert cells[1].ties == 0 and (cells[1].row, cells[1].col) == (1, 0)
    assert cells[2].ties == 1 and (cells[2].row, cells[2].col) == (0, 1)


def test_big_road_leading_ties():
    t = tracker([O.TIE, O.TIE])
    assert t.big_road() == [] and t.leading_ties == 2
    t = tracker([O.TIE, O.BANKER, O.BANKER])
    cells = t.big_road()
    assert cells[0].leading_ties == 1 and cells[1].leading_ties == 0


def test_big_road_dragon_tail():
    cells = tracker([O.BANKER] * 8).big_road()
    coords = [(c.row, c.col) for c in cells]
    assert coords == [(0, 0), (1, 0), (2, 0), (3, 0), (4, 0), (5, 0), (5, 1), (5, 2)]
    assert [c.dragon_tail for c in cells] == [False] * 6 + [True, True]


def test_big_road_new_streak_after_dragon_tail():
    # 8 bankers (tail to col 2), then player: new column starts right of start col 0 -> col 1 row 0
    cells = tracker([O.BANKER] * 8 + [O.PLAYER]).big_road()
    assert (cells[-1].row, cells[-1].col) == (0, 1)


def test_big_road_collision_turns_right():
    # P x8 (tail reaches col 2), B, then P: second P streak goes down col1 to row4, row5 occupied by tail -> turn right
    seq = [O.PLAYER] * 8 + [O.BANKER] + [O.PLAYER] * 6
    cells = tracker(seq).big_road()
    p2 = cells[9:]  # skip the intervening Banker cell
    coords = [(c.row, c.col) for c in p2]
    assert coords[:5] == [(0, 2), (1, 2), (2, 2), (3, 2), (4, 2)]
    assert coords[5] == (4, 3) and p2[5].dragon_tail


def test_stats():
    t = RoadmapTracker([
        HandRecord(1, O.PLAYER, natural=True),
        HandRecord(2, O.BANKER, banker_pair=True),
        HandRecord(3, O.BANKER),
        HandRecord(4, O.TIE),
    ])
    s = t.stats()
    assert (s.total_hands, s.player, s.banker, s.tie) == (4, 1, 2, 1)
    assert (s.player_pct, s.banker_pct, s.tie_pct) == (25.0, 50.0, 25.0)
    assert s.naturals == 1 and s.banker_pairs == 1
    assert "Hands: 4" in t.render_stats_ascii()


def test_empty_stats_and_ascii():
    t = RoadmapTracker()
    assert t.stats().player_pct == 0.0
    text = t.render_ascii()
    assert "Bead Plate" in text and "Big Road" in text


def test_ascii_render_content():
    t = tracker([O.BANKER, O.BANKER, O.TIE, O.PLAYER])
    road = t.render_big_road_ascii()
    assert "B1" in road and "P" in road
    assert t.render_bead_plate_ascii().splitlines()[0].split()[0] == "B"


def test_rebuild_sorts_by_hand_number():
    t = RoadmapTracker([HandRecord(2, O.BANKER), HandRecord(1, O.PLAYER)])
    assert [c.hand_number for c in t.bead_plate()] == [1, 2]

"""Shoe history roadmaps: Bead Plate, Big Road and summary statistics.

The tracker is UI-agnostic: it produces plain data structures (grids of cells)
that any renderer (tkinter canvas, web page, ASCII) can draw.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence

from .rules import Outcome

ROWS = 6


@dataclass(frozen=True)
class HandRecord:
    """Summary of one committed hand, as stored in shoe history."""

    hand_number: int
    outcome: Outcome
    natural: bool = False
    player_pair: bool = False
    banker_pair: bool = False
    player_total: int = 0
    banker_total: int = 0


@dataclass
class BeadCell:
    row: int
    col: int
    hand_number: int
    outcome: Outcome
    natural: bool
    player_pair: bool
    banker_pair: bool


@dataclass
class BigRoadCell:
    row: int
    col: int
    outcome: Outcome  # PLAYER or BANKER (ties are markers, never cells)
    hand_number: int
    ties: int = 0
    natural: bool = False
    player_pair: bool = False
    banker_pair: bool = False
    dragon_tail: bool = False  # True if placed by turning right
    leading_ties: int = 0  # ties before the first decision, shown on first cell


@dataclass
class ShoeStats:
    total_hands: int = 0
    player: int = 0
    banker: int = 0
    tie: int = 0
    naturals: int = 0
    player_pairs: int = 0
    banker_pairs: int = 0

    def _pct(self, n: int) -> float:
        return round(100.0 * n / self.total_hands, 1) if self.total_hands else 0.0

    @property
    def player_pct(self) -> float:
        return self._pct(self.player)

    @property
    def banker_pct(self) -> float:
        return self._pct(self.banker)

    @property
    def tie_pct(self) -> float:
        return self._pct(self.tie)

    def to_dict(self) -> dict:
        return {
            "total_hands": self.total_hands,
            "player": self.player,
            "banker": self.banker,
            "tie": self.tie,
            "player_pct": self.player_pct,
            "banker_pct": self.banker_pct,
            "tie_pct": self.tie_pct,
            "naturals": self.naturals,
            "player_pairs": self.player_pairs,
            "banker_pairs": self.banker_pairs,
        }


class RoadmapTracker:
    """Builds Bead Plate and Big Road layouts from a list of hand records."""

    def __init__(self, hands: Iterable[HandRecord] = ()) -> None:
        self.hands: list[HandRecord] = []
        self.rebuild(hands)

    # ------------------------------------------------------------------ data
    def rebuild(self, hands: Iterable[HandRecord]) -> None:
        self.hands = sorted(hands, key=lambda h: h.hand_number)

    def add(self, record: HandRecord) -> None:
        self.hands.append(record)
        self.hands.sort(key=lambda h: h.hand_number)

    # ------------------------------------------------------------ bead plate
    def bead_plate(self) -> list[BeadCell]:
        """Column-major 6-row grid: hand 1 at (0,0), hand 6 at (5,0), hand 7 at (0,1)."""
        cells = []
        for i, h in enumerate(self.hands):
            cells.append(
                BeadCell(
                    row=i % ROWS,
                    col=i // ROWS,
                    hand_number=h.hand_number,
                    outcome=h.outcome,
                    natural=h.natural,
                    player_pair=h.player_pair,
                    banker_pair=h.banker_pair,
                )
            )
        return cells

    # -------------------------------------------------------------- big road
    def big_road(self) -> list[BigRoadCell]:
        """Standard Big Road layout.

        * Consecutive identical (non-tie) results continue down the column; when
          the next row is occupied or past row 6 the streak turns right (dragon tail).
        * A change of winner starts a new column at row 0, in the first free
          column to the right of where the previous streak began.
        * Ties add a tie marker to the last placed cell; ties before the first
          decision are shown on the first cell as ``leading_ties``.
        """
        grid: dict[tuple[int, int], BigRoadCell] = {}
        cells: list[BigRoadCell] = []
        last: BigRoadCell | None = None
        streak_start_col = 0
        pending_leading_ties = 0
        streak_in_tail = False

        for h in self.hands:
            if h.outcome is Outcome.TIE:
                if last is None:
                    pending_leading_ties += 1
                else:
                    last.ties += 1
                continue

            if last is None:
                cell = BigRoadCell(0, 0, h.outcome, h.hand_number)
                cell.leading_ties = pending_leading_ties
                streak_start_col = 0
                streak_in_tail = False
            elif h.outcome is last.outcome:
                r, c = last.row, last.col
                tail = streak_in_tail
                if not tail and r + 1 < ROWS and (r + 1, c) not in grid:
                    nr, nc = r + 1, c
                else:
                    # Turn right; keep moving right if that cell is taken.
                    nr, nc = r, c + 1
                    while (nr, nc) in grid:
                        nc += 1
                    tail = True
                streak_in_tail = tail
                cell = BigRoadCell(nr, nc, h.outcome, h.hand_number, dragon_tail=tail)
            else:
                nc = streak_start_col + 1
                while (0, nc) in grid:
                    nc += 1
                streak_start_col = nc
                streak_in_tail = False
                cell = BigRoadCell(0, nc, h.outcome, h.hand_number)

            cell.natural = h.natural
            cell.player_pair = h.player_pair
            cell.banker_pair = h.banker_pair
            grid[(cell.row, cell.col)] = cell
            cells.append(cell)
            last = cell
        return cells

    @property
    def leading_ties(self) -> int:
        """Number of ties at the start of the shoe before any decision."""
        n = 0
        for h in self.hands:
            if h.outcome is Outcome.TIE:
                n += 1
            else:
                break
        return n

    # ----------------------------------------------------------------- stats
    def stats(self) -> ShoeStats:
        st = ShoeStats(total_hands=len(self.hands))
        for h in self.hands:
            if h.outcome is Outcome.PLAYER:
                st.player += 1
            elif h.outcome is Outcome.BANKER:
                st.banker += 1
            else:
                st.tie += 1
            st.naturals += int(h.natural)
            st.player_pairs += int(h.player_pair)
            st.banker_pairs += int(h.banker_pair)
        return st

    # ----------------------------------------------------------------- ascii
    @staticmethod
    def _grid_lines(positions: dict[tuple[int, int], str], min_cols: int) -> list[str]:
        max_col = max([c for _, c in positions] + [min_cols - 1])
        lines = []
        for r in range(ROWS):
            row = "".join(f"{positions.get((r, c), '.'):^4}" for c in range(max_col + 1))
            lines.append(row.rstrip())
        return lines

    def render_bead_plate_ascii(self, min_cols: int = 8) -> str:
        pos = {}
        for c in self.bead_plate():
            sym = {Outcome.PLAYER: "P", Outcome.BANKER: "B", Outcome.TIE: "T"}[c.outcome]
            if c.natural:
                sym += "*"
            pos[(c.row, c.col)] = sym
        return "\n".join(self._grid_lines(pos, min_cols))

    def render_big_road_ascii(self, min_cols: int = 12) -> str:
        pos = {}
        for c in self.big_road():
            sym = "P" if c.outcome is Outcome.PLAYER else "B"
            t = c.ties + c.leading_ties
            if t:
                sym += str(t)
            pos[(c.row, c.col)] = sym
        lines = self._grid_lines(pos, min_cols)
        if self.leading_ties and not self.big_road():
            lines.append(f"(leading ties: {self.leading_ties})")
        return "\n".join(lines)

    def render_stats_ascii(self) -> str:
        s = self.stats()
        return (
            f"Hands: {s.total_hands} | Player: {s.player} ({s.player_pct}%) | "
            f"Banker: {s.banker} ({s.banker_pct}%) | Tie: {s.tie} ({s.tie_pct}%) | "
            f"Naturals: {s.naturals} | P-pairs: {s.player_pairs} | B-pairs: {s.banker_pairs}"
        )

    def render_ascii(self) -> str:
        return (
            "Bead Plate (* = natural)\n" + self.render_bead_plate_ascii()
            + "\n\nBig Road (digit = tie count)\n" + self.render_big_road_ascii()
            + "\n\n" + self.render_stats_ascii()
        )

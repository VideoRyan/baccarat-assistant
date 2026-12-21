"""Exact Punto Banco Baccarat rules engine.

Pure Python (no third-party dependencies) with no knowledge of cameras, UI or
logging, so the tableau can be unit tested exhaustively.

Card values
-----------
A = 1, 2-9 = face value, 10/J/Q/K = 0.  A hand total is the sum of its card
values modulo 10.

Dealing order
-------------
Player 1, Banker 1, Player 2, Banker 2, then (if required) Player 3 and/or
Banker 3.

Third-card rules
----------------
* Natural: if either side's first two cards total 8 or 9, both stand.
* Otherwise Player draws on 0-5 and stands on 6-7.
* Banker, if Player stood: draws on 0-5, stands on 6-7.
* Banker, if Player drew a third card of value ``p3``::

      Banker 0-2 : always draws
      Banker 3   : draws unless p3 == 8
      Banker 4   : draws if p3 in 2..7
      Banker 5   : draws if p3 in 4..7
      Banker 6   : draws if p3 in 6..7
      Banker 7   : always stands

* Higher final total wins; equal totals are a Tie.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Iterable, Sequence

VALID_RANKS: tuple[str, ...] = ("A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K")
VALID_SUITS: tuple[str, ...] = ("S", "H", "D", "C")
SUIT_SYMBOLS: dict[str, str] = {"S": "\u2660", "H": "\u2665", "D": "\u2666", "C": "\u2663"}

_RANK_ALIASES = {"1": "A", "T": "10", "ACE": "A", "JACK": "J", "QUEEN": "Q", "KING": "K"}
_SUIT_ALIASES = {
    "SPADE": "S", "SPADES": "S", "\u2660": "S",
    "HEART": "H", "HEARTS": "H", "\u2665": "H",
    "DIAMOND": "D", "DIAMONDS": "D", "\u2666": "D",
    "CLUB": "C", "CLUBS": "C", "\u2663": "C",
}


class Outcome(str, Enum):
    """Result of a completed hand."""

    PLAYER = "PLAYER"
    BANKER = "BANKER"
    TIE = "TIE"


class Action(str, Enum):
    """What the dealer should do next."""

    DEAL_PLAYER_1 = "DEAL_PLAYER_1"
    DEAL_BANKER_1 = "DEAL_BANKER_1"
    DEAL_PLAYER_2 = "DEAL_PLAYER_2"
    DEAL_BANKER_2 = "DEAL_BANKER_2"
    DEAL_PLAYER_3 = "DEAL_PLAYER_3"
    DEAL_BANKER_3 = "DEAL_BANKER_3"
    HAND_COMPLETE = "HAND_COMPLETE"

    @property
    def slot(self) -> str | None:
        """Card slot this action fills (``P1``..``B3``), or ``None`` if complete."""
        return _ACTION_SLOTS.get(self)


_ACTION_SLOTS: dict[Action, str] = {
    Action.DEAL_PLAYER_1: "P1",
    Action.DEAL_BANKER_1: "B1",
    Action.DEAL_PLAYER_2: "P2",
    Action.DEAL_BANKER_2: "B2",
    Action.DEAL_PLAYER_3: "P3",
    Action.DEAL_BANKER_3: "B3",
}

_ACTION_TEXT: dict[Action, str] = {
    Action.DEAL_PLAYER_1: "Deal first card to PLAYER",
    Action.DEAL_BANKER_1: "Deal first card to BANKER",
    Action.DEAL_PLAYER_2: "Deal second card to PLAYER",
    Action.DEAL_BANKER_2: "Deal second card to BANKER",
    Action.DEAL_PLAYER_3: "Deal THIRD card to PLAYER",
    Action.DEAL_BANKER_3: "Deal THIRD card to BANKER",
    Action.HAND_COMPLETE: "Hand complete - settle bets",
}


def normalize_rank(rank: str) -> str:
    """Return a canonical rank (``A``, ``2``..``10``, ``J``, ``Q``, ``K``)."""
    r = str(rank).strip().upper()
    r = _RANK_ALIASES.get(r, r)
    if r not in VALID_RANKS:
        raise ValueError(f"Invalid card rank: {rank!r} (expected one of {', '.join(VALID_RANKS)})")
    return r


def normalize_suit(suit: str | None) -> str | None:
    """Return a canonical suit letter (``S``, ``H``, ``D``, ``C``) or ``None``."""
    if suit is None or str(suit).strip() == "":
        return None
    s = str(suit).strip().upper()
    s = _SUIT_ALIASES.get(s, s)
    if s not in VALID_SUITS:
        raise ValueError(f"Invalid suit: {suit!r} (expected S, H, D or C)")
    return s


@dataclass
class Card:
    """A playing card as recognised (or entered) for a hand.

    Attributes:
        rank: ``A``, ``2``..``10``, ``J``, ``Q`` or ``K`` (case-insensitive).
        suit: optional ``S``, ``H``, ``D`` or ``C``.
        confidence: recognition confidence in ``[0.0, 1.0]`` (1.0 for manual entry).
        overridden: ``True`` if the dealer manually corrected this card.
    """

    rank: str
    suit: str | None = None
    confidence: float = 1.0
    overridden: bool = False

    def __post_init__(self) -> None:
        self.rank = normalize_rank(self.rank)
        self.suit = normalize_suit(self.suit)
        self.confidence = float(self.confidence)
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"confidence must be between 0 and 1, got {self.confidence}")

    @property
    def value(self) -> int:
        """Baccarat point value: A=1, 2-9 face value, 10/J/Q/K=0."""
        if self.rank == "A":
            return 1
        if self.rank in ("10", "J", "Q", "K"):
            return 0
        return int(self.rank)

    @property
    def code(self) -> str:
        """Short code such as ``AS``, ``10H`` or ``9`` (rank only)."""
        return f"{self.rank}{self.suit or ''}"

    def __str__(self) -> str:  # pragma: no cover - display helper
        return f"{self.rank}{SUIT_SYMBOLS[self.suit]}" if self.suit else self.rank

    @classmethod
    def parse(cls, text: "str | Card", confidence: float = 1.0) -> "Card":
        """Parse codes like ``AS``, ``kh``, ``7D``, ``10C``, ``10``, ``T``, ``9``.

        The suit is optional. ``1`` is accepted for Ace and ``T`` for ten.
        A :class:`Card` is returned unchanged.
        """
        if isinstance(text, Card):
            return text
        t = str(text).strip().upper().replace(" ", "")
        if not t:
            raise ValueError("Empty card code")
        if t in ("10", "T"):
            return cls("10", None, confidence)
        if t.startswith("10") and len(t) == 3:
            return cls("10", t[2:], confidence)
        if len(t) == 1:
            return cls(t, None, confidence)
        if len(t) == 2:
            return cls(t[0], t[1], confidence)
        raise ValueError(f"Cannot parse card code: {text!r}")

    def to_dict(self) -> dict:
        return {
            "rank": self.rank,
            "suit": self.suit,
            "confidence": round(self.confidence, 4),
            "overridden": self.overridden,
        }


def _coerce_all(cards: Iterable[Card | str]) -> list[Card]:
    return [Card.parse(c) for c in cards]


def hand_total(cards: Iterable[Card | str]) -> int:
    """Return the Baccarat total of ``cards`` (sum of values mod 10)."""
    return sum(c.value for c in _coerce_all(cards)) % 10


@dataclass(frozen=True)
class Guidance:
    """Dealer guidance returned by :meth:`BaccaratRules.next_action`."""

    action: Action
    instruction: str
    player_total: int | None = None
    banker_total: int | None = None

    @property
    def slot(self) -> str | None:
        return self.action.slot

    @property
    def complete(self) -> bool:
        return self.action is Action.HAND_COMPLETE

    def __str__(self) -> str:  # pragma: no cover - display helper
        return self.instruction


@dataclass(frozen=True)
class HandResult:
    """Outcome of a completed hand."""

    outcome: Outcome
    player_total: int
    banker_total: int
    natural: bool
    player_pair: bool
    banker_pair: bool
    player_cards: tuple[Card, ...]
    banker_cards: tuple[Card, ...]


class BaccaratRules:
    """Stateless implementation of the standard Punto Banco tableau.

    Every method is a ``staticmethod`` so the class works without instantiation;
    an instance is convenient to inject as a dependency.
    """

    @staticmethod
    def hand_total(cards: Iterable[Card | str]) -> int:
        return hand_total(cards)

    # ------------------------------------------------------------- third cards
    @staticmethod
    def is_natural(player_cards: Sequence[Card], banker_cards: Sequence[Card]) -> bool:
        """True if either side's first two cards total 8 or 9."""
        if len(player_cards) < 2 or len(banker_cards) < 2:
            return False
        return hand_total(player_cards[:2]) >= 8 or hand_total(banker_cards[:2]) >= 8

    @staticmethod
    def player_draws_third(player_two_total: int) -> bool:
        """Player draws on 0-5, stands on 6-7 (naturals are handled separately)."""
        return player_two_total <= 5

    @staticmethod
    def banker_draws_third(banker_two_total: int, player_third_value: int | None) -> bool:
        """Banker third-card decision.

        Args:
            banker_two_total: Banker's total after two cards (0-7; 8/9 are naturals).
            player_third_value: value of the Player's third card, or ``None`` if
                the Player stood.
        """
        b = banker_two_total
        if not 0 <= b <= 9:
            raise ValueError(f"banker total out of range: {b}")
        if b >= 8:
            return False
        if player_third_value is None:
            # Player stood: Banker draws 0-5, stands 6-7.
            return b <= 5
        p3 = player_third_value
        if not 0 <= p3 <= 9:
            raise ValueError(f"player third card value out of range: {p3}")
        if b <= 2:
            return True
        if b == 3:
            return p3 != 8
        if b == 4:
            return 2 <= p3 <= 7
        if b == 5:
            return 4 <= p3 <= 7
        if b == 6:
            return p3 in (6, 7)
        return False  # b == 7

    @staticmethod
    def third_card_requirements(
        player_cards: Sequence[Card], banker_cards: Sequence[Card]
    ) -> tuple[bool, bool]:
        """Return ``(player_gets_third, banker_gets_third)`` for a hand.

        Needs at least two cards per side.  If the Player must draw but its third
        card is not known yet, ``banker_gets_third`` is ``False`` (undecided).
        """
        if len(player_cards) < 2 or len(banker_cards) < 2:
            raise ValueError("Need two cards for each side")
        p2 = hand_total(player_cards[:2])
        b2 = hand_total(banker_cards[:2])
        if p2 >= 8 or b2 >= 8:
            return False, False
        if p2 <= 5:
            if len(player_cards) < 3:
                return True, False
            return True, BaccaratRules.banker_draws_third(b2, player_cards[2].value)
        return False, BaccaratRules.banker_draws_third(b2, None)

    # ---------------------------------------------------------------- guidance
    @staticmethod
    def next_action(player_cards: Sequence[Card | str], banker_cards: Sequence[Card | str]) -> Guidance:
        """Return the next dealer action given the cards dealt so far.

        Cards are assumed to be dealt in standard order (P1, B1, P2, B2, P3, B3)
        and third cards only present when the tableau requires them.
        """
        p = _coerce_all(player_cards)
        b = _coerce_all(banker_cards)

        def guide(action: Action, note: str = "") -> Guidance:
            text = _ACTION_TEXT[action] + (f" - {note}" if note else "")
            return Guidance(action, text, hand_total(p) if p else None, hand_total(b) if b else None)

        # Initial four cards, in dealing order.
        if len(p) == 0:
            return guide(Action.DEAL_PLAYER_1)
        if len(b) == 0:
            return guide(Action.DEAL_BANKER_1)
        if len(p) == 1:
            return guide(Action.DEAL_PLAYER_2)
        if len(b) == 1:
            return guide(Action.DEAL_BANKER_2)

        p2 = hand_total(p[:2])
        b2 = hand_total(b[:2])

        if p2 >= 8 or b2 >= 8:
            who = "Player and Banker" if (p2 >= 8 and b2 >= 8) else ("Player" if p2 >= 8 else "Banker")
            return guide(Action.HAND_COMPLETE, f"natural {who} ({p2} vs {b2})")

        if p2 <= 5:
            if len(p) < 3:
                return guide(Action.DEAL_PLAYER_3, f"Player {p2} draws")
            if BaccaratRules.banker_draws_third(b2, p[2].value) and len(b) < 3:
                return guide(Action.DEAL_BANKER_3, f"Banker {b2} draws (Player 3rd card = {p[2].value})")
            return guide(Action.HAND_COMPLETE, f"Player {hand_total(p)} vs Banker {hand_total(b)}")

        # Player stood on 6-7.
        if b2 <= 5 and len(b) < 3:
            return guide(Action.DEAL_BANKER_3, f"Player stands on {p2}; Banker {b2} draws")
        return guide(Action.HAND_COMPLETE, f"Player {hand_total(p)} vs Banker {hand_total(b)}")

    # ----------------------------------------------------------------- outcome
    @staticmethod
    def outcome(player_cards: Sequence[Card | str], banker_cards: Sequence[Card | str]) -> Outcome:
        pt, bt = hand_total(player_cards), hand_total(banker_cards)
        if pt > bt:
            return Outcome.PLAYER
        if bt > pt:
            return Outcome.BANKER
        return Outcome.TIE

    @staticmethod
    def is_pair(two_cards: Sequence[Card]) -> bool:
        """True if the first two cards share a rank (e.g. both Kings)."""
        return len(two_cards) >= 2 and two_cards[0].rank == two_cards[1].rank

    @staticmethod
    def evaluate(player_cards: Sequence[Card | str], banker_cards: Sequence[Card | str]) -> HandResult:
        """Evaluate a completed hand.

        Raises:
            ValueError: if the hand is incomplete or contains third cards the
                tableau does not allow (or is missing required ones).
        """
        p = _coerce_all(player_cards)
        b = _coerce_all(banker_cards)
        guide = BaccaratRules.next_action(p, b)
        if not guide.complete:
            raise ValueError(f"Hand is not complete: {guide.instruction}")
        if len(p) > 3 or len(b) > 3:
            raise ValueError("Too many cards in hand")
        need_p3, need_b3 = BaccaratRules.third_card_requirements(p, b)
        if (len(p) == 3) != need_p3:
            raise ValueError("Player third card " + ("missing" if need_p3 else "not allowed"))
        if (len(b) == 3) != need_b3:
            raise ValueError("Banker third card " + ("missing" if need_b3 else "not allowed"))
        return HandResult(
            outcome=BaccaratRules.outcome(p, b),
            player_total=hand_total(p),
            banker_total=hand_total(b),
            natural=BaccaratRules.is_natural(p, b),
            player_pair=BaccaratRules.is_pair(p[:2]),
            banker_pair=BaccaratRules.is_pair(b[:2]),
            player_cards=tuple(p),
            banker_cards=tuple(b),
        )

"""Hand flow state machine, dealer overrides and shoe management.

Cards live in six named slots following the dealing order::

    P1 -> B1 -> P2 -> B2 -> (P3) -> (B3)

After every change the machine recomputes, from the Punto Banco tableau, which
third-card slots are *required*.  Slots that are not required are *inactive*:
they are ignored for guidance and evaluation and are cleared if an override of
an earlier card makes them unnecessary.  If an override makes a third card
necessary that was not dealt, the machine asks for it.

A hand is *complete* when every required slot is filled.  Completed hands are
committed automatically to the shoe history (and logged).  Overriding a card of
an already committed hand re-evaluates it; if the hand becomes incomplete it is
withdrawn from history until the missing card is dealt.
"""

from __future__ import annotations

import copy
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable, Iterable

from .logger import ShoeLogger
from .rules import Action, BaccaratRules, Card, Guidance, HandResult, Outcome, hand_total
from .roadmap import HandRecord, RoadmapTracker

SLOTS: tuple[str, ...] = ("P1", "B1", "P2", "B2", "P3", "B3")
INITIAL_SLOTS: tuple[str, ...] = ("P1", "B1", "P2", "B2")

_SLOT_ACTIONS = {
    "P1": Action.DEAL_PLAYER_1,
    "B1": Action.DEAL_BANKER_1,
    "P2": Action.DEAL_PLAYER_2,
    "B2": Action.DEAL_BANKER_2,
    "P3": Action.DEAL_PLAYER_3,
    "B3": Action.DEAL_BANKER_3,
}
_SLOT_NAMES = {
    "P1": "Player card 1", "B1": "Banker card 1", "P2": "Player card 2",
    "B2": "Banker card 2", "P3": "Player card 3", "B3": "Banker card 3",
}


def normalize_slot(slot: str) -> str:
    s = str(slot).strip().upper()
    aliases = {"PLAYER1": "P1", "PLAYER2": "P2", "PLAYER3": "P3",
               "BANKER1": "B1", "BANKER2": "B2", "BANKER3": "B3"}
    s = aliases.get(s, s)
    if s not in SLOTS:
        raise ValueError(f"Unknown slot {slot!r}; expected one of {', '.join(SLOTS)}")
    return s


@dataclass
class OverrideRecord:
    """Audit entry for one dealer override."""

    timestamp: str
    hand_number: int
    slot: str
    old_card: str | None
    new_card: str | None
    after_commit: bool
    note: str = ""

    def to_dict(self) -> dict:
        return {
            "timestamp": self.timestamp,
            "hand_number": self.hand_number,
            "slot": self.slot,
            "old_card": self.old_card,
            "new_card": self.new_card,
            "after_commit": self.after_commit,
            "note": self.note,
        }


@dataclass
class Hand:
    """Mutable state of a single hand."""

    number: int
    slots: dict[str, Card | None] = field(default_factory=lambda: {s: None for s in SLOTS})
    overrides: list[OverrideRecord] = field(default_factory=list)
    committed: bool = False
    revision: int = 0
    invalidated: list[str] = field(default_factory=list)  # slots cleared by re-evaluation


@dataclass
class HandStatus:
    """Snapshot returned after each state change, for UI/CLI consumption."""

    hand_number: int
    guidance: Guidance
    slots: dict[str, Card | None]
    active_slots: tuple[str, ...]
    player_total: int
    banker_total: int
    complete: bool
    committed: bool
    warnings: list[str] = field(default_factory=list)
    messages: list[str] = field(default_factory=list)
    result: HandResult | None = None
    affected_hand: int | None = None
    affected_result: HandResult | None = None


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


class HandStateMachine:
    """Tracks the flow of one hand at a time across a shoe."""

    def __init__(
        self,
        confidence_threshold: float = 0.75,
        logger: ShoeLogger | None = None,
        shoe_id: str | None = None,
        roadmap: RoadmapTracker | None = None,
        on_history_change: Callable[["HandStateMachine"], None] | None = None,
        auto_next_hand: bool = False,
    ) -> None:
        self.confidence_threshold = confidence_threshold
        self.logger = logger
        self.roadmap = roadmap if roadmap is not None else RoadmapTracker()
        self.on_history_change = on_history_change
        #: If True, a freshly committed hand immediately rolls over to the next hand
        #: (handy for live play; the finished hand stays in ``last_completed``).
        self.auto_next_hand = auto_next_hand
        self.last_completed: Hand | None = None
        self.shoe_id = shoe_id or self._new_shoe_id()
        self.history: list[HandRecord] = []
        self.committed_hands: dict[int, Hand] = {}
        self.hand = Hand(number=1)
        self.last_completed = None
        self._rebuild_roadmap()

    # ------------------------------------------------------------- shoe level
    @staticmethod
    def _new_shoe_id() -> str:
        return datetime.now().strftime("shoe-%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4]

    def new_shoe(self, shoe_id: str | None = None) -> str:
        """Start a fresh shoe: clears history, roadmap and the current hand."""
        self.shoe_id = shoe_id or self._new_shoe_id()
        self.history.clear()
        self.committed_hands.clear()
        self.hand = Hand(number=1)
        self._rebuild_roadmap()
        self._notify()
        return self.shoe_id

    def new_hand(self) -> HandStatus:
        """Move on to the next hand. The current hand must be committed."""
        if not self.hand.committed:
            if any(self.hand.slots.values()):
                raise RuntimeError("Current hand is not finished; finish it or override/clear it first")
            return self.status()
        self.hand = Hand(number=self.hand.number + 1)
        return self.status()

    # ------------------------------------------------------------- inspection
    def _required(self, hand: Hand) -> dict[str, bool]:
        """Which slots are required given the cards currently in the hand."""
        req = {s: True for s in INITIAL_SLOTS}
        req["P3"] = req["B3"] = False
        s = hand.slots
        if all(s[k] is not None for k in INITIAL_SLOTS):
            p = [s["P1"], s["P2"]] + ([s["P3"]] if s["P3"] is not None else [])
            b = [s["B1"], s["B2"]]
            req["P3"], req["B3"] = BaccaratRules.third_card_requirements(p, b)  # type: ignore[arg-type]
        return req

    def active_slots(self, hand: Hand | None = None) -> tuple[str, ...]:
        req = self._required(hand or self.hand)
        return tuple(s for s in SLOTS if req[s])

    def _cards(self, hand: Hand, side: str) -> list[Card]:
        req = self._required(hand)
        out = []
        for s in SLOTS:
            if s[0] == side and req[s] and hand.slots[s] is not None:
                out.append(hand.slots[s])  # type: ignore[arg-type]
        return out

    def player_cards(self, hand: Hand | None = None) -> list[Card]:
        return self._cards(hand or self.hand, "P")

    def banker_cards(self, hand: Hand | None = None) -> list[Card]:
        return self._cards(hand or self.hand, "B")

    def next_slot(self, hand: Hand | None = None) -> str | None:
        """Next slot in dealing order that is required but empty."""
        hand = hand or self.hand
        req = self._required(hand)
        for s in SLOTS:
            if req[s] and hand.slots[s] is None:
                return s
        return None

    def is_complete(self, hand: Hand | None = None) -> bool:
        return self.next_slot(hand or self.hand) is None

    def guidance(self) -> Guidance:
        slot = self.next_slot()
        p, b = self.player_cards(), self.banker_cards()
        if slot is None:
            return BaccaratRules.next_action(p, b)
        action = _SLOT_ACTIONS[slot]
        note = ""
        if slot in ("P3", "B3"):
            note = f"Player {hand_total(p[:2])} / Banker {hand_total(b[:2])}"
        text = f"Deal {_SLOT_NAMES[slot]}" + (f" ({note})" if note else "")
        return Guidance(action, text, hand_total(p) if p else None, hand_total(b) if b else None)

    def warnings(self, hand: Hand | None = None) -> list[str]:
        hand = hand or self.hand
        req = self._required(hand)
        out = []
        for s in SLOTS:
            c = hand.slots[s]
            if req[s] and c is not None and c.confidence < self.confidence_threshold:
                out.append(
                    f"Low confidence on {s} ({_SLOT_NAMES[s]}): {c.code} "
                    f"at {c.confidence:.2f} < {self.confidence_threshold:.2f} - please verify"
                )
        return out

    def result(self, hand: Hand | None = None) -> HandResult | None:
        hand = hand or self.hand
        if not self.is_complete(hand):
            return None
        return BaccaratRules.evaluate(self.player_cards(hand), self.banker_cards(hand))

    def status(self, messages: Iterable[str] = ()) -> HandStatus:
        h = self.hand
        p, b = self.player_cards(), self.banker_cards()
        return HandStatus(
            hand_number=h.number,
            guidance=self.guidance(),
            slots=dict(h.slots),
            active_slots=self.active_slots(),
            player_total=hand_total(p),
            banker_total=hand_total(b),
            complete=self.is_complete(),
            committed=h.committed,
            warnings=self.warnings(),
            messages=list(messages),
            result=self.result(),
        )

    # ------------------------------------------------------------ transitions
    def deal(self, card: Card | str, confidence: float | None = None, slot: str | None = None) -> HandStatus:
        """Place a card into the next required slot (or a specific empty slot).

        A completed hand is committed automatically.
        """
        if self.hand.committed:
            raise RuntimeError("Hand already complete; call new_hand() first")
        c = Card.parse(card)
        if isinstance(card, Card):
            c = copy.copy(card)
        if confidence is not None:
            c.confidence = float(confidence)
        expected = self.next_slot()
        target = normalize_slot(slot) if slot else expected
        if target is None:
            raise RuntimeError("No slot available")
        if self.hand.slots[target] is not None:
            raise ValueError(f"Slot {target} already has {self.hand.slots[target].code}; use override")
        if target != expected:
            raise ValueError(f"Next card must go to {expected}, not {target}")
        self.hand.slots[target] = c
        msgs = [f"{target} <- {c.code}"]
        msgs += self._auto_commit_if_complete()
        return self.status(msgs)

    def deal_detected(self, detections: dict[str, tuple[Card | str, float]]) -> HandStatus:
        """Convenience for fixed-ROI vision: feed ``{slot: (card, confidence)}`` in order."""
        status = self.status()
        for s in SLOTS:
            nxt = self.next_slot()
            if nxt is None:
                break
            if nxt in detections and not self.hand.committed:
                card, conf = detections[nxt]
                status = self.deal(card, conf)
        return status

    def override(self, slot: str, card: Card | str | None, hand_number: int | None = None) -> HandStatus:
        """Dealer override of any card slot.

        Args:
            slot: ``P1``..``B3``.
            card: new card (code or :class:`Card`), or ``None`` to clear the slot.
            hand_number: target a previously committed hand (defaults to the
                current hand).

        Overriding recalculates third-card requirements: third cards that are no
        longer allowed are removed, and newly required third cards are requested.
        """
        slot = normalize_slot(slot)
        target = self.hand
        if hand_number is not None and hand_number != self.hand.number:
            if hand_number not in self.committed_hands:
                raise ValueError(f"No committed hand #{hand_number}")
            target = self.committed_hands[hand_number]

        was_committed = target.committed
        old = target.slots[slot]

        if card is None:
            new_card = None
        else:
            new_card = copy.copy(card) if isinstance(card, Card) else Card.parse(card)
            new_card.overridden = True
            new_card.confidence = 1.0

        if new_card is not None and old is None and not was_committed:
            # Filling an empty slot: only allowed for the next expected slot or a
            # required slot; otherwise the dealer is entering cards out of order.
            req = self._required(target)
            if not req[slot] and slot not in ("P3", "B3"):
                raise ValueError(f"Slot {slot} is not active")

        before_active = set(self.active_slots(target))
        target.slots[slot] = new_card
        msgs = self._reconcile(target, before_active)

        rec = OverrideRecord(
            timestamp=_now(),
            hand_number=target.number,
            slot=slot,
            old_card=old.code if old else None,
            new_card=new_card.code if new_card else None,
            after_commit=was_committed,
            note="; ".join(msgs),
        )
        target.overrides.append(rec)
        msgs.insert(0, f"Override {slot}: {rec.old_card or '-'} -> {rec.new_card or '-'} (hand #{target.number})")

        complete = self.is_complete(target)
        if was_committed and not complete:
            # Hand no longer finished: withdraw it from history until fixed.
            target.committed = False
            self._remove_from_history(target.number)
            msgs.append(f"Hand #{target.number} withdrawn from history until missing card is dealt")
            if target is not self.hand:
                # Re-open that hand as current only if current is untouched.
                if not any(self.hand.slots.values()) and not self.hand.committed:
                    self.hand = target
                    msgs.append(f"Hand #{target.number} is now the current hand")
        elif was_committed and complete:
            target.revision += 1
            self._update_history(target)
            self._log(target, "correction")
            msgs.append(f"Hand #{target.number} re-evaluated and logged as correction")
        elif not was_committed and complete and target is not self.hand:
            # A previously withdrawn hand became complete again (e.g. the card that
            # made a third card necessary was corrected back).
            target.revision += 1
            target.committed = True
            self._update_history(target, insert_if_missing=True)
            self.history.sort(key=lambda r: r.hand_number)
            self._log(target, "correction")
            msgs.append(f"Hand #{target.number} complete again and restored to history")
        elif not was_committed and complete and target is self.hand:
            msgs += self._auto_commit_if_complete()

        self._rebuild_roadmap()
        self._notify()

        st = self.status(msgs)
        if target is not self.hand:
            st.affected_hand = target.number
            st.affected_result = self.result(target)
        return st

    def _reconcile(self, hand: Hand, before_active: set[str]) -> list[str]:
        """Clear third-card slots that the tableau no longer allows."""
        msgs: list[str] = []
        s = hand.slots
        # If any of the initial four is missing, third cards cannot be valid.
        if not all(s[k] is not None for k in INITIAL_SLOTS):
            for t in ("P3", "B3"):
                if s[t] is not None:
                    msgs.append(f"{t} ({s[t].code}) removed: initial cards incomplete")
                    s[t] = None
            return msgs
        # Iterate: removing P3 can change the banker requirement only via P3 presence,
        # so evaluate P3 first then B3.
        req = self._required(hand)
        if not req["P3"] and s["P3"] is not None:
            msgs.append(f"P3 ({s['P3'].code}) no longer valid under tableau - removed")
            s["P3"] = None
        req = self._required(hand)
        if not req["B3"] and s["B3"] is not None:
            # If Player must draw and P3 is missing, banker decision is pending: keep B3 only
            # if it could still be valid; simplest is to remove and re-ask if needed.
            msgs.append(f"B3 ({s['B3'].code}) no longer valid under tableau - removed")
            s["B3"] = None
        after_active = set(self.active_slots(hand))
        for t in sorted(after_active - before_active):
            if s[t] is None:
                msgs.append(f"{t} is now required")
        for t in sorted(before_active - after_active):
            msgs.append(f"{t} is no longer required")
        return msgs

    # ------------------------------------------------------------- committing
    def _auto_commit_if_complete(self) -> list[str]:
        if self.hand.committed or not self.is_complete():
            return []
        h = self.hand
        res = self.result()
        assert res is not None
        if h.number in self.committed_hands:
            # Re-completing a withdrawn hand.
            h.revision += 1
            h.committed = True
            self.committed_hands[h.number] = h
            self._update_history(h, insert_if_missing=True)
            self._log(h, "correction")
            kind = "correction"
        else:
            h.committed = True
            self.committed_hands[h.number] = h
            self.history.append(self._record(h, res))
            self._log(h, "hand")
            kind = "logged"
        self.history.sort(key=lambda r: r.hand_number)
        self.last_completed = h
        self._rebuild_roadmap()
        self._notify()
        if self.auto_next_hand:
            self.hand = Hand(number=h.number + 1)
        return [
            f"Hand #{h.number} complete: Player {res.player_total} vs Banker {res.banker_total} "
            f"-> {res.outcome.value}{' (natural)' if res.natural else ''} [{kind}]"
        ]

    def _record(self, h: Hand, res: HandResult) -> HandRecord:
        return HandRecord(
            hand_number=h.number,
            outcome=res.outcome,
            natural=res.natural,
            player_pair=res.player_pair,
            banker_pair=res.banker_pair,
            player_total=res.player_total,
            banker_total=res.banker_total,
        )

    def _update_history(self, h: Hand, insert_if_missing: bool = False) -> None:
        res = self.result(h)
        if res is None:
            return
        rec = self._record(h, res)
        for i, r in enumerate(self.history):
            if r.hand_number == h.number:
                self.history[i] = rec
                return
        if insert_if_missing:
            self.history.append(rec)

    def _remove_from_history(self, number: int) -> None:
        self.history = [r for r in self.history if r.hand_number != number]

    def _rebuild_roadmap(self) -> None:
        self.roadmap.rebuild(self.history)

    def _notify(self) -> None:
        if self.on_history_change:
            self.on_history_change(self)

    def _log(self, h: Hand, record_type: str) -> None:
        if not self.logger:
            return
        res = self.result(h)
        if res is None:
            return
        req = self._required(h)
        confs = {s: round(h.slots[s].confidence, 4) for s in SLOTS if req[s] and h.slots[s] is not None}  # type: ignore[union-attr]
        record = {
            "timestamp": _now(),
            "record_type": record_type,
            "revision": h.revision,
            "shoe_id": self.shoe_id,
            "hand_number": h.number,
            "player_cards": [c.code for c in self.player_cards(h)],
            "banker_cards": [c.code for c in self.banker_cards(h)],
            "player_total": res.player_total,
            "banker_total": res.banker_total,
            "outcome": res.outcome.value,
            "natural": res.natural,
            "player_pair": res.player_pair,
            "banker_pair": res.banker_pair,
            "confidences": confs,
            "min_confidence": min(confs.values()) if confs else None,
            "overrides": [o.to_dict() for o in h.overrides],
            "slots": {s: (h.slots[s].to_dict() if h.slots[s] is not None and req[s] else None) for s in SLOTS},
        }
        self.logger.log_hand(record)


#: Alias matching the plan's naming.
ShoeManager = HandStateMachine

"""Interactive command-line dealer tester (manual card input).

Run::

    python -m baccarat_assistant.cli            # interactive
    python -m baccarat_assistant.cli --demo     # scripted sample shoe

Cards: ``AS``, ``KH``, ``7D``, ``10C`` or rank only ``9`` / ``10``.
Commands: ``override <slot> <card>``, ``roadmap``, ``stats``, ``newshoe``,
``newhand``, ``log``, ``history``, ``help``, ``quit``.
"""

from __future__ import annotations

import argparse
import re
import shlex
import sys
from pathlib import Path

from .logger import ShoeLogger
from .rules import Card
from .state_machine import SLOTS, HandStateMachine, HandStatus, normalize_slot

HELP = """
Enter cards in the prompted order, e.g.  AS  KH  7D  10C  or rank-only  9
Commands:
  override <slot> <card> [#hand]   correct a card, e.g. override P1 8H
                                   add #N to correct a previous hand, e.g. override B2 4S #2
  roadmap                          show Bead Plate + Big Road (ASCII)
  stats                            shoe statistics
  history                          list completed hands
  newhand                          start next hand (after a completed one)
  newshoe                          start a new shoe
  log                              show log file locations
  display                          try to open the tkinter history window
  help                             this text
  quit / exit                      leave
"""


def format_status(st: HandStatus) -> str:
    def cell(slot: str) -> str:
        c = st.slots.get(slot)
        if slot not in st.active_slots:
            return f"{slot}:{'--' if c is None else '(' + c.code + ')'}"
        if c is None:
            return f"{slot}:__"
        flag = "*" if c.overridden else ""
        low = "?" if any(w.startswith(f"Low confidence on {slot} ") for w in st.warnings) else ""
        return f"{slot}:{c.code}{flag}{low}"

    lines = [
        f"--- Hand #{st.hand_number} ---",
        "  Player: " + "  ".join(cell(s) for s in ("P1", "P2", "P3")) + f"   = {st.player_total}",
        "  Banker: " + "  ".join(cell(s) for s in ("B1", "B2", "B3")) + f"   = {st.banker_total}",
    ]
    for m in st.messages:
        lines.append(f"  > {m}")
    for w in st.warnings:
        lines.append(f"  ! {w}")
    if st.affected_hand is not None:
        ar = st.affected_result
        if ar:
            lines.append(f"  Hand #{st.affected_hand} now: {ar.outcome.value}  (Player {ar.player_total} - "
                         f"Banker {ar.banker_total})" + ("  NATURAL" if ar.natural else ""))
        else:
            lines.append(f"  Hand #{st.affected_hand} is incomplete (withdrawn from history) - "
                         "finish the current hand, then correct it, or start a new shoe")
    if st.complete:
        r = st.result
        if r:
            lines.append(
                f"  RESULT: {r.outcome.value}  (Player {r.player_total} - Banker {r.banker_total})"
                + ("  NATURAL" if r.natural else "")
                + ("  Player pair" if r.player_pair else "")
                + ("  Banker pair" if r.banker_pair else "")
            )
        lines.append("  Next: type 'newhand' for the next hand, or override <slot> <card> to correct")
    else:
        lines.append(f"  NEXT: {st.guidance.instruction}")
    return "\n".join(lines)


class DealerCLI:
    def __init__(self, log_dir: str | Path = "logs", confidence_threshold: float = 0.75,
                 out=None) -> None:
        self.logger = ShoeLogger(log_dir)
        self.machine = HandStateMachine(confidence_threshold=confidence_threshold, logger=self.logger)
        self.out = out or sys.stdout
        self.display = None

    def print(self, text: str = "") -> None:
        print(text, file=self.out)

    # -------------------------------------------------------------- commands
    def handle(self, line: str) -> bool:
        """Process one input line. Returns False to quit."""
        line = line.strip()
        # Allow trailing comments ("9C  # note") but keep "#5" hand selectors.
        line = re.sub(r"(^|\s)#(?!\d).*$", "", line).strip()
        if not line:
            return True
        try:
            parts = shlex.split(line)
        except ValueError:
            parts = line.split()
        cmd = parts[0].lower()
        m = self.machine
        try:
            if cmd in ("quit", "exit", "q"):
                return False
            if cmd in ("help", "?", "h"):
                self.print(HELP)
            elif cmd == "roadmap":
                self.print(m.roadmap.render_ascii())
            elif cmd == "stats":
                self.print(m.roadmap.render_stats_ascii())
            elif cmd == "history":
                if not m.history:
                    self.print("  (no completed hands)")
                for r in m.history:
                    self.print(f"  #{r.hand_number}: {r.outcome.value} P{r.player_total}-B{r.banker_total}"
                               + (" natural" if r.natural else ""))
            elif cmd == "newshoe":
                self.print(f"  New shoe: {m.new_shoe()}")
                self.print(format_status(m.status()))
            elif cmd == "newhand":
                self.print(format_status(m.new_hand()))
            elif cmd == "log":
                self.print(f"  CSV:   {self.logger.csv_path(m.shoe_id).resolve()}")
                self.print(f"  JSONL: {self.logger.jsonl_path(m.shoe_id).resolve()}")
                for rec in self.logger.read_jsonl(m.shoe_id):
                    self.print(f"   #{rec['hand_number']} {rec['record_type']} rev{rec['revision']}: "
                               f"P[{' '.join(rec['player_cards'])}] B[{' '.join(rec['banker_cards'])}] "
                               f"-> {rec['outcome']}")
            elif cmd == "display":
                self._open_display()
            elif cmd == "override":
                self._override(parts[1:])
            else:
                # One or more card codes.
                for token in parts:
                    self._deal(token)
        except (ValueError, RuntimeError) as exc:
            self.print(f"  Error: {exc}")
        self._refresh_display()
        return True

    def _deal(self, token: str) -> None:
        m = self.machine
        if m.hand.committed:
            m.new_hand()
        card = Card.parse(token)  # raises ValueError on bad input
        st = m.deal(card)
        self.print(format_status(st))

    def _override(self, args: list[str]) -> None:
        if len(args) < 2:
            raise ValueError("Usage: override <slot> <card|clear> [#hand]")
        slot = normalize_slot(args[0])
        hand_no = None
        rest = args[2:]
        for a in rest:
            if a.startswith("#"):
                hand_no = int(a[1:])
        card = None if args[1].lower() in ("clear", "none", "-") else Card.parse(args[1])
        st = self.machine.override(slot, card, hand_number=hand_no)
        self.print(format_status(st))

    def _open_display(self) -> None:
        try:
            from .history_display import HistoryDisplay
            self.display = HistoryDisplay(self.machine.roadmap)
            self.display.pump()
            self.print("  History window opened.")
        except Exception as exc:
            self.display = None
            self.print(f"  Display unavailable: {exc}")

    def _refresh_display(self) -> None:
        if self.display is None:
            return
        try:
            last = self.machine.last_completed
            text = None
            if last is not None:
                res = self.machine.result(last)
                if res:
                    text = f"Hand #{last.number}: {res.outcome.value}  P{res.player_total} - B{res.banker_total}"
            self.display.update(self.machine.roadmap, text)
            self.display.pump()
        except Exception:
            self.display = None

    # ------------------------------------------------------------ interactive
    def run(self) -> None:
        self.print("Baccarat Dealer Assistant - CLI tester. Type 'help' for commands.")
        self.print(f"Shoe: {self.machine.shoe_id}")
        self.print(format_status(self.machine.status()))
        while True:
            m = self.machine
            if m.hand.committed:
                prompt = "[hand complete] > "
            else:
                nxt = m.next_slot()
                prompt = f"[{nxt}] card or command > "
            try:
                line = input(prompt)
            except (EOFError, KeyboardInterrupt):
                self.print()
                break
            if not self.handle(line):
                break
        self.print("Goodbye.")


# ------------------------------------------------------------------------ demo
DEMO_SCRIPT: list[tuple[str, str]] = [
    # (comment, input line)
    ("Hand 1: natural Banker 9", "4S"),
    ("", "5H"),
    ("", "3D"),
    ("", "4C"),
    ("Hand 2: Player draws third, Banker draws", "2H"),
    ("", "3S"),
    ("", "3C"),
    ("", "KD"),
    ("", "8H"),
    ("", "5S"),
    ("Hand 3: low-confidence detection on P2", ""),
    ("Hand 4: Player stands, Banker draws; tie", "7S"),
    ("", "2D"),
    ("", "KS"),
    ("", "3H"),
    ("", "7C"),
    ("Override after completion: B3 7C -> KC makes Banker 5; Player still wins", "override B3 KC"),
    ("Hand 5: P draws 8, Banker 3 stands vs P3=8", "2H"),
    ("", "3S"),
    ("", "3C"),
    ("", "KD"),
    ("", "8D"),
    ("", "override P3 2D   # P3 now 2 -> Banker 3 must draw a third card"),
    ("", "4H"),
    ("", "override P2 KH   # Player 2 -> P3 stays valid"),
    ("Hand 6: override previous hand #5 via #N", "8C"),
    ("", "7D"),
    ("", "KH"),
    ("", "2S"),
    ("", "override P2 9S #5   # correct an earlier hand by number"),
    ("Show roadmap", "roadmap"),
    ("Stats", "stats"),
    ("History", "history"),
    ("Log contents", "log"),
]


def run_demo(log_dir: str | Path, out=None) -> HandStateMachine:
    cli = DealerCLI(log_dir=log_dir, out=out)
    cli.machine.new_shoe("demo-shoe")
    cli.print("=== Baccarat Assistant demo ===")
    cli.print(format_status(cli.machine.status()))
    for comment, line in DEMO_SCRIPT:
        if comment:
            cli.print(f"\n# {comment}")
        if comment.startswith("Hand 3"):
            # Simulate a vision result with low confidence.
            m = cli.machine
            if m.hand.committed:
                m.new_hand()
            for code, conf in (("9D", 0.97), ("2S", 0.55), ("KD", 0.92)):
                cli.print(f"  (camera) {code} conf={conf}")
                cli.print(format_status(m.deal(code, confidence=conf)))
            cli.print("> override P2 2S   # dealer confirms the low-confidence card")
            cli.handle("override P2 2S")
            continue
        cli.print(f"> {line}")
        cli.handle(line)
    cli.print("\n=== Demo finished ===")
    return cli.machine


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Baccarat dealer assistant CLI tester")
    ap.add_argument("--demo", action="store_true", help="play sample hands non-interactively")
    ap.add_argument("--log-dir", default="logs", help="directory for CSV/JSONL logs (default: logs)")
    ap.add_argument("--confidence-threshold", type=float, default=0.75)
    a = ap.parse_args(argv)
    if a.demo:
        run_demo(a.log_dir)
        return 0
    DealerCLI(log_dir=a.log_dir, confidence_threshold=a.confidence_threshold).run()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

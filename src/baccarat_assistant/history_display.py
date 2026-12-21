"""Second-monitor shoe history display (Bead Plate + Big Road) using tkinter.

tkinter ships with standard Python on Windows/macOS; on Fedora install it with
``sudo dnf install python3-tkinter``.

The window only *reads* a :class:`~baccarat_assistant.roadmap.RoadmapTracker`
(and an optional "last hand" string), so it is decoupled from the engine and
could be replaced or supplemented by PyQt or a local Flask page later.

Standalone demo::

    python -m baccarat_assistant.history_display --demo --monitor-x 1920
"""

from __future__ import annotations

import argparse
from typing import Callable

from .roadmap import ROWS, RoadmapTracker
from .rules import Outcome

try:
    import tkinter as tk
except ImportError:  # pragma: no cover - depends on OS packages
    tk = None  # type: ignore[assignment]

COLORS = {
    Outcome.PLAYER: "#1f5fd1",  # blue
    Outcome.BANKER: "#c62828",  # red
    Outcome.TIE: "#2e7d32",     # green
}
BG = "#101418"
GRID = "#3a424c"
FG = "#f0f0f0"


class TkUnavailable(RuntimeError):
    pass


def build_geometry(width: int, height: int, x: int, y: int) -> str:
    """Tk geometry string, supporting negative offsets for monitors left/above."""
    sx = f"+{x}" if x >= 0 else f"{x}"
    sy = f"+{y}" if y >= 0 else f"{y}"
    return f"{width}x{height}{sx}{sy}"


class HistoryDisplay:
    """A tkinter window showing the Bead Plate, Big Road, stats and last hand."""

    def __init__(
        self,
        tracker: RoadmapTracker | None = None,
        width: int = 1280,
        height: int = 720,
        monitor_x: int = 0,
        monitor_y: int = 0,
        fullscreen: bool = False,
        master: "tk.Misc | None" = None,
        title: str = "Baccarat Shoe History",
    ) -> None:
        if tk is None:
            raise TkUnavailable(
                "tkinter is not available. Fedora: sudo dnf install python3-tkinter"
            )
        self.tracker = tracker or RoadmapTracker()
        self.last_hand_text = "No hands yet"
        self.root = master if master is not None else tk.Tk()
        self.root.title(title)
        self.root.configure(bg=BG)
        self.root.geometry(build_geometry(width, height, monitor_x, monitor_y))
        if fullscreen:
            self.root.attributes("-fullscreen", True)
        self.root.bind("<Escape>", lambda e: self.root.attributes("-fullscreen", False))

        self.banner = tk.Label(self.root, text=self.last_hand_text, font=("Helvetica", 26, "bold"),
                               bg=BG, fg=FG, pady=8)
        self.banner.pack(fill="x")
        self.stats_label = tk.Label(self.root, text="", font=("Helvetica", 16), bg=BG, fg="#cfd8dc")
        self.stats_label.pack(fill="x")

        body = tk.Frame(self.root, bg=BG)
        body.pack(fill="both", expand=True, padx=10, pady=10)
        body.columnconfigure(0, weight=1)
        body.columnconfigure(1, weight=2)
        body.rowconfigure(1, weight=1)
        tk.Label(body, text="BEAD PLATE", font=("Helvetica", 14, "bold"), bg=BG, fg=FG).grid(row=0, column=0)
        tk.Label(body, text="BIG ROAD", font=("Helvetica", 14, "bold"), bg=BG, fg=FG).grid(row=0, column=1)
        self.bead_canvas = tk.Canvas(body, bg=BG, highlightthickness=0)
        self.bead_canvas.grid(row=1, column=0, sticky="nsew", padx=(0, 10))
        self.road_canvas = tk.Canvas(body, bg=BG, highlightthickness=0)
        self.road_canvas.grid(row=1, column=1, sticky="nsew")
        self.bead_canvas.bind("<Configure>", lambda e: self.redraw())
        self.road_canvas.bind("<Configure>", lambda e: self.redraw())

    # --------------------------------------------------------------- updates
    def update(self, tracker: RoadmapTracker | None = None, last_hand_text: str | None = None) -> None:
        if tracker is not None:
            self.tracker = tracker
        if last_hand_text is not None:
            self.last_hand_text = last_hand_text
        self.redraw()

    def pump(self) -> None:
        """Process pending UI events (call periodically from a non-tk main loop)."""
        self.root.update_idletasks()
        self.root.update()

    def run(self) -> None:
        self.root.mainloop()

    # --------------------------------------------------------------- drawing
    def redraw(self) -> None:
        self.banner.config(text=self.last_hand_text)
        self.stats_label.config(text=self.tracker.render_stats_ascii())
        self._draw_bead_plate()
        self._draw_big_road()

    @staticmethod
    def _cell_size(canvas, min_cols: int) -> float:
        w = max(canvas.winfo_width(), 10)
        h = max(canvas.winfo_height(), 10)
        return max(12.0, min(w / min_cols, h / ROWS))

    def _draw_grid(self, canvas, cell: float, cols: int) -> None:
        for r in range(ROWS + 1):
            canvas.create_line(0, r * cell, cols * cell, r * cell, fill=GRID)
        for c in range(cols + 1):
            canvas.create_line(c * cell, 0, c * cell, ROWS * cell, fill=GRID)

    def _draw_bead_plate(self) -> None:
        cv = self.bead_canvas
        cv.delete("all")
        cells = self.tracker.bead_plate()
        cell = self._cell_size(cv, 8)
        cols = max(8, int(cv.winfo_width() / cell), (max((c.col for c in cells), default=0) + 2))
        self._draw_grid(cv, cell, cols)
        for c in cells:
            x0, y0 = c.col * cell, c.row * cell
            pad = cell * 0.08
            cv.create_oval(x0 + pad, y0 + pad, x0 + cell - pad, y0 + cell - pad,
                           fill=COLORS[c.outcome], outline="")
            label = {Outcome.PLAYER: "P", Outcome.BANKER: "B", Outcome.TIE: "T"}[c.outcome]
            cv.create_text(x0 + cell / 2, y0 + cell / 2, text=label, fill="white",
                           font=("Helvetica", int(cell * 0.38), "bold"))
            if c.natural:  # gold ring marks a natural
                cv.create_oval(x0 + pad, y0 + pad, x0 + cell - pad, y0 + cell - pad,
                               outline="#ffd54f", width=3)
            if c.player_pair:
                rr = cell * 0.11
                cv.create_oval(x0 + pad, y0 + pad, x0 + pad + 2 * rr, y0 + pad + 2 * rr,
                               fill=COLORS[Outcome.PLAYER], outline="white")
            if c.banker_pair:
                rr = cell * 0.11
                cv.create_oval(x0 + cell - pad - 2 * rr, y0 + cell - pad - 2 * rr, x0 + cell - pad,
                               y0 + cell - pad, fill=COLORS[Outcome.BANKER], outline="white")

    def _draw_big_road(self) -> None:
        cv = self.road_canvas
        cv.delete("all")
        cells = self.tracker.big_road()
        cell = self._cell_size(cv, 16)
        cols = max(16, int(cv.winfo_width() / cell), (max((c.col for c in cells), default=0) + 2))
        self._draw_grid(cv, cell, cols)
        for c in cells:
            x0, y0 = c.col * cell, c.row * cell
            pad = cell * 0.1
            color = COLORS[c.outcome]
            cv.create_oval(x0 + pad, y0 + pad, x0 + cell - pad, y0 + cell - pad,
                           outline=color, width=max(2, int(cell * 0.08)))
            ties = c.ties + c.leading_ties
            if ties:
                cv.create_line(x0 + pad, y0 + cell - pad, x0 + cell - pad, y0 + pad,
                               fill=COLORS[Outcome.TIE], width=max(2, int(cell * 0.08)))
                if ties > 1:
                    cv.create_text(x0 + cell / 2, y0 + cell / 2, text=str(ties), fill="white",
                                   font=("Helvetica", int(cell * 0.3), "bold"))


def _demo_tracker() -> RoadmapTracker:
    from .rules import Outcome as O
    from .roadmap import HandRecord

    seq = [O.BANKER, O.BANKER, O.PLAYER, O.TIE, O.PLAYER, O.BANKER, O.BANKER, O.BANKER,
           O.BANKER, O.BANKER, O.BANKER, O.BANKER, O.PLAYER, O.TIE, O.TIE, O.BANKER]
    return RoadmapTracker(HandRecord(i + 1, o, natural=(i % 5 == 0)) for i, o in enumerate(seq))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Baccarat shoe history display")
    ap.add_argument("--monitor-x", type=int, default=0, help="window x offset (e.g. 1920 for 2nd monitor)")
    ap.add_argument("--monitor-y", type=int, default=0)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--fullscreen", action="store_true")
    ap.add_argument("--demo", action="store_true", help="show sample roadmap data")
    a = ap.parse_args(argv)
    try:
        disp = HistoryDisplay(tracker=_demo_tracker() if a.demo else None, width=a.width, height=a.height,
                              monitor_x=a.monitor_x, monitor_y=a.monitor_y, fullscreen=a.fullscreen)
    except TkUnavailable as exc:
        print(exc)
        return 1
    except Exception as exc:  # e.g. no display (headless)
        print(f"Could not open display: {exc}")
        return 1
    if a.demo:
        disp.update(last_hand_text="DEMO DATA")
    disp.run()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

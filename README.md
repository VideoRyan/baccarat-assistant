# Baccarat Assistant

Portable Python/OpenCV Baccarat dealer assistant with an exact Punto Banco rules
engine, webcam card recognition, a dual-monitor shoe history display
(Bead Plate / Big Road), dealer overrides and CSV/JSONL logging.

Target platform: **Linux Fedora laptop**, written to stay portable to other
Linux distros, Windows and macOS (Python 3.10+, OpenCV, NumPy; tkinter from the
standard library for the history window).

> Status: MVP / early development. The rules engine, state machine, overrides,
> roadmaps, logging and CLI tester are complete and unit tested. The vision
> module implements the classic contour + perspective-warp + template-matching
> pipeline but still needs real card templates and table calibration.

## Architecture

```
webcam ──> vision.CardDetector ──┐
                                 ├──> state_machine.HandStateMachine ──> rules.BaccaratRules
manual CLI / overrides ──────────┘            │              │
                                              │              └──> logger.ShoeLogger (CSV + JSONL)
                                              └──> roadmap.RoadmapTracker ──> history_display (2nd monitor)
```

| Module | Purpose |
| --- | --- |
| `baccarat_assistant.rules` | `Card`, `hand_total`, `BaccaratRules` (naturals, Player/Banker third-card tableau, `next_action` dealer guidance, outcome, pairs) |
| `baccarat_assistant.state_machine` | `HandStateMachine` (`ShoeManager`): slot flow `P1 B1 P2 B2 P3 B3`, low-confidence warnings, dealer overrides with tableau re-evaluation, auto-commit to history |
| `baccarat_assistant.roadmap` | `RoadmapTracker`: Bead Plate, Big Road (ties, dragon tails), shoe statistics, ASCII renderer |
| `baccarat_assistant.logger` | `ShoeLogger`: append-only CSV + JSONL per shoe, corrections kept as extra revisions |
| `baccarat_assistant.vision` | `CardDetector`, `ROIConfig`, `DetectionResult`: preprocessing, contour quads, perspective warp, corner rank/suit template matching, fixed-ROI or sequential placement, template capture helper |
| `baccarat_assistant.history_display` | tkinter second-monitor window: Bead Plate, Big Road, stats, last-hand banner |
| `baccarat_assistant.cli` | Interactive manual-input tester and `--demo` |

### Punto Banco rules implemented

* Card values: A = 1, 2-9 = face value, 10/J/Q/K = 0; hand total = sum mod 10.
* Deal two cards each to Player and Banker (P1, B1, P2, B2).
* Natural: if either side has 8 or 9, both stand.
* Otherwise Player draws on 0-5, stands on 6-7.
* Banker, if Player stood: draws on 0-5, stands on 6-7.
* Banker, if Player drew a third card `p3`: 0-2 always draws; 3 draws unless `p3 == 8`;
  4 draws on 2-7; 5 draws on 4-7; 6 draws on 6-7; 7 always stands.
* Higher total wins; equal totals tie.

### Dealer overrides

Any slot (`P1`..`B3`) of the current hand or an earlier committed hand
(`#N`) can be corrected. After each override the tableau is recomputed:

* third cards that are no longer allowed are removed automatically;
* if a third card becomes necessary, the hand is withdrawn from history until
  that card is dealt (then re-committed as a correction);
* every override is recorded in an audit trail (time, slot, old/new card,
  whether it happened after commit) and written to the logs.

## Quick start

```bash
git clone https://github.com/VideoRyan/baccarat-assistant.git
cd baccarat-assistant
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .                   # optional, enables `baccarat-cli`
pytest -q
python -m baccarat_assistant.cli --demo
```

## CLI usage

```bash
python -m baccarat_assistant.cli                 # interactive manual tester
python -m baccarat_assistant.cli --demo          # scripted sample shoe (non-interactive)
python -m baccarat_assistant.cli --log-dir logs --confidence-threshold 0.75
```

The prompt shows the next slot to fill (`[P1] card or command >`). Enter card
codes such as `AS`, `KH`, `7D`, `10C`, or rank only (`9`, `10`). Multiple cards
can be entered on one line.

| Command | Description |
| --- | --- |
| `override <slot> <card> [#hand]` | Correct a card, e.g. `override P1 8H`; add `#2` to correct hand 2 |
| `override <slot> clear` | Remove a card from a slot |
| `roadmap` | ASCII Bead Plate + Big Road |
| `stats` | Shoe statistics |
| `history` | List completed hands |
| `newhand` | Start the next hand |
| `newshoe` | Start a new shoe |
| `log` | Show log paths and logged records |
| `display` | Open the tkinter history window |
| `help`, `quit` | Help / exit |

Logs are written to `logs/<shoe_id>.csv` and `logs/<shoe_id>.jsonl`.

### Second-monitor history display

```bash
python -m baccarat_assistant.history_display --demo --monitor-x 1920 --monitor-y 0
python -m baccarat_assistant.history_display --demo --monitor-x 1920 --fullscreen
```

`--monitor-x/--monitor-y` place the window on the second monitor (use the
primary monitor's width as the x offset, e.g. 1920). `Esc` leaves fullscreen.

### Vision / templates

```bash
python -m baccarat_assistant.vision --camera 0 --out templates_local
```

Place one card in view and press its rank key (`a 2-9 0 j q k`, `0` = ten) or a
suit key (`s h d c`). Templates are stored as `rank_<R>.png` / `suit_<S>.png`.
`CardDetector.detect(frame)` returns `DetectionResult`s with slot assignment
for either `ROIConfig(mode="fixed", zones=...)` or `ROIConfig(mode="sequential")`.

## Fedora Linux setup

```bash
sudo dnf install -y python3 python3-pip python3-tkinter v4l-utils mesa-libGL glib2

cd baccarat-assistant
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

* `python3-tkinter` is needed for the history window (the CLI works without it).
* `mesa-libGL` and `glib2` provide shared libraries OpenCV loads at runtime.
* `v4l-utils` provides `v4l2-ctl` for inspecting webcams.

### Webcam checks and permissions

```bash
ls -l /dev/video*                 # list video devices
v4l2-ctl --list-devices           # which /dev/video* belongs to which camera
v4l2-ctl -d /dev/video0 --list-formats-ext

# If access is denied, add your user to the 'video' group, then log out/in:
sudo usermod -aG video $USER
id                                # verify 'video' is listed after re-login
```

Modern Fedora grants local logged-in users access to webcams via `udev`/`logind`
ACLs, so the `video` group is usually only needed for remote/SSH sessions or
unusual setups.

## Cross-platform notes

* **Windows:** install Python 3.10+ from python.org (includes tkinter);
  `py -m venv .venv`, `.venv\Scripts\activate`, `pip install -r requirements.txt`.
  Allow camera access under *Settings > Privacy & security > Camera*.
* **macOS:** `brew install python-tk` if tkinter is missing; grant camera
  permission to the terminal app when prompted.
* Use `opencv-python` (GUI) for windows/template capture; `opencv-python-headless`
  works for detection logic and tests on servers.
* Paths use `pathlib`, so they work on all platforms.

## Development

```bash
pip install -e ".[dev]"
pytest -q
```

## Roadmap

- [x] Exact Punto Banco rules engine with exhaustive tableau tests
- [x] Hand state machine with confidence warnings and dealer overrides
- [x] Bead Plate, Big Road, shoe statistics, ASCII rendering
- [x] CSV + JSONL logging with override audit trail
- [x] CLI manual-input tester and demo
- [x] OpenCV detector skeleton (contours, warp, template matching, ROI modes)
- [x] tkinter second-monitor history display
- [ ] Calibrate real card templates and table ROIs with the actual deck/camera
- [ ] Live dealer guidance window fed by the webcam
- [ ] Live link between the engine and the history display (shared state / polling)
- [ ] Derived roads (Big Eye Boy, Small Road, Cockroach Pig)
- [ ] Optional YOLO detector
- [ ] Optional PyQt or local Flask web view for the history display

## License

MIT License - see [LICENSE](LICENSE).

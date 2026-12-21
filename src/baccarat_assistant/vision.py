"""OpenCV card detection (EdjeElectronics "Playing Card Detector" style).

Pipeline per card:

1. Preprocess: grayscale -> Gaussian blur -> threshold (Otsu or adaptive).
2. Find external contours; keep large 4-corner quadrilaterals (card outlines).
3. Perspective-warp each quad to a canonical flat card (``CARD_W`` x ``CARD_H``).
4. Crop the top-left corner (rank + suit indices) and split it into a rank
   image and a suit image.
5. Compare against rank/suit templates with ``cv2.TM_CCOEFF_NORMED``; the best
   match and its correlation score become the recognised rank/suit and the
   confidence.

Two placement modes are supported:

* **Fixed ROI zones** - the table has marked boxes ``P1, B1, P2, B2, P3, B3``;
  each detected card is assigned to the zone containing its centre.
* **Sequential placement** - cards are assigned to the next slot in dealing
  order (P1 -> B1 -> P2 -> B2 -> P3 -> B3), useful when there are no boxes.

OpenCV/NumPy are imported lazily so the rest of the application (rules, CLI,
roadmaps) still runs on machines without them.  Camera helpers fail gracefully
with a clear message when no webcam is available.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

from .rules import VALID_RANKS, VALID_SUITS, Card

try:  # optional dependencies
    import numpy as np
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None  # type: ignore[assignment]

CARD_W, CARD_H = 200, 300
CORNER_W, CORNER_H = 56, 125   # sized for a 200x300 card (covers "10")
CORNER_INSET = 6               # skip the card outline / edge shadow
RANK_W, RANK_H = 70, 125
SUIT_W, SUIT_H = 70, 100

SLOTS: tuple[str, ...] = ("P1", "B1", "P2", "B2", "P3", "B3")


class VisionUnavailable(RuntimeError):
    """Raised when OpenCV/NumPy (or a camera) is not available."""


def cv_available() -> bool:
    return cv2 is not None and np is not None


def _require_cv() -> None:
    if not cv_available():
        raise VisionUnavailable(
            "OpenCV and NumPy are required for card detection. "
            "Install them with: pip install opencv-python numpy"
        )


# --------------------------------------------------------------------- geometry
def order_points(pts: Sequence[Sequence[float]]) -> "np.ndarray":
    """Order 4 points as top-left, top-right, bottom-right, bottom-left.

    Works with pure Python lists (NumPy required for array ops).
    """
    if np is None:
        raise VisionUnavailable("NumPy is required")
    p = np.asarray(pts, dtype="float32").reshape(4, 2)
    rect = np.zeros((4, 2), dtype="float32")
    s = p.sum(axis=1)
    rect[0] = p[np.argmin(s)]  # top-left has smallest x+y
    rect[2] = p[np.argmax(s)]  # bottom-right has largest x+y
    d = np.diff(p, axis=1).ravel()  # y - x
    rect[1] = p[np.argmin(d)]  # top-right has smallest y-x
    rect[3] = p[np.argmax(d)]  # bottom-left has largest y-x
    return rect


def four_point_transform(image, pts):
    """Warp the quadrilateral ``pts`` in ``image`` to a ``CARD_W`` x ``CARD_H`` card.

    If the warped result is landscape, it is rotated so the card is portrait and
    the corner indices end up at the top-left / bottom-right.
    """
    _require_cv()
    rect = order_points(pts)
    (tl, tr, br, bl) = rect
    width = max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl))
    height = max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl))
    dst = np.array([[0, 0], [CARD_W - 1, 0], [CARD_W - 1, CARD_H - 1], [0, CARD_H - 1]], dtype="float32")
    if width > height:
        # Card lying sideways: map to landscape then rotate.
        dst = np.array([[0, 0], [CARD_H - 1, 0], [CARD_H - 1, CARD_W - 1], [0, CARD_W - 1]], dtype="float32")
        m = cv2.getPerspectiveTransform(rect, dst)
        warp = cv2.warpPerspective(image, m, (CARD_H, CARD_W))
        warp = cv2.rotate(warp, cv2.ROTATE_90_CLOCKWISE)
        return warp
    m = cv2.getPerspectiveTransform(rect, dst)
    return cv2.warpPerspective(image, m, (CARD_W, CARD_H))


# ------------------------------------------------------------------ data types
@dataclass
class ROIConfig:
    """Detection zones and thresholds.

    Attributes:
        mode: ``"fixed"`` (table boxes) or ``"sequential"``.
        zones: mapping slot -> (x, y, w, h) in pixels of the camera frame.
            Only used in fixed mode.
        min_card_area: minimum contour area (px^2) to be considered a card.
        max_card_area: maximum contour area.
        threshold_mode: ``"otsu"`` or ``"adaptive"``.
        diff_threshold: binarisation threshold used when isolating corner symbols.
    """

    mode: str = "fixed"
    zones: dict[str, tuple[int, int, int, int]] = field(default_factory=dict)
    min_card_area: float = 5000.0
    max_card_area: float = 1e9
    threshold_mode: str = "otsu"
    diff_threshold: int = 120

    def __post_init__(self) -> None:
        self.mode = self.mode.lower()
        if self.mode not in ("fixed", "sequential"):
            raise ValueError("mode must be 'fixed' or 'sequential'")
        for slot, box in self.zones.items():
            if slot not in SLOTS:
                raise ValueError(f"Unknown zone slot {slot!r}")
            if len(box) != 4 or box[2] <= 0 or box[3] <= 0:
                raise ValueError(f"Zone {slot} must be (x, y, w>0, h>0)")

    @classmethod
    def default_fixed(cls, frame_w: int = 1280, frame_h: int = 720) -> "ROIConfig":
        """Two rows of three boxes: Player row on top, Banker row below."""
        bw, bh = int(frame_w * 0.18), int(frame_h * 0.40)
        xs = [int(frame_w * f) for f in (0.08, 0.41, 0.74)]
        zones = {
            "P1": (xs[0], int(frame_h * 0.06), bw, bh),
            "P2": (xs[1], int(frame_h * 0.06), bw, bh),
            "P3": (xs[2], int(frame_h * 0.06), bw, bh),
            "B1": (xs[0], int(frame_h * 0.52), bw, bh),
            "B2": (xs[1], int(frame_h * 0.52), bw, bh),
            "B3": (xs[2], int(frame_h * 0.52), bw, bh),
        }
        return cls(mode="fixed", zones=zones)

    def zone_for_point(self, x: float, y: float) -> str | None:
        for slot, (zx, zy, zw, zh) in self.zones.items():
            if zx <= x <= zx + zw and zy <= y <= zy + zh:
                return slot
        return None

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({"mode": self.mode, "zones": self.zones,
                                          "min_card_area": self.min_card_area,
                                          "threshold_mode": self.threshold_mode}, indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "ROIConfig":
        data = json.loads(Path(path).read_text())
        data["zones"] = {k: tuple(v) for k, v in data.get("zones", {}).items()}
        return cls(**data)


@dataclass
class DetectionResult:
    """One recognised card."""

    rank: str | None
    suit: str | None
    rank_confidence: float
    suit_confidence: float
    corners: list[tuple[float, float]] = field(default_factory=list)
    center: tuple[float, float] = (0.0, 0.0)
    slot: str | None = None

    @property
    def confidence(self) -> float:
        """Overall confidence: the weaker of rank and suit matches (rank only if no suit)."""
        if self.suit is None:
            return self.rank_confidence
        return min(self.rank_confidence, self.suit_confidence)

    def to_card(self) -> Card | None:
        if self.rank is None:
            return None
        return Card(self.rank, self.suit, confidence=max(0.0, min(1.0, self.confidence)))


# ------------------------------------------------------------------- detector
class CardDetector:
    """Contour + perspective warp + template matching card detector."""

    def __init__(self, template_dir: str | Path | None = None, roi: ROIConfig | None = None) -> None:
        self.roi = roi or ROIConfig(mode="sequential")
        self.rank_templates: dict[str, "np.ndarray"] = {}
        self.suit_templates: dict[str, "np.ndarray"] = {}
        self.template_dir = Path(template_dir) if template_dir else None
        if self.template_dir and self.template_dir.exists():
            self.load_templates(self.template_dir)

    # ------------------------------------------------------------- templates
    def load_templates(self, template_dir: str | Path) -> int:
        """Load ``rank_<R>.png`` and ``suit_<S>.png`` grayscale templates. Returns count."""
        _require_cv()
        d = Path(template_dir)
        count = 0
        for rank in VALID_RANKS:
            f = d / f"rank_{rank}.png"
            if f.exists():
                img = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
                if img is not None:
                    self.rank_templates[rank] = cv2.resize(img, (RANK_W, RANK_H))
                    count += 1
        for suit in VALID_SUITS:
            f = d / f"suit_{suit}.png"
            if f.exists():
                img = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
                if img is not None:
                    self.suit_templates[suit] = cv2.resize(img, (SUIT_W, SUIT_H))
                    count += 1
        return count

    @staticmethod
    def save_template(image, kind: str, label: str, template_dir: str | Path) -> Path:
        """Save a rank/suit template image (``kind`` = ``rank`` or ``suit``)."""
        _require_cv()
        if kind not in ("rank", "suit"):
            raise ValueError("kind must be 'rank' or 'suit'")
        d = Path(template_dir)
        d.mkdir(parents=True, exist_ok=True)
        size = (RANK_W, RANK_H) if kind == "rank" else (SUIT_W, SUIT_H)
        path = d / f"{kind}_{label.upper()}.png"
        cv2.imwrite(str(path), cv2.resize(image, size))
        return path

    # ----------------------------------------------------------- preprocessing
    def preprocess(self, frame):
        """Grayscale, blur and threshold a BGR or grayscale frame."""
        _require_cv()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        if self.roi.threshold_mode == "adaptive":
            return cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                         cv2.THRESH_BINARY, 11, 2)
        _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return thresh

    def find_card_quads(self, frame) -> list["np.ndarray"]:
        """Return 4-point contours that look like cards, largest first."""
        _require_cv()
        thresh = self.preprocess(frame)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        quads = []
        for c in contours:
            area = cv2.contourArea(c)
            if not (self.roi.min_card_area <= area <= self.roi.max_card_area):
                continue
            peri = cv2.arcLength(c, True)
            approx = cv2.approxPolyDP(c, 0.02 * peri, True)
            if len(approx) == 4 and cv2.isContourConvex(approx):
                quads.append(approx.reshape(4, 2))
        quads.sort(key=lambda q: -cv2.contourArea(q.astype("float32")))
        return quads

    # ------------------------------------------------------------ corner crop
    def extract_corner(self, warp):
        """Crop the top-left index corner; rotate 180 if the card is upside down."""
        _require_cv()
        corner = warp[CORNER_INSET:CORNER_H, CORNER_INSET:CORNER_W]
        opposite = warp[CARD_H - CORNER_H:CARD_H - CORNER_INSET, CARD_W - CORNER_W:CARD_W - CORNER_INSET]
        # Heuristic: the index corner has more dark (ink) pixels than blank card edge.
        g1 = cv2.cvtColor(corner, cv2.COLOR_BGR2GRAY) if corner.ndim == 3 else corner
        g2 = cv2.cvtColor(opposite, cv2.COLOR_BGR2GRAY) if opposite.ndim == 3 else opposite
        if np.mean(g2) < np.mean(g1) - 5:
            warp = cv2.rotate(warp, cv2.ROTATE_180)
            corner = warp[0:CORNER_H, 0:CORNER_W]
        return corner

    def split_rank_suit(self, corner):
        """Split a corner image into normalised binary rank and suit images."""
        _require_cv()
        gray = cv2.cvtColor(corner, cv2.COLOR_BGR2GRAY) if corner.ndim == 3 else corner
        _, bw = cv2.threshold(gray, self.roi.diff_threshold, 255, cv2.THRESH_BINARY_INV)
        rank_part, suit_part = self._split_corner_bands(bw)
        rank_img = cv2.resize(self._isolate(rank_part, join_glyphs=True), (RANK_W, RANK_H))
        suit_img = cv2.resize(self._isolate(suit_part), (SUIT_W, SUIT_H))
        return rank_img, suit_img

    @staticmethod
    def _bands(binary):
        """Row bands (start, end) containing ink: connected runs of non-empty rows."""
        rows = binary.sum(axis=1) > 0
        bands, start = [], None
        for i, v in enumerate(rows):
            if v and start is None:
                start = i
            elif not v and start is not None:
                bands.append((start, i))
                start = None
        if start is not None:
            bands.append((start, len(rows)))
        return bands

    @classmethod
    def _split_corner_bands(cls, bw):
        """Separate the rank (top) from the suit (below) in a binarised corner.

        Uses the largest vertical gap between ink bands; falls back to a fixed
        55% split when fewer than two bands are found.
        """
        bands = [b for b in cls._bands(bw) if b[1] - b[0] >= 2]
        h = bw.shape[0]
        if len(bands) >= 2:
            gaps = [(bands[i + 1][0] - bands[i][1], i) for i in range(len(bands) - 1)]
            _, i = max(gaps)
            cut = (bands[i][1] + bands[i + 1][0]) // 2
        else:
            cut = int(h * 0.55)
        return bw[:cut, :], bw[cut:, :]

    @staticmethod
    def _isolate(binary, join_glyphs=False):
        """Crop to the bounding box of the symbol.

        For ranks, all sizeable blobs are joined so two-glyph ranks such as
        ``10`` stay together; for suits only the largest blob is used.
        """
        if binary.size == 0:
            return np.zeros((10, 10), dtype="uint8")
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return binary
        areas = [cv2.contourArea(c) for c in contours]
        biggest = max(areas)
        if join_glyphs:
            keep = [c for c, a in zip(contours, areas) if a >= max(4.0, 0.15 * biggest)]
        else:
            keep = [max(contours, key=cv2.contourArea)]
        pts = np.vstack(keep)
        x, y, w, h = cv2.boundingRect(pts)
        return binary[y:y + h, x:x + w]

    # -------------------------------------------------------- template match
    @staticmethod
    def match(image, templates: dict[str, "np.ndarray"]) -> tuple[str | None, float]:
        """Best ``TM_CCOEFF_NORMED`` match. Returns ``(label, score)``; score clipped to [0, 1]."""
        _require_cv()
        best, best_score = None, -1.0
        for label, tmpl in templates.items():
            if tmpl.shape != image.shape:
                tmpl = cv2.resize(tmpl, (image.shape[1], image.shape[0]))
            res = cv2.matchTemplate(image, tmpl, cv2.TM_CCOEFF_NORMED)
            score = float(res.max())
            if score > best_score:
                best, best_score = label, score
        if best is None:
            return None, 0.0
        return best, max(0.0, min(1.0, best_score))

    def recognize_warp(self, warp) -> DetectionResult:
        corner = self.extract_corner(warp)
        rank_img, suit_img = self.split_rank_suit(corner)
        rank, rconf = self.match(rank_img, self.rank_templates)
        suit, sconf = self.match(suit_img, self.suit_templates) if self.suit_templates else (None, 0.0)
        return DetectionResult(rank, suit, rconf, sconf)

    # --------------------------------------------------------------- detect
    def detect(self, frame, next_slots: Iterable[str] | None = None) -> list[DetectionResult]:
        """Detect and recognise all cards in ``frame`` and assign slots.

        Args:
            frame: BGR image from the camera.
            next_slots: in sequential mode, the slots still to fill in dealing
                order (defaults to all six).
        """
        _require_cv()
        results: list[DetectionResult] = []
        for quad in self.find_card_quads(frame):
            warp = four_point_transform(frame, quad)
            res = self.recognize_warp(warp)
            res.corners = [(float(x), float(y)) for x, y in quad]
            cx, cy = float(np.mean(quad[:, 0])), float(np.mean(quad[:, 1]))
            res.center = (cx, cy)
            results.append(res)

        if self.roi.mode == "fixed":
            for res in results:
                res.slot = self.roi.zone_for_point(*res.center)
            results = [r for r in results if r.slot is not None]
            # If two cards land in one zone keep the most confident.
            best: dict[str, DetectionResult] = {}
            for r in results:
                if r.slot not in best or r.confidence > best[r.slot].confidence:  # type: ignore[operator]
                    best[r.slot] = r  # type: ignore[index]
            return sorted(best.values(), key=lambda r: SLOTS.index(r.slot))  # type: ignore[arg-type]

        # Sequential: order cards left-to-right (then top-to-bottom) and assign in order.
        order = list(next_slots) if next_slots is not None else list(SLOTS)
        results.sort(key=lambda r: (round(r.center[1] / 50), r.center[0]))
        for slot, res in zip(order, results):
            res.slot = slot
        return results


# ---------------------------------------------------------------- camera utils
def open_camera(index: int = 0):
    """Open a webcam. Returns ``(capture, None)`` or ``(None, error_message)``.

    On Linux the V4L2 backend is requested explicitly; other platforms use the
    OpenCV default (DirectShow/MSMF on Windows, AVFoundation on macOS).
    """
    if cv2 is None:
        return None, "OpenCV is not installed (pip install opencv-python)"
    import sys

    try:
        if sys.platform.startswith("linux") and hasattr(cv2, "CAP_V4L2"):
            cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
        else:
            cap = cv2.VideoCapture(index)
        if not cap.isOpened():
            cap.release()
            return None, (f"Could not open camera {index}. Check it is connected, not in use, "
                          "and that your user can read /dev/video* (Linux: 'video' group).")
        return cap, None
    except Exception as exc:  # pragma: no cover - platform dependent
        return None, f"Camera error: {exc}"


def capture_templates_interactive(camera_index: int = 0, template_dir: str | Path = "templates_local",
                                  roi: ROIConfig | None = None) -> int:
    """Stub helper: capture rank/suit templates from a live webcam.

    Shows the camera feed; place ONE card in view and press a rank key
    (``a 2 3 4 5 6 7 8 9 0 j q k``; ``0`` = ten) to store its rank template, or
    ``s/h/d/c`` to store a suit template.  ``ESC``/``x`` finishes.
    Returns the number of templates saved, or 0 if unavailable (with a printed reason).
    """
    if not cv_available():
        print("OpenCV/NumPy not installed; cannot capture templates.")
        return 0
    cap, err = open_camera(camera_index)
    if cap is None:
        print(err)
        return 0
    detector = CardDetector(roi=roi or ROIConfig(mode="sequential"))
    rank_keys = {ord("a"): "A", ord("0"): "10", ord("j"): "J", ord("q"): "Q", ord("k"): "K",
                 **{ord(str(n)): str(n) for n in range(2, 10)}}
    suit_keys = {ord("s"): "S", ord("h"): "H", ord("d"): "D", ord("c"): "C"}
    saved = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Failed to read frame from camera.")
                break
            quads = detector.find_card_quads(frame)
            preview = frame.copy()
            for q in quads:
                cv2.drawContours(preview, [q.astype("int32")], -1, (0, 255, 0), 2)
            cv2.imshow("Template capture - rank key / suit s,h,d,c / x to exit", preview)
            key = cv2.waitKey(30) & 0xFF
            if key in (27, ord("x")):
                break
            if key in rank_keys or key in suit_keys:
                if not quads:
                    print("No card detected.")
                    continue
                warp = four_point_transform(frame, quads[0])
                rank_img, suit_img = detector.split_rank_suit(detector.extract_corner(warp))
                if key in rank_keys:
                    p = detector.save_template(rank_img, "rank", rank_keys[key], template_dir)
                else:
                    p = detector.save_template(suit_img, "suit", suit_keys[key], template_dir)
                print(f"Saved {p}")
                saved += 1
    except cv2.error as exc:  # e.g. headless OpenCV build without GUI
        print(f"Display unavailable: {exc}")
    finally:
        cap.release()
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass
    return saved


if __name__ == "__main__":  # pragma: no cover
    import argparse

    ap = argparse.ArgumentParser(description="Capture card templates from a webcam")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--out", default="templates_local")
    a = ap.parse_args()
    print(f"Saved {capture_templates_interactive(a.camera, a.out)} templates")

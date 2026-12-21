import pytest

from baccarat_assistant import vision
from baccarat_assistant.vision import ROIConfig, open_camera

np = pytest.importorskip("numpy")


def test_order_points_shuffled():
    pts = [(100, 160), (10, 10), (0, 150), (110, 20)]  # br, tl, bl, tr
    rect = vision.order_points(pts)
    assert rect.tolist() == [[10, 10], [110, 20], [100, 160], [0, 150]]


def test_order_points_already_ordered():
    pts = [(0, 0), (50, 0), (50, 80), (0, 80)]
    assert vision.order_points(pts).tolist() == [[0, 0], [50, 0], [50, 80], [0, 80]]


def test_roi_config_validation():
    with pytest.raises(ValueError):
        ROIConfig(mode="random")
    with pytest.raises(ValueError):
        ROIConfig(zones={"X1": (0, 0, 10, 10)})
    with pytest.raises(ValueError):
        ROIConfig(zones={"P1": (0, 0, 0, 10)})


def test_default_fixed_zones_and_lookup():
    roi = ROIConfig.default_fixed(1280, 720)
    assert set(roi.zones) == {"P1", "P2", "P3", "B1", "B2", "B3"}
    x, y, w, h = roi.zones["B2"]
    assert roi.zone_for_point(x + w / 2, y + h / 2) == "B2"
    assert roi.zone_for_point(-5, -5) is None


def test_roi_save_load(tmp_path):
    roi = ROIConfig.default_fixed()
    p = tmp_path / "roi.json"
    roi.save(p)
    loaded = ROIConfig.load(p)
    assert loaded.zones == roi.zones and loaded.mode == "fixed"


def test_camera_unavailable_graceful():
    cap, err = open_camera(99)
    assert cap is None and isinstance(err, str)


# ------------------------------------------------------- synthetic OpenCV tests
cv2 = pytest.importorskip("cv2")

RANKS = ["A", "7", "K", "10", "Q"]
SUITS = ["S", "H", "D", "C"]


def draw_suit(img, suit, cx, cy):
    """Draw a simple filled suit pip (distinct shape per suit)."""
    r = 9
    if suit == "S":  # circle + stem
        cv2.circle(img, (cx, cy), r, (0, 0, 0), -1)
        cv2.rectangle(img, (cx - 2, cy), (cx + 2, cy + r + 5), (0, 0, 0), -1)
    elif suit == "H":  # square
        cv2.rectangle(img, (cx - r, cy - r), (cx + r, cy + r), (0, 0, 0), 3)
    elif suit == "D":  # diamond
        pts = np.array([[cx, cy - r - 3], [cx + r, cy], [cx, cy + r + 3], [cx - r, cy]], np.int32)
        cv2.fillPoly(img, [pts], (0, 0, 0))
    else:  # club: triangle
        pts = np.array([[cx, cy - r - 2], [cx + r + 2, cy + r], [cx - r - 2, cy + r]], np.int32)
        cv2.fillPoly(img, [pts], (0, 0, 0))


def make_card_image(rank, suit):
    """Synthetic card: rank above suit pip in the top-left corner, and the same
    index rotated 180 degrees in the bottom-right corner (like real cards)."""
    img = np.full((vision.CARD_H, vision.CARD_W, 3), 255, dtype=np.uint8)
    cv2.rectangle(img, (0, 0), (vision.CARD_W - 1, vision.CARD_H - 1), (0, 0, 0), 2)
    cv2.putText(img, rank, (9, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
    draw_suit(img, suit, 24, 64)
    corner = img[0:90, 0:50].copy()
    img[vision.CARD_H - 90:vision.CARD_H, vision.CARD_W - 50:vision.CARD_W] = cv2.rotate(corner, cv2.ROTATE_180)
    return img


def place(scene, card, x, y):
    h, w = card.shape[:2]
    scene[y:y + h, x:x + w] = card


def build_detector_with_templates(tmp_path):
    det = vision.CardDetector(roi=ROIConfig(mode="sequential", min_card_area=3000))
    for rank in RANKS:
        rank_img, _ = det.split_rank_suit(det.extract_corner(make_card_image(rank, "S")))
        det.save_template(rank_img, "rank", rank, tmp_path)
    for suit in SUITS:
        _, suit_img = det.split_rank_suit(det.extract_corner(make_card_image("A", suit)))
        det.save_template(suit_img, "suit", suit, tmp_path)
    assert det.load_templates(tmp_path) == len(RANKS) + len(SUITS)
    return det


def test_split_rank_suit_separates_bands(tmp_path):
    det = build_detector_with_templates(tmp_path)
    rank_img, suit_img = det.split_rank_suit(det.extract_corner(make_card_image("10", "D")))
    assert rank_img.shape == (vision.RANK_H, vision.RANK_W)
    assert suit_img.shape == (vision.SUIT_H, vision.SUIT_W)
    # the "10" rank is wider than tall-ish; sanity: both contain ink
    assert np.count_nonzero(rank_img) > 0 and np.count_nonzero(suit_img) > 0


def test_detect_sequential_synthetic_cards(tmp_path):
    det = build_detector_with_templates(tmp_path)
    scene = np.full((480, 900, 3), 40, dtype=np.uint8)  # dark table
    place(scene, make_card_image("K", "H"), 60, 80)
    place(scene, make_card_image("7", "S"), 360, 80)
    # "10" of diamonds placed upside down: detector must read the opposite corner
    place(scene, cv2.rotate(make_card_image("10", "D"), cv2.ROTATE_180), 660, 80)
    results = det.detect(scene)
    assert [r.slot for r in results] == ["P1", "B1", "P2"]
    assert [r.rank for r in results] == ["K", "7", "10"]
    assert [r.suit for r in results] == ["H", "S", "D"]
    assert all(r.confidence > 0.8 for r in results), [r.confidence for r in results]
    card = results[0].to_card()
    assert card.code == "KH" and card.confidence > 0.8


def test_sequential_respects_next_slots(tmp_path):
    det = build_detector_with_templates(tmp_path)
    scene = np.full((480, 900, 3), 40, dtype=np.uint8)
    place(scene, make_card_image("Q", "C"), 60, 80)
    results = det.detect(scene, next_slots=["P3", "B3"])
    assert results[0].slot == "P3" and results[0].rank == "Q" and results[0].suit == "C"


def test_detect_rotated_card_warp(tmp_path):
    det = build_detector_with_templates(tmp_path)
    big = np.full((600, 600, 3), 40, dtype=np.uint8)
    place(big, make_card_image("7", "S"), 200, 150)
    m = cv2.getRotationMatrix2D((300, 300), 20, 1.0)
    rotated = cv2.warpAffine(big, m, (600, 600), borderValue=(40, 40, 40))
    results = det.detect(rotated)
    assert len(results) == 1
    assert results[0].rank == "7" and results[0].suit == "S"


def test_detect_fixed_roi_assigns_zones(tmp_path):
    det = build_detector_with_templates(tmp_path)
    scene = np.full((720, 1280, 3), 40, dtype=np.uint8)
    roi = ROIConfig.default_fixed(1280, 720)
    roi.min_card_area = 3000
    det.roi = roi
    for slot, rank in (("P2", "Q"), ("B3", "K")):
        x, y, w, h = roi.zones[slot]
        place(scene, make_card_image(rank, "S"), x + 10, y + 5)
    results = det.detect(scene)
    assert {r.slot: r.rank for r in results} == {"P2": "Q", "B3": "K"}


def test_four_point_transform_output_size():
    img = np.zeros((400, 400, 3), dtype=np.uint8)
    warp = vision.four_point_transform(img, [(50, 60), (250, 40), (270, 340), (60, 350)])
    assert warp.shape[:2] == (vision.CARD_H, vision.CARD_W)

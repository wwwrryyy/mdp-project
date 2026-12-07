"""Pure computer-vision functions (PRD §5). No camera, GUI or disk access."""

from dataclasses import dataclass
import math

import cv2
import numpy as np

from .config import Config


_MAX_BORDER_HAND_FRACTION = 0.20
_MAX_INTERIOR_FINGER_AREA_PX = 10000


@dataclass(frozen=True)
class Marker:
    corners: np.ndarray  # (4, 2) float32, ArUco order TL, TR, BR, BL
    perimeter_px: float
    area_px: float
    center: tuple[float, float]


@dataclass(frozen=True)
class Target:
    box: np.ndarray  # (4, 2) float32 rotated-rectangle vertices
    width_px: float  # edge closest to horizontal
    height_px: float  # the other edge
    is_rectified: bool = False


def make_detector(cfg: Config) -> cv2.aruco.ArucoDetector:
    dictionary = cv2.aruco.getPredefinedDictionary(cfg.aruco_dict)
    params = cv2.aruco.DetectorParameters()
    # Sub-pixel corners: the scale depends directly on corner precision.
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return cv2.aruco.ArucoDetector(dictionary, params)


def detect_marker(gray: np.ndarray, detector: cv2.aruco.ArucoDetector, marker_id: int) -> Marker | None:
    """Find marker `marker_id` in an un-blurred grayscale frame."""
    corners, ids, _ = detector.detectMarkers(gray)
    if ids is None:
        return None
    for marker_corners, found_id in zip(corners, ids.flatten()):
        if int(found_id) != marker_id:
            continue
        pts = marker_corners.reshape(4, 2).astype(np.float32)
        perimeter = float(np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1).sum())
        area = float(cv2.contourArea(pts))
        if perimeter <= 1e-6 or area <= 1e-6:
            continue
        cx, cy = pts.mean(axis=0)
        return Marker(pts, perimeter, area, (float(cx), float(cy)))
    return None


def scale_from_marker(marker: Marker, marker_side_cm: float) -> float:
    """Scale Factor in cm per pixel (PRD §5.1)."""
    return 4.0 * marker_side_cm / marker.perimeter_px


def suppress_border_appendages(
    bgr: np.ndarray | None,
    gray: np.ndarray,
    min_area_px: int = 1000,
    marker: Marker | None = None,
) -> np.ndarray:
    """Suppress skin-toned appendages (hands, arms, fingers holding the object).

    Replaces detected skin regions with the estimated background intensity so only
    the rigid solid object is segmented (PRD §4, §5). Never suppresses the reference marker.
    """
    if bgr is None or len(bgr.shape) != 3 or bgr.shape[2] != 3:
        return gray

    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    skin = cv2.inRange(
        ycrcb,
        np.array([0, 133, 77], dtype=np.uint8),
        np.array([255, 173, 127], dtype=np.uint8),
    )
    skin = cv2.morphologyEx(skin, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)))

    # Protect the reference marker area from being suppressed
    if marker is not None:
        cv2.fillPoly(skin, [marker.corners.astype(np.int32)], 0)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(skin)
    h, w = bgr.shape[:2]
    max_border_area = int(_MAX_BORDER_HAND_FRACTION * h * w)
    hand_mask = np.zeros((h, w), dtype=np.uint8)
    for i in range(1, num_labels):
        x, y, bw, bh, area = stats[i]
        touches_border = (x <= 5 or y <= 5 or (x + bw) >= w - 5 or (y + bh) >= h - 5)
        if touches_border and min_area_px <= area <= max_border_area:
            hand_mask[labels == i] = 255
        elif not touches_border and 300 <= area <= _MAX_INTERIOR_FINGER_AREA_PX:
            hand_mask[labels == i] = 255

    if not np.any(hand_mask):
        return gray

    dilated_hand = cv2.dilate(hand_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11)))
    cleaned = gray.copy()
    ys, xs = np.where(dilated_hand > 0)
    pad = 12
    x0, x1 = max(0, int(xs.min()) - pad), min(w, int(xs.max()) + pad + 1)
    y0, y1 = max(0, int(ys.min()) - pad), min(h, int(ys.max()) + pad + 1)
    cleaned[y0:y1, x0:x1] = cv2.inpaint(
        gray[y0:y1, x0:x1], dilated_hand[y0:y1, x0:x1], 5, cv2.INPAINT_TELEA
    )
    return cleaned


def segment(blurred: np.ndarray, canny_low: int, canny_high: int, close_kernel: int) -> np.ndarray:
    """Canny edges followed by morphological closing (PRD §5.2 steps 2-3)."""
    edges = cv2.Canny(blurred, canny_low, canny_high)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (close_kernel, close_kernel))
    return cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)


def find_target(
    mask: np.ndarray, min_area_px: float, marker: Marker | None, card_ratio: float
) -> np.ndarray | None:
    """Target object contour (PRD §5.2 steps 4-6).

    Rejects contours that serve only as a marker card/phone (`< card_ratio * marker.area_px`).
    When both a separate target contour and a marker-enclosing contour exist, picks the
    larger one so a separate object is never hijacked by a large marker carrier.
    """
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    enclosing_best, enclosing_area = None, 0.0
    separate_best, separate_area = None, 0.0

    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_area_px:
            continue
        contains_marker = (
            marker is not None
            and cv2.pointPolygonTest(contour, marker.center, False) >= 0
        )
        if contains_marker:
            if area >= card_ratio * marker.area_px and area > enclosing_area:
                enclosing_best, enclosing_area = contour, area
        elif area > separate_area:
            separate_best, separate_area = contour, area

    if separate_best is not None and enclosing_best is not None:
        return separate_best if separate_area >= enclosing_area else enclosing_best
    return enclosing_best if enclosing_best is not None else separate_best


def compute_marker_tilt(marker: Marker, canonical_side_px: float | None = None) -> float:
    """Estimate out-of-plane tilt angle in degrees via center Jacobian singular values."""
    del canonical_side_px  # Scale-invariant ratio avoids distance dependency.
    pts = marker.corners
    vx = 0.5 * ((pts[1] - pts[0]) + (pts[2] - pts[3]))
    vy = 0.5 * ((pts[3] - pts[0]) + (pts[2] - pts[1]))
    sv = np.linalg.svd(np.column_stack([vx, vy]), compute_uv=False)
    if sv[0] <= 1e-6:
        return 0.0
    ratio = max(0.0, min(1.0, float(sv[1] / sv[0])))
    return math.degrees(math.acos(ratio))


def marker_rectification_homography(
    marker: Marker, marker_side_cm: float, canonical_px_per_cm: float
) -> np.ndarray:
    """Homography mapping marker corners to an orthogonal canonical square."""
    side_px = float(marker_side_cm * canonical_px_per_cm)
    canon = np.array(
        [[0.0, 0.0], [side_px, 0.0], [side_px, side_px], [0.0, side_px]],
        dtype=np.float32,
    )
    return cv2.getPerspectiveTransform(marker.corners.astype(np.float32), canon)


def _project_points(pts_2d: np.ndarray, homography: np.ndarray) -> tuple[np.ndarray, float]:
    """Project 2D points through `homography`, returning (xy_points, min_depth)."""
    pts = pts_2d.reshape(-1, 2).astype(np.float32)
    homog = np.hstack([pts, np.ones((len(pts), 1), dtype=np.float32)])
    proj = (homography @ homog.T).T
    min_w = float(proj[:, 2].min()) if len(proj) else 0.0
    if min_w <= 1e-6:
        return np.empty((0, 2), dtype=np.float32), min_w
    return (proj[:, :2] / proj[:, 2:3]).astype(np.float32), min_w


def rectify_measurement_plane(
    frame: np.ndarray, marker: Marker, cfg: Config
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute bounded planar rectification homography, warped frame, and tilt angle."""
    tilt_deg = compute_marker_tilt(marker)
    h0 = marker_rectification_homography(marker, cfg.marker_side_cm, cfg.canonical_px_per_cm)
    h, w = frame.shape[:2]
    frame_corners = np.array(
        [[0.0, 0.0], [float(w), 0.0], [float(w), float(h)], [0.0, float(h)]],
        dtype=np.float32,
    )
    warped_corners, min_w = _project_points(frame_corners, h0)
    if min_w <= 0.15:
        return frame.copy(), np.eye(3, dtype=np.float64), tilt_deg
    min_x, min_y = float(warped_corners[:, 0].min()), float(warped_corners[:, 1].min())
    max_x, max_y = float(warped_corners[:, 0].max()), float(warped_corners[:, 1].max())
    out_w = int(math.ceil(max_x - min_x))
    out_h = int(math.ceil(max_y - min_y))
    if out_w <= 0 or out_h <= 0 or out_w > 2400 or out_h > 1600:
        return frame.copy(), np.eye(3, dtype=np.float64), tilt_deg

    trans = np.array([[1.0, 0.0, -min_x], [0.0, 1.0, -min_y], [0.0, 0.0, 1.0]], dtype=np.float64)
    homography = trans @ h0
    rectified = cv2.warpPerspective(frame, homography, (out_w, out_h))
    return rectified, homography, tilt_deg


def rectify_target_crop(
    frame: np.ndarray,
    target_box: np.ndarray,
    homography: np.ndarray,
    out_size: int = 160,
    pad_px: int = 16,
) -> np.ndarray | None:
    """Warp the target region via `homography` into a square PiP thumbnail."""
    pts = target_box.reshape(-1, 1, 2).astype(np.float32)
    warped = cv2.perspectiveTransform(pts, homography).reshape(-1, 2)
    if not np.isfinite(warped).all():
        return None
    min_x, min_y = float(warped[:, 0].min()) - pad_px, float(warped[:, 1].min()) - pad_px
    max_x, max_y = float(warped[:, 0].max()) + pad_px, float(warped[:, 1].max()) + pad_px
    span = max(max_x - min_x, max_y - min_y, 1.0)
    scale = float(out_size) / span
    cx, cy = (min_x + max_x) / 2.0, (min_y + max_y) / 2.0
    fit = np.array(
        [
            [scale, 0.0, out_size / 2.0 - scale * cx],
            [0.0, scale, out_size / 2.0 - scale * cy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return cv2.warpPerspective(frame, fit @ homography, (out_size, out_size))


def _tilt(edge: np.ndarray) -> float:
    """Angle of an edge away from horizontal, in [0, pi/2]."""
    return math.atan2(abs(float(edge[1])), abs(float(edge[0])))


def _target_from_edges(
    box: np.ndarray,
    edge0: np.ndarray,
    edge1: np.ndarray,
    len0: float,
    len1: float,
    is_rectified: bool,
) -> Target:
    if _tilt(edge0) <= _tilt(edge1):
        return Target(box, len0, len1, is_rectified=is_rectified)
    return Target(box, len1, len0, is_rectified=is_rectified)


def measure(contour: np.ndarray, homography: np.ndarray | None = None) -> Target:
    """Rotated rectangle; Width is the edge closest to horizontal (PRD §5.3).

    When `homography` is provided, computes edge lengths in canonical rectified space
    while mapping `Target.box` back to camera coordinates for boundary/HUD checks.
    """
    if homography is not None:
        rect_xy, min_w = _project_points(contour, homography)
        if len(rect_xy) >= 3 and min_w > 1e-4:
            rect_box = cv2.boxPoints(cv2.minAreaRect(rect_xy.reshape(-1, 1, 2))).astype(np.float32)
            try:
                h_inv = np.linalg.inv(homography)
            except np.linalg.LinAlgError:
                h_inv = None
            if h_inv is not None:
                cam_box = cv2.perspectiveTransform(rect_box.reshape(-1, 1, 2), h_inv).reshape(4, 2)
                re0, re1 = rect_box[1] - rect_box[0], rect_box[2] - rect_box[1]
                ce0, ce1 = cam_box[1] - cam_box[0], cam_box[2] - cam_box[1]
                return _target_from_edges(
                    cam_box.astype(np.float32),
                    ce0,
                    ce1,
                    float(np.linalg.norm(re0)),
                    float(np.linalg.norm(re1)),
                    is_rectified=True,
                )

    box = cv2.boxPoints(cv2.minAreaRect(contour)).astype(np.float32)
    e0, e1 = box[1] - box[0], box[2] - box[1]
    return _target_from_edges(
        box, e0, e1, float(np.linalg.norm(e0)), float(np.linalg.norm(e1)), is_rectified=False
    )


def is_clipped(points: np.ndarray, frame_shape: tuple, margin: int) -> bool:
    """True if any point lies within `margin` px of the frame edge."""
    h, w = frame_shape[:2]
    xs, ys = points[:, 0], points[:, 1]
    return bool(
        (xs <= margin).any() or (ys <= margin).any()
        or (xs >= w - 1 - margin).any() or (ys >= h - 1 - margin).any()
    )


def guide_rect(frame_shape: tuple, fraction: float) -> tuple[int, int, int, int]:
    """(x0, y0, x1, y1) of the central Guide Box."""
    h, w = frame_shape[:2]
    mx, my = w * (1 - fraction) / 2, h * (1 - fraction) / 2
    return int(round(mx)), int(round(my)), int(round(w - mx)), int(round(h - my))


def inside_guide(points: np.ndarray, frame_shape: tuple, fraction: float) -> bool:
    """True if every point lies inside the Guide Box."""
    x0, y0, x1, y1 = guide_rect(frame_shape, fraction)
    xs, ys = points[:, 0], points[:, 1]
    return bool((xs >= x0).all() and (xs <= x1).all() and (ys >= y0).all() and (ys <= y1).all())

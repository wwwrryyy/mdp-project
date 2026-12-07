"""Perspective rectification, tilt estimation, and stability auto-capture tests (ADR 0001)."""

import cv2
import numpy as np
import pytest

from measure_engine import vision
from measure_engine.app import validate_save_gate
from measure_engine.config import Config
from measure_engine.tracker import CalibrationStatus, DimensionSmoother
from tests.conftest import FRAME_SHAPE, _marker_tile, _paste, make_scene, run_pipeline


def _warp_tilted_scene(img: np.ndarray, pitch_deg: float, yaw_deg: float = 0.0) -> np.ndarray:
    """Apply a realistic 3D planar homography around the frame center."""
    h, w = img.shape[:2]
    f, cx, cy = 1100.0, w / 2.0, h / 2.0
    rx, ry = np.radians(pitch_deg), np.radians(yaw_deg)
    rot_x = np.array(
        [[1.0, 0.0, 0.0], [0.0, np.cos(rx), -np.sin(rx)], [0.0, np.sin(rx), np.cos(rx)]]
    )
    rot_y = np.array(
        [[np.cos(ry), 0.0, np.sin(ry)], [0.0, 1.0, 0.0], [-np.sin(ry), 0.0, np.cos(ry)]]
    )
    rot = rot_y @ rot_x
    k = np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]])
    trans = (np.eye(3) - rot) @ np.array([[0.0], [0.0], [f]])
    norm = np.array([[0.0, 0.0, 1.0]])
    homography = k @ (rot + (trans @ norm) / f) @ np.linalg.inv(k)
    return cv2.warpPerspective(img, homography, (w, h), borderValue=(30, 30, 30))


def test_compute_marker_tilt_scale_and_rotation_invariant():
    pts_flat = np.array([[0, 0], [100, 0], [100, 100], [0, 100]], dtype=np.float32)
    m_flat = vision.Marker(pts_flat, 400.0, 10000.0, (50.0, 50.0))
    assert vision.compute_marker_tilt(m_flat) == pytest.approx(0.0, abs=0.5)

    # Distance scaled (50 px instead of 100 px) must still be ~0 deg
    m_small = vision.Marker(pts_flat * 0.5, 200.0, 2500.0, (25.0, 25.0))
    assert vision.compute_marker_tilt(m_small) == pytest.approx(0.0, abs=0.5)

    # 90 deg in-plane rotation remains ~0 deg out-of-plane tilt
    pts_rot90 = np.array([[100, 0], [100, 100], [0, 100], [0, 0]], dtype=np.float32)
    m_rot90 = vision.Marker(pts_rot90, 400.0, 10000.0, (50.0, 50.0))
    assert vision.compute_marker_tilt(m_rot90) == pytest.approx(0.0, abs=0.5)

    # Foreshortened vertically by cos(30 deg)
    pts_30 = np.array([[0, 0], [100, 0], [100, 86.6025], [0, 86.6025]], dtype=np.float32)
    m_30 = vision.Marker(pts_30, 373.205, 8660.25, (50.0, 43.3))
    assert vision.compute_marker_tilt(m_30) == pytest.approx(30.0, abs=0.5)


@pytest.mark.parametrize("pitch_deg", [0, 15, 30, 35])
def test_perspective_rectification_across_tilts(pitch_deg: int):
    flat = make_scene((20, 15), marker="card", card_center=(280, 360))
    tilted = _warp_tilted_scene(flat, pitch_deg=float(pitch_deg))
    marker, scale, target = run_pipeline(tilted)
    assert marker is not None
    assert scale == pytest.approx(0.05, abs=1e-6)
    assert target is not None
    dims = sorted([target.width_px * scale, target.height_px * scale])
    assert dims[0] == pytest.approx(15.0, abs=0.5)
    assert dims[1] == pytest.approx(20.0, abs=0.5)


def test_rotated_marker_on_tilted_plane_preserves_horizontal_width():
    cfg = Config()
    flat = np.full(FRAME_SHAPE, 30, np.uint8)
    cv2.rectangle(flat, (640 - 200, 360 - 100), (640 + 200, 360 + 100), (200, 200, 200), -1)
    tile = np.rot90(_marker_tile(cfg, quiet_zone_px=20), 1)
    _paste(flat, tile, (280, 360))

    tilted = _warp_tilted_scene(flat, pitch_deg=25.0)
    _, scale, target = run_pipeline(tilted, cfg)
    assert target is not None
    assert target.width_px * scale == pytest.approx(20.0, abs=0.5)
    assert target.height_px * scale == pytest.approx(10.0, abs=0.5)


def test_rectify_measurement_plane_and_pip_crop():
    cfg = Config()
    tilted = _warp_tilted_scene(make_scene((20, 15), marker="card"), pitch_deg=25.0)
    marker, _, target = run_pipeline(tilted, cfg)
    assert marker is not None and target is not None

    rectified, homography, tilt_deg = vision.rectify_measurement_plane(tilted, marker, cfg)
    assert rectified.ndim == 3 and rectified.shape[0] > 0 and rectified.shape[1] > 0
    assert homography.shape == (3, 3)
    assert 15.0 <= tilt_deg <= 40.0

    crop = vision.rectify_target_crop(tilted, target.box, homography, out_size=160)
    assert crop is not None
    assert crop.shape == (160, 160, 3)


def test_save_gate_blocks_steep_tilt_and_swapping():
    ok, reason = validate_save_gate(
        CalibrationStatus.CALIBRATED,
        target_present=True,
        target_clipped=False,
        outside_guide=False,
        tilt_deg=50.0,
        max_tilt_deg=45.0,
    )
    assert not ok
    assert reason == "TILT TOO STEEP"

    ok, reason = validate_save_gate(
        CalibrationStatus.CALIBRATED,
        target_present=True,
        target_clipped=False,
        outside_guide=False,
        is_swapping=True,
    )
    assert not ok
    assert reason == "STABILIZING OBJECT SWAP"


def test_smoother_stability_autocapture_lifecycle():
    smoother = DimensionSmoother(
        alpha=0.2, stability_tolerance_cm=0.3, auto_capture_frames=5
    )
    assert smoother.stability_progress == 0.0
    assert not smoother.is_auto_capture_ready

    for i in range(1, 5):
        smoother.update((10.0, 20.0))
        assert smoother.stable_frames == i
        assert not smoother.is_auto_capture_ready

    smoother.update((10.1, 20.0))
    assert smoother.stable_frames == 5
    assert smoother.is_auto_capture_ready
    assert smoother.stability_progress == pytest.approx(1.0)

    # Reset stability clears countdown without forgetting smoothed reading
    smoother.reset_stability()
    assert smoother.stable_frames == 0
    assert smoother.smoothed is not None

    # Swap jump marks is_swapping=True and clears stability
    smoother.update((25.0, 30.0))
    assert smoother.is_swapping
    assert smoother.stable_frames == 0

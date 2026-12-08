"""Regression tests for bugs identified during deep analysis."""

from pathlib import Path
import cv2
import numpy as np
import pytest

from measure_engine import app as app_mod
from measure_engine.config import Config
from measure_engine.hud import ViewState, render
from measure_engine.recorder import Recorder
from measure_engine.tracker import CalibrationStatus
from tests.conftest import CENTER, FRAME_SHAPE, _marker_tile, _paste, make_scene, run_pipeline


def _draw_phone_with_marker(
    img: np.ndarray,
    cfg: Config,
    center: tuple[int, int] = (250, 360),
    half_size_px: tuple[int, int] = (75, 150),
) -> None:
    """Draw a 7.5x15 cm smartphone body displaying ArUco ID 0."""
    hw, hh = half_size_px
    cv2.rectangle(img, (center[0] - hw, center[1] - hh), (center[0] + hw, center[1] + hh), (20, 20, 20), -1)
    cv2.rectangle(img, (center[0] - hw, center[1] - hh), (center[0] + hw, center[1] + hh), (180, 180, 180), 2)
    _paste(img, _marker_tile(cfg, quiet_zone_px=15), center)


def test_phone_marker_carrier_with_box_selects_box():
    cfg = Config()
    img = make_scene((25, 15), marker=None)
    _draw_phone_with_marker(img, cfg)

    marker, scale, target = run_pipeline(img, cfg)
    assert marker is not None
    assert target is not None
    dims = sorted([target.width_px * scale, target.height_px * scale])
    assert dims[0] == pytest.approx(15.0, abs=0.5)
    assert dims[1] == pytest.approx(25.0, abs=0.5)


def test_phone_marker_carrier_alone_returns_none():
    cfg = Config()
    img = make_scene(None, marker=None)
    _draw_phone_with_marker(img, cfg)

    marker, _, target = run_pipeline(img, cfg)
    assert marker is not None
    assert target is None


def test_large_marker_carrier_loses_to_larger_separate_target():
    cfg = Config()
    img = make_scene((25, 15), marker=None)
    # Oversized 12x16 cm tablet carrier (>5.6x marker area) next to 25x15 cm box
    _draw_phone_with_marker(img, cfg, center=(240, 360), half_size_px=(120, 160))

    marker, scale, target = run_pipeline(img, cfg)
    assert marker is not None
    assert target is not None
    dims = sorted([target.width_px * scale, target.height_px * scale])
    assert dims[0] == pytest.approx(15.0, abs=0.5)
    assert dims[1] == pytest.approx(25.0, abs=0.5)


@pytest.mark.parametrize("size_cm", [(10, 10), (8, 8)])
def test_cardboard_box_not_erased_by_skin_suppression(size_cm: tuple[int, int]):
    cfg = Config()
    img = make_scene(None, marker="card", card_center=(250, 360))
    hw = int(size_cm[0] * 20 / 2)
    hh = int(size_cm[1] * 20 / 2)
    cv2.rectangle(
        img,
        (CENTER[0] - hw, CENTER[1] - hh),
        (CENTER[0] + hw, CENTER[1] + hh),
        (110, 150, 190),
        -1,
    )

    marker, scale, target = run_pipeline(img, cfg)
    assert marker is not None
    assert target is not None
    assert target.width_px * scale == pytest.approx(size_cm[0], abs=0.5)
    assert target.height_px * scale == pytest.approx(size_cm[1], abs=0.5)


def test_hand_over_split_background_no_false_edges():
    cfg = Config()
    img = np.full(FRAME_SHAPE, 30, np.uint8)
    img[:, 1000:] = 180
    cv2.rectangle(img, (640 - 250, 360 - 150), (640 + 250, 360 + 150), (250, 250, 250), -1)
    _paste(img, _marker_tile(cfg, quiet_zone_px=10), (640, 360))
    arm_pts = np.array([[740, 410], [800, 440], [1275, 715], [1220, 715], [720, 450]], dtype=np.int32)
    cv2.fillPoly(img, [arm_pts], (120, 160, 220))

    marker, scale, target = run_pipeline(img, cfg)
    assert marker is not None
    assert target is not None
    dims = sorted([target.width_px * scale, target.height_px * scale])
    assert dims[0] == pytest.approx(15.0, abs=0.5)
    assert dims[1] == pytest.approx(25.0, abs=0.5)


def test_skin_wall_background_exceeding_cap_ignored():
    cfg = Config()
    # Left 35% of frame is skin-colored wall (>20% cap); target box sits at center
    img = np.full(FRAME_SHAPE, 30, np.uint8)
    img[:, :450] = (120, 160, 220)
    cv2.rectangle(img, (640 - 150, 360 - 100), (640 + 150, 360 + 100), (240, 240, 240), -1)
    _paste(img, _marker_tile(cfg, quiet_zone_px=10), (640, 360))

    marker, scale, target = run_pipeline(img, cfg)
    assert marker is not None
    assert target is not None
    assert target.width_px * scale == pytest.approx(15.0, abs=0.5)
    assert target.height_px * scale == pytest.approx(10.0, abs=0.5)


def test_hud_uncalibrated_readout_dimmed_and_actual_resolution(monkeypatch: pytest.MonkeyPatch):
    cfg = Config(frame_height=720)
    frame_480 = np.full((480, 854, 3), 40, dtype=np.uint8)
    calls: list[str] = []

    orig_put_text = cv2.putText

    def spy_put_text(img, text, org, fontFace, fontScale, color, *args, **kwargs):
        calls.append(text)
        if text.startswith("W x H:"):
            # Must be dimmed when UNCALIBRATED even if target_present is True
            assert color == (160, 160, 160)
        return orig_put_text(img, text, org, fontFace, fontScale, color, *args, **kwargs)

    monkeypatch.setattr(cv2, "putText", spy_put_text)
    state = ViewState(
        marker=None,
        scale=None,
        status=CalibrationStatus.UNCALIBRATED,
        target_present=True,
        smoothed_dims=(20.0, 10.0),
        is_swapping=True,
        tilt_deg=50.0,
    )
    render(frame_480, state, cfg)

    assert any(t.startswith("480p |") for t in calls)
    assert "LOCKED [S TO SAVE]" not in calls
    assert any("TILT TOO STEEP" in t for t in calls)


def test_recorder_raises_if_imwrite_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    csv_file = tmp_path / "measurements.csv"
    captures_dir = tmp_path / "captures"
    recorder = Recorder(csv_path=csv_file, captures_dir=captures_dir)

    monkeypatch.setattr(cv2, "imwrite", lambda *_args, **_kwargs: False)
    with pytest.raises(OSError):
        recorder.save(
            np.zeros((50, 50, 3), dtype=np.uint8),
            10.0,
            20.0,
            200.0,
            400.0,
            0.05,
            CalibrationStatus.CALIBRATED,
        )
    assert not csv_file.exists()


def test_app_run_autocapture_swap_guard_and_csv_consistency(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cfg = Config(
        csv_path=str(tmp_path / "measurements.csv"),
        captures_dir=str(tmp_path / "captures"),
        auto_capture_enabled=True,
        auto_capture_hold_sec=0.1,
        target_fps=30,  # 3 stable frames required
        swap_jump_frames=5,
        scale_cache_frames=2,
    )

    frame_big = make_scene((25, 15), marker="card", card_center=(300, 360))
    frame_small = make_scene((10, 10), marker="card", card_center=(300, 360))
    # Build an uncalibrated phone-only frame where marker was previously seen
    frame_phone_only = make_scene(None, marker=None)
    _draw_phone_with_marker(frame_phone_only, cfg, center=(300, 360))

    # 3 big frames (triggers auto-capture), then 2 small frames (pressed 's' while swapping -> blocked!),
    # then 3 frames with no marker so cache expires to UNCALIBRATED, then exit.
    frame_no_marker = make_scene((25, 15), marker=None)
    frames = (
        [frame_big] * 3
        + [frame_small] * 2
        + [frame_no_marker] * 4
    )
    keys = [-1, -1, -1, -1, ord("s"), -1, -1, -1, -1]

    class FakeCap:
        def __init__(self):
            self.idx = 0

        def isOpened(self):
            return True

        def get(self, _prop):
            return 30.0

        def read(self):
            if self.idx >= len(frames):
                return False, None
            f = frames[self.idx]
            self.idx += 1
            return True, f

        def release(self):
            pass

    key_iter = iter(keys)
    monkeypatch.setattr(app_mod, "create_windows", lambda _cfg: None)
    monkeypatch.setattr(cv2, "imshow", lambda *_args: None)
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *_args: 1.0)
    monkeypatch.setattr(cv2, "waitKey", lambda _ms: next(key_iter, ord("q")))

    app_mod.run(cap=FakeCap(), cfg=cfg)

    lines = (tmp_path / "measurements.csv").read_text(encoding="utf-8").splitlines()
    # Exactly 1 auto-capture row; the 's' press during frame 2 of swap must be rejected!
    assert len(lines) == 2
    row = lines[1].split(",")
    w_cm, h_cm, w_px, h_px, scale = map(float, (row[1], row[2], row[4], row[5], row[6]))
    assert w_cm == pytest.approx(25.0, abs=0.5)
    assert h_cm == pytest.approx(15.0, abs=0.5)
    assert w_px * scale == pytest.approx(w_cm, abs=0.05)
    assert h_px * scale == pytest.approx(h_cm, abs=0.05)
    assert len(list((tmp_path / "captures").glob("*.png"))) == 1


def test_measure_horizon_fallback_preserves_camera_scale(monkeypatch: pytest.MonkeyPatch):
    cfg = Config()
    img = make_scene((20, 15), marker="card", card_center=(280, 360))
    from measure_engine import vision

    # Force a homography whose projective denominator puts the target contour behind horizon
    horizon_h = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-0.01, 0.0, 1.0]], dtype=np.float64)
    monkeypatch.setattr(vision, "marker_rectification_homography", lambda *_args: horizon_h)

    marker, scale, target = run_pipeline(img, cfg)
    assert marker is not None
    assert target is not None
    assert target.is_rectified is False
    # Must match raw camera scale (from marker perimeter), not 1/20 if marker differed, and
    # target measurements in camera pixels must reconstruct exact box size with returned scale.
    assert scale == pytest.approx(vision.scale_from_marker(marker, cfg.marker_side_cm))
    assert target.width_px * scale == pytest.approx(20.0, abs=0.5)
    assert target.height_px * scale == pytest.approx(15.0, abs=0.5)


def test_app_run_handles_save_oserror_without_crashing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cfg = Config(
        csv_path=str(tmp_path / "measurements.csv"),
        captures_dir=str(tmp_path / "captures"),
        auto_capture_enabled=True,
        auto_capture_hold_sec=0.1,
        target_fps=30,
    )
    frame_big = make_scene((25, 15), marker="card", card_center=(300, 360))
    frames = [frame_big] * 4

    class FakeCap:
        def __init__(self):
            self.idx = 0

        def isOpened(self):
            return True

        def get(self, _prop):
            return 30.0

        def read(self):
            if self.idx >= len(frames):
                return False, None
            f = frames[self.idx]
            self.idx += 1
            return True, f

        def release(self):
            pass

    orig_imwrite = cv2.imwrite
    attempts = {"count": 0}

    def flaky_imwrite(path, img):
        attempts["count"] += 1
        if attempts["count"] == 1:
            return False
        return orig_imwrite(path, img)

    monkeypatch.setattr(cv2, "imwrite", flaky_imwrite)
    monkeypatch.setattr(app_mod, "create_windows", lambda _cfg: None)
    monkeypatch.setattr(cv2, "imshow", lambda *_args: None)
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *_args: 1.0)
    monkeypatch.setattr(cv2, "waitKey", lambda _ms: -1)

    # First auto-capture attempt fails on frame 3; loop must stay alive and succeed on frame 4.
    app_mod.run(cap=FakeCap(), cfg=cfg)

    assert attempts["count"] == 2
    lines = (tmp_path / "measurements.csv").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert len(list((tmp_path / "captures").glob("*.png"))) == 1


def test_app_run_exits_on_window_close_before_reopening_imshow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cfg = Config(
        csv_path=str(tmp_path / "measurements.csv"),
        captures_dir=str(tmp_path / "captures"),
        auto_capture_enabled=False,
    )
    frame = np.full(FRAME_SHAPE, 30, dtype=np.uint8)

    class InfiniteCap:
        def __init__(self):
            self.reads = 0

        def isOpened(self):
            return True

        def get(self, _prop):
            return 30.0

        def read(self):
            self.reads += 1
            return True, frame

        def release(self):
            pass

    events: list[str] = []

    def fake_imshow(name, _img):
        events.append(f"imshow:{name}")

    def fake_wait_key(_ms):
        events.append("waitKey")
        return -1

    def fake_get_prop(*_args):
        events.append("getProp")
        # Close clicked during frame 1's waitKey
        return 0.0

    monkeypatch.setattr(app_mod, "create_windows", lambda _cfg: None)
    monkeypatch.setattr(cv2, "imshow", fake_imshow)
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)
    monkeypatch.setattr(cv2, "waitKey", fake_wait_key)
    monkeypatch.setattr(cv2, "getWindowProperty", fake_get_prop)

    cap = InfiniteCap()
    app_mod.run(cap=cap, cfg=cfg)

    assert cap.reads == 1
    assert events == [f"imshow:{app_mod.WINDOW_DASHBOARD}", "waitKey", "getProp"]

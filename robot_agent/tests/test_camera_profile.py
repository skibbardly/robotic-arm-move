"""Camera manager: strict profile enforcement, diagnostics, no 640x480 fallback."""

from __future__ import annotations

from pathlib import Path

import pytest

from camera_manager import (
    BACKEND_CODES,
    CAP_PROP_FOURCC,
    CAP_PROP_FPS,
    CAP_PROP_FRAME_HEIGHT,
    CAP_PROP_FRAME_WIDTH,
    CameraManager,
    CameraOpenError,
    CameraProfile,
    CameraProfileError,
    fourcc_to_int,
    int_to_fourcc,
)
from tests.mocks import FakeCv2, FakeVideoCapture

PROFILE = CameraProfile(
    name="front",
    index=1,
    width=1920,
    height=1080,
    fps=30,
    fourcc="MJPG",
    backend="DSHOW",
    color_mode="RGB",
)


def good_capture() -> FakeVideoCapture:
    return FakeVideoCapture(
        actual={
            CAP_PROP_FRAME_WIDTH: 1920,
            CAP_PROP_FRAME_HEIGHT: 1080,
            CAP_PROP_FPS: 30,
            CAP_PROP_FOURCC: fourcc_to_int("MJPG"),
        }
    )


def fallback_capture() -> FakeVideoCapture:
    """Simulates the classic Windows silent fallback to 640x480."""
    capture = FakeVideoCapture(
        honor_requests=False,
        actual={
            CAP_PROP_FRAME_WIDTH: 640,
            CAP_PROP_FRAME_HEIGHT: 480,
            CAP_PROP_FPS: 30,
            CAP_PROP_FOURCC: fourcc_to_int("MJPG"),
        },
    )
    return capture


def test_fourcc_roundtrip() -> None:
    assert int_to_fourcc(fourcc_to_int("MJPG")) == "MJPG"
    with pytest.raises(ValueError):
        fourcc_to_int("TOOLONG")


def test_open_uses_dshow_backend_and_requests_profile() -> None:
    cv2 = FakeCv2(good_capture())
    manager = CameraManager(PROFILE, cv2_module=cv2)
    manager.open()
    assert cv2.captures_created == [(1, BACKEND_CODES["DSHOW"])]
    set_props = dict(cv2.capture.set_calls)
    assert set_props[CAP_PROP_FRAME_WIDTH] == 1920
    assert set_props[CAP_PROP_FRAME_HEIGHT] == 1080
    assert set_props[CAP_PROP_FPS] == 30
    assert set_props[CAP_PROP_FOURCC] == fourcc_to_int("MJPG")
    manager.release()
    assert cv2.capture.released


def test_silent_640x480_fallback_is_rejected() -> None:
    """Never silently fall back to 640x480 when a larger profile was requested."""
    cv2 = FakeCv2(fallback_capture())
    manager = CameraManager(PROFILE, cv2_module=cv2)
    with pytest.raises(CameraProfileError, match="640x480"):
        manager.open()
    assert cv2.capture.released  # released even on failure
    assert not manager.is_open


VGA_PROFILE = CameraProfile(
    name="front",
    index=1,
    width=640,
    height=480,
    fps=30,
    fourcc="MJPG",
    backend="DSHOW",
    color_mode="RGB",
)


def test_explicitly_requested_640x480_is_accepted() -> None:
    """640x480 is only forbidden as a *fallback*; a natively-VGA camera whose
    configured profile IS 640x480 must open normally."""
    cv2 = FakeCv2(
        FakeVideoCapture(
            actual={
                CAP_PROP_FRAME_WIDTH: 640,
                CAP_PROP_FRAME_HEIGHT: 480,
                CAP_PROP_FPS: 30,
                CAP_PROP_FOURCC: fourcc_to_int("MJPG"),
            }
        )
    )
    manager = CameraManager(VGA_PROFILE, cv2_module=cv2)
    manager.open()
    assert manager.is_open
    manager.release()


def test_requested_640x480_still_verified_strictly() -> None:
    """Even with a VGA profile, a driver delivering a different resolution fails."""
    capture = FakeVideoCapture(
        honor_requests=False,
        actual={
            CAP_PROP_FRAME_WIDTH: 352,
            CAP_PROP_FRAME_HEIGHT: 288,
            CAP_PROP_FPS: 30,
            CAP_PROP_FOURCC: fourcc_to_int("MJPG"),
        },
    )
    cv2 = FakeCv2(capture)
    manager = CameraManager(VGA_PROFILE, cv2_module=cv2)
    with pytest.raises(CameraProfileError, match="352x288"):
        manager.open()
    assert cv2.capture.released


def test_diagnostic_passes_for_native_vga_camera(tmp_path: Path) -> None:
    cv2 = FakeCv2(
        FakeVideoCapture(
            actual={
                CAP_PROP_FRAME_WIDTH: 640,
                CAP_PROP_FRAME_HEIGHT: 480,
                CAP_PROP_FPS: 30,
                CAP_PROP_FOURCC: fourcc_to_int("MJPG"),
            }
        )
    )
    manager = CameraManager(VGA_PROFILE, snapshot_dir=tmp_path, cv2_module=cv2)
    result = manager.diagnose(min_frames=10)
    assert result.ok
    assert result.actual_width == 640 and result.actual_height == 480
    assert result.snapshot_path is not None


def test_wrong_fps_rejected() -> None:
    capture = good_capture()
    capture.honor_requests = False
    capture.props[CAP_PROP_FPS] = 5
    cv2 = FakeCv2(capture)
    manager = CameraManager(PROFILE, cv2_module=cv2)
    with pytest.raises(CameraProfileError, match="fps"):
        manager.open()


def test_wrong_fourcc_rejected() -> None:
    capture = good_capture()
    capture.honor_requests = False
    capture.props[CAP_PROP_FOURCC] = fourcc_to_int("YUY2")
    cv2 = FakeCv2(capture)
    manager = CameraManager(PROFILE, cv2_module=cv2)
    with pytest.raises(CameraProfileError, match="fourcc"):
        manager.open()


def test_unopenable_camera_raises() -> None:
    cv2 = FakeCv2(FakeVideoCapture(opened=False))
    manager = CameraManager(PROFILE, cv2_module=cv2)
    with pytest.raises(CameraOpenError, match="Could not open camera index 1"):
        manager.open()
    assert cv2.capture.released


def test_diagnostic_pass_captures_frames_and_snapshot(tmp_path: Path) -> None:
    cv2 = FakeCv2(good_capture())
    manager = CameraManager(PROFILE, snapshot_dir=tmp_path, cv2_module=cv2)
    result = manager.diagnose(min_frames=10)
    assert result.ok
    assert result.frames_captured == 10
    assert result.actual_width == 1920
    assert result.actual_height == 1080
    assert result.actual_fourcc == "MJPG"
    assert result.snapshot_path is not None
    assert cv2.imwrite_calls == [result.snapshot_path]
    assert cv2.capture.released  # always released in finally
    assert any("PASS" in m for m in result.messages)


def test_diagnostic_rejects_silent_resolution_fallback(tmp_path: Path) -> None:
    cv2 = FakeCv2(fallback_capture())
    manager = CameraManager(PROFILE, snapshot_dir=tmp_path, cv2_module=cv2)
    result = manager.diagnose()
    assert not result.ok
    assert any("640x480" in m for m in result.messages)
    assert any("FAIL" in m for m in result.messages)
    assert cv2.capture.released
    assert cv2.imwrite_calls == []  # no snapshot saved for a rejected profile


def test_diagnostic_reports_requested_and_actual_values(tmp_path: Path) -> None:
    cv2 = FakeCv2(good_capture())
    manager = CameraManager(PROFILE, snapshot_dir=tmp_path, cv2_module=cv2)
    result = manager.diagnose()
    joined = "\n".join(result.messages)
    assert "Requested profile" in joined and "1920x1080" in joined
    assert "Actual profile" in joined and "MJPG" in joined


def test_diagnostic_fails_when_frames_cannot_be_read(tmp_path: Path) -> None:
    capture = good_capture()
    capture.read_ok = False
    cv2 = FakeCv2(capture)
    manager = CameraManager(PROFILE, snapshot_dir=tmp_path, cv2_module=cv2)
    result = manager.diagnose()
    assert not result.ok
    assert any("could not be read" in m for m in result.messages)
    assert cv2.capture.released


def test_optional_high_fps_profile(tmp_path: Path) -> None:
    alt = CameraProfile(
        name="front", index=1, width=1280, height=720, fps=60, fourcc="MJPG", backend="DSHOW"
    )
    cv2 = FakeCv2(
        FakeVideoCapture(
            actual={
                CAP_PROP_FRAME_WIDTH: 1280,
                CAP_PROP_FRAME_HEIGHT: 720,
                CAP_PROP_FPS: 60,
                CAP_PROP_FOURCC: fourcc_to_int("MJPG"),
            }
        )
    )
    manager = CameraManager(alt, snapshot_dir=tmp_path, cv2_module=cv2)
    result = manager.diagnose(profile=alt)
    assert result.ok
    assert result.actual_width == 1280 and result.actual_fps == 60


def test_snapshot_saves_full_resolution_jpg(tmp_path: Path) -> None:
    cv2 = FakeCv2(good_capture())
    manager = CameraManager(PROFILE, snapshot_dir=tmp_path, cv2_module=cv2)
    path = manager.capture_snapshot()
    assert path.endswith(".jpg")
    assert cv2.imwrite_calls == [path]
    assert cv2.capture.released


def test_recorded_and_rollout_profiles_must_match_exactly() -> None:
    recorded = PROFILE
    same = CameraProfile(
        name="front",
        index=1,
        width=1920,
        height=1080,
        fps=30,
        fourcc="MJPG",
        backend="ANY",
        color_mode="RGB",
    )
    assert recorded.matches_for_training(same)  # backend may differ

    for changed in [
        CameraProfile(name="wrist", index=1, width=1920, height=1080, fps=30, fourcc="MJPG"),
        CameraProfile(name="front", index=0, width=1920, height=1080, fps=30, fourcc="MJPG"),
        CameraProfile(name="front", index=1, width=1280, height=1080, fps=30, fourcc="MJPG"),
        CameraProfile(name="front", index=1, width=1920, height=720, fps=30, fourcc="MJPG"),
        CameraProfile(name="front", index=1, width=1920, height=1080, fps=60, fourcc="MJPG"),
        CameraProfile(name="front", index=1, width=1920, height=1080, fps=30, fourcc="YUYV"),
        CameraProfile(
            name="front", index=1, width=1920, height=1080, fps=30, fourcc="MJPG", color_mode="BGR"
        ),
    ]:
        assert not recorded.matches_for_training(changed)


def test_unknown_camera_config_keys_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown camera config keys"):
        CameraProfile.from_dict({"name": "front", "resolution": "1080p"})


def test_shipped_config_and_skills_camera_profiles_match() -> None:
    """The camera profile in config.yaml and every policy skill in skills.yaml
    must agree, otherwise PolicyRunner would reject every rollout at runtime."""
    import yaml

    project_root = Path(__file__).resolve().parents[1]
    with open(project_root / "config.yaml", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    with open(project_root / "skills.yaml", encoding="utf-8") as f:
        skills = yaml.safe_load(f)

    recording = CameraProfile.from_dict(config["camera"])
    for name, skill in skills["skills"].items():
        if skill.get("type") != "policy":
            continue
        skill_profile = CameraProfile.from_dict(
            {**skill["camera"], "backend": recording.backend, "color_mode": recording.color_mode}
        )
        assert recording.matches_for_training(skill_profile), (
            f"skills.yaml skill {name!r} camera profile does not match config.yaml"
        )

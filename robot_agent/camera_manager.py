"""Strict camera management for the SO-101 workstation.

Every camera open is verified against the *requested* profile (width, height,
FPS, FOURCC).  If the driver silently substitutes another profile - the classic
Windows failure mode is a quiet fallback to 640x480 - the open is treated as a
hard failure and the camera is released.  Nothing in this module ever accepts
a resolution it did not ask for.

The OpenCV module is injected so unit tests can run without hardware.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# cv2 constants (duplicated so tests never need the real cv2 module).
CAP_PROP_FRAME_WIDTH = 3
CAP_PROP_FRAME_HEIGHT = 4
CAP_PROP_FPS = 5
CAP_PROP_FOURCC = 6

BACKEND_CODES = {
    "ANY": 0,
    "V4L2": 200,
    "DSHOW": 700,
    "MSMF": 1400,
    "AVFOUNDATION": 1200,
}

# The classic Windows silent-fallback resolution.  Delivering it is only an
# error when a DIFFERENT resolution was requested; explicitly requesting
# 640x480 (e.g. for a natively-VGA camera) is perfectly fine.
FORBIDDEN_FALLBACK = (640, 480)


class CameraProfileError(RuntimeError):
    """Raised when the camera cannot deliver the exact requested profile."""


class CameraOpenError(RuntimeError):
    """Raised when the camera device cannot be opened at all."""


def fourcc_to_int(fourcc: str) -> int:
    if len(fourcc) != 4:
        raise ValueError(f"FOURCC must be 4 characters, got {fourcc!r}")
    code = 0
    for i, ch in enumerate(fourcc):
        code |= ord(ch) << (8 * i)
    return code


def int_to_fourcc(code: int) -> str:
    return "".join(chr((int(code) >> (8 * i)) & 0xFF) for i in range(4))


@dataclass(frozen=True)
class CameraProfile:
    """The exact capture profile.  Equality means 'safe to mix datasets'."""

    name: str = "front"
    index: int = 1
    width: int = 640
    height: int = 480
    fps: int = 30
    fourcc: str = "MJPG"
    backend: str = "DSHOW"
    color_mode: str = "RGB"

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> CameraProfile:
        known = {f for f in cls.__dataclass_fields__}
        unknown = set(raw) - known
        if unknown:
            raise ValueError(f"Unknown camera config keys: {sorted(unknown)}")
        return cls(**raw)

    def matches_for_training(self, other: CameraProfile) -> bool:
        """True when both profiles produce identical training observations.

        Backend may legitimately differ between machines; everything the
        policy actually sees (camera name, geometry, rate, pixel encoding,
        color format) must be identical.
        """
        return (
            self.name == other.name
            and self.index == other.index
            and self.width == other.width
            and self.height == other.height
            and self.fps == other.fps
            and self.fourcc == other.fourcc
            and self.color_mode == other.color_mode
        )

    def describe(self) -> str:
        return (
            f"{self.name}: index={self.index} {self.width}x{self.height}"
            f"@{self.fps}fps fourcc={self.fourcc} backend={self.backend}"
            f" color={self.color_mode}"
        )


@dataclass
class DiagnosticResult:
    ok: bool
    requested: CameraProfile
    actual_width: int = 0
    actual_height: int = 0
    actual_fps: float = 0.0
    actual_fourcc: str = ""
    frames_captured: int = 0
    snapshot_path: str | None = None
    messages: list[str] = field(default_factory=list)


def _import_cv2() -> Any:
    import cv2  # imported lazily so tests can inject a fake

    return cv2


class CameraManager:
    """Opens, verifies, previews, and snapshots the configured camera."""

    def __init__(
        self,
        profile: CameraProfile,
        snapshot_dir: str | Path = "snapshots",
        cv2_module: Any | None = None,
    ) -> None:
        self.profile = profile
        self.snapshot_dir = Path(snapshot_dir)
        self._cv2 = cv2_module
        self._cap: Any | None = None

    @property
    def cv2(self) -> Any:
        if self._cv2 is None:
            self._cv2 = _import_cv2()
        return self._cv2

    @property
    def is_open(self) -> bool:
        return self._cap is not None

    # ------------------------------------------------------------------
    # open / verify / release
    # ------------------------------------------------------------------
    def open(self, profile: CameraProfile | None = None) -> Any:
        """Open the camera and verify the exact profile.  Raises on mismatch."""
        profile = profile or self.profile
        if self._cap is not None:
            raise CameraOpenError("Camera is already open; release it first.")

        backend_code = BACKEND_CODES.get(profile.backend.upper())
        if backend_code is None:
            raise CameraOpenError(f"Unknown camera backend {profile.backend!r}")

        cap = self.cv2.VideoCapture(profile.index, backend_code)
        try:
            if not cap.isOpened():
                raise CameraOpenError(
                    f"Could not open camera index {profile.index} with backend "
                    f"{profile.backend}. Is another program (or the robot app) using it?"
                )
            # FOURCC must be set before resolution on many Windows drivers.
            cap.set(CAP_PROP_FOURCC, fourcc_to_int(profile.fourcc))
            cap.set(CAP_PROP_FRAME_WIDTH, profile.width)
            cap.set(CAP_PROP_FRAME_HEIGHT, profile.height)
            cap.set(CAP_PROP_FPS, profile.fps)
            self._verify_profile(cap, profile)
        except Exception:
            cap.release()
            raise
        self._cap = cap
        return cap

    def _verify_profile(self, cap: Any, profile: CameraProfile) -> None:
        actual_w = int(cap.get(CAP_PROP_FRAME_WIDTH))
        actual_h = int(cap.get(CAP_PROP_FRAME_HEIGHT))
        actual_fps = float(cap.get(CAP_PROP_FPS))
        actual_fourcc = int_to_fourcc(int(cap.get(CAP_PROP_FOURCC)))

        problems: list[str] = []
        if (actual_w, actual_h) != (profile.width, profile.height):
            problems.append(
                f"resolution: requested {profile.width}x{profile.height}, "
                f"driver delivered {actual_w}x{actual_h}"
            )
            if (actual_w, actual_h) == FORBIDDEN_FALLBACK and (
                profile.width,
                profile.height,
            ) != FORBIDDEN_FALLBACK:
                problems.append(
                    "the driver silently fell back to 640x480 - this profile is rejected"
                )
        if abs(actual_fps - profile.fps) > 1.0:
            problems.append(f"fps: requested {profile.fps}, driver delivered {actual_fps:g}")
        if actual_fourcc != profile.fourcc:
            problems.append(
                f"fourcc: requested {profile.fourcc}, driver delivered {actual_fourcc!r}"
            )
        if problems:
            raise CameraProfileError(
                "Camera rejected the requested profile "
                f"({profile.describe()}): " + "; ".join(problems)
            )

    def release(self) -> None:
        if self._cap is not None:
            try:
                self._cap.release()
            finally:
                self._cap = None

    # ------------------------------------------------------------------
    # snapshot / preview / status
    # ------------------------------------------------------------------
    def capture_snapshot(self, out_path: str | Path | None = None) -> str:
        """Capture one full-resolution frame and save it as a JPG."""
        profile = self.profile
        if out_path is None:
            self.snapshot_dir.mkdir(parents=True, exist_ok=True)
            stamp = time.strftime("%Y%m%d_%H%M%S")
            out_path = self.snapshot_dir / f"{profile.name}_{stamp}.jpg"
        out_path = Path(out_path)

        owned = not self.is_open
        if owned:
            self.open()
        try:
            assert self._cap is not None
            # A few warm-up frames so exposure settles.
            frame = None
            for _ in range(5):
                ok, frame = self._cap.read()
                if not ok:
                    raise CameraOpenError("Camera returned no frame during snapshot.")
            if frame is None:
                raise CameraOpenError("Camera produced no frames during snapshot.")
            h, w = frame.shape[:2]
            if (w, h) != (profile.width, profile.height):
                raise CameraProfileError(
                    f"Snapshot frame is {w}x{h}, expected "
                    f"{profile.width}x{profile.height}. Refusing to save."
                )
            if not self.cv2.imwrite(str(out_path), frame):
                raise CameraOpenError(f"Failed to write snapshot to {out_path}")
            return str(out_path)
        finally:
            if owned:
                self.release()

    def preview(self, duration_s: float = 10.0, window_name: str | None = None) -> int:
        """Show a live preview window at the exact configured profile.

        Returns the number of frames displayed.  Press 'q' or Esc to close.
        """
        profile = self.profile
        window_name = window_name or (
            f"{profile.name} {profile.width}x{profile.height}@{profile.fps} {profile.fourcc}"
        )
        owned = not self.is_open
        if owned:
            self.open()
        frames = 0
        try:
            assert self._cap is not None
            deadline = time.monotonic() + duration_s
            while time.monotonic() < deadline:
                ok, frame = self._cap.read()
                if not ok:
                    raise CameraOpenError("Camera stopped delivering frames during preview.")
                self.cv2.imshow(window_name, frame)
                frames += 1
                key = self.cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):  # q or Esc
                    break
            return frames
        finally:
            try:
                self.cv2.destroyAllWindows()
            except Exception:  # headless environments
                pass
            if owned:
                self.release()

    def status(self) -> dict[str, Any]:
        return {
            "configured_profile": self.profile.describe(),
            "open": self.is_open,
            "name": self.profile.name,
            "index": self.profile.index,
            "width": self.profile.width,
            "height": self.profile.height,
            "fps": self.profile.fps,
            "fourcc": self.profile.fourcc,
            "backend": self.profile.backend,
            "color_mode": self.profile.color_mode,
        }

    # ------------------------------------------------------------------
    # diagnostic
    # ------------------------------------------------------------------
    def diagnose(
        self,
        profile: CameraProfile | None = None,
        min_frames: int = 10,
        snapshot_path: str | Path | None = None,
    ) -> DiagnosticResult:
        """Full camera diagnostic.

        1. Opens the camera with the configured backend (CAP_DSHOW by default).
        2. Requests FOURCC / width / height / FPS.
        3. Reports requested vs actual values.
        4. Captures at least ``min_frames`` frames.
        5. Saves a full-resolution JPG.
        6. Fails loudly when the profile is rejected; never accepts a silent
           640x480 fallback.  The camera is always released in ``finally``.
        """
        profile = profile or self.profile
        result = DiagnosticResult(ok=False, requested=profile)
        result.messages.append(f"Requested profile: {profile.describe()}")

        backend_code = BACKEND_CODES.get(profile.backend.upper())
        if backend_code is None:
            result.messages.append(f"FAIL: unknown backend {profile.backend!r}")
            return result

        cap = self.cv2.VideoCapture(profile.index, backend_code)
        try:
            if not cap.isOpened():
                result.messages.append(
                    f"FAIL: could not open camera index {profile.index} "
                    f"(backend {profile.backend})."
                )
                return result

            cap.set(CAP_PROP_FOURCC, fourcc_to_int(profile.fourcc))
            cap.set(CAP_PROP_FRAME_WIDTH, profile.width)
            cap.set(CAP_PROP_FRAME_HEIGHT, profile.height)
            cap.set(CAP_PROP_FPS, profile.fps)

            result.actual_width = int(cap.get(CAP_PROP_FRAME_WIDTH))
            result.actual_height = int(cap.get(CAP_PROP_FRAME_HEIGHT))
            result.actual_fps = float(cap.get(CAP_PROP_FPS))
            result.actual_fourcc = int_to_fourcc(int(cap.get(CAP_PROP_FOURCC)))
            result.messages.append(
                "Actual profile:    "
                f"{result.actual_width}x{result.actual_height}"
                f"@{result.actual_fps:g}fps fourcc={result.actual_fourcc}"
            )

            try:
                self._verify_profile(cap, profile)
            except CameraProfileError as exc:
                result.messages.append(f"FAIL: {exc}")
                return result

            frame = None
            for i in range(min_frames):
                ok, frame = cap.read()
                if not ok:
                    result.messages.append(f"FAIL: frame {i + 1}/{min_frames} could not be read.")
                    return result
            result.frames_captured = min_frames
            result.messages.append(f"Captured {min_frames} frames successfully.")

            if frame is None:
                result.messages.append("FAIL: no frames were produced.")
                return result
            h, w = frame.shape[:2]
            if (w, h) != (profile.width, profile.height):
                result.messages.append(
                    f"FAIL: delivered frames are {w}x{h}, not {profile.width}x{profile.height}."
                )
                return result

            if snapshot_path is None:
                self.snapshot_dir.mkdir(parents=True, exist_ok=True)
                stamp = time.strftime("%Y%m%d_%H%M%S")
                snapshot_path = self.snapshot_dir / f"diagnostic_{profile.name}_{stamp}.jpg"
            snapshot_path = Path(snapshot_path)
            if not self.cv2.imwrite(str(snapshot_path), frame):
                result.messages.append(f"FAIL: could not write snapshot to {snapshot_path}")
                return result
            result.snapshot_path = str(snapshot_path)
            result.messages.append(f"Saved full-resolution snapshot: {snapshot_path}")

            result.ok = True
            result.messages.append("PASS: camera delivers the exact requested profile.")
            return result
        finally:
            cap.release()

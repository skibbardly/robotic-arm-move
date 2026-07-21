"""Launches and supervises `lerobot-rollout` subprocesses.

Safety rules implemented here:

* The rollout command is always built as an argument list and launched with
  ``subprocess.Popen(list, shell=False)`` - never ``shell=True``.
* Missing or placeholder policy paths are rejected with a clear message
  before anything is launched.
* The skill's camera profile must match the dataset-collection camera profile
  exactly (name, index, resolution, FPS, FOURCC, color format), otherwise the
  launch is refused.
* ``stop()`` terminates the subprocess and *waits* for it to fully exit, so
  the follower serial port is guaranteed to be free before manual control may
  reconnect.
* Subprocess stdout/stderr is streamed to the terminal by a reader thread.
"""

from __future__ import annotations

import logging
import subprocess
import threading
from collections.abc import Callable
from typing import IO, Any

from camera_manager import CameraProfile

logger = logging.getLogger(__name__)

PLACEHOLDER_TOKENS = ("YOUR_HF_USERNAME", "CHANGE_ME", "TODO")


class PolicyLaunchError(RuntimeError):
    """Raised when a rollout cannot be launched safely."""


def build_camera_dict_arg(profile: CameraProfile) -> str:
    """Camera dict in the exact draccus syntax `lerobot-rollout` expects."""
    return (
        f"{{{profile.name}: {{type: opencv, index_or_path: {profile.index}, "
        f"width: {profile.width}, height: {profile.height}, "
        f"fps: {profile.fps}, fourcc: {profile.fourcc}}}}}"
    )


def build_rollout_args(
    policy_path: str,
    task: str,
    duration_s: float,
    robot_cfg: dict[str, Any],
    camera: CameraProfile,
    fps: int = 30,
    executable: str = "lerobot-rollout",
) -> list[str]:
    """Argument list for `lerobot-rollout` (LeRobot >= 0.6.0)."""
    return [
        executable,
        "--strategy.type=base",
        f"--robot.type={robot_cfg['type']}",
        f"--robot.port={robot_cfg['port']}",
        f"--robot.id={robot_cfg['id']}",
        f"--robot.cameras={build_camera_dict_arg(camera)}",
        f"--policy.path={policy_path}",
        f"--task={task}",
        f"--duration={duration_s:g}",
        f"--fps={fps}",
        "--display_data=true",
    ]


class PolicyRunner:
    """Owns at most one rollout subprocess at a time."""

    def __init__(
        self,
        robot_cfg: dict[str, Any],
        recording_camera: CameraProfile,
        skill_lookup: Callable[[str], dict[str, Any]],
        executable: str = "lerobot-rollout",
        popen: Callable[..., Any] = subprocess.Popen,
        on_exit: Callable[[], None] | None = None,
    ) -> None:
        self.robot_cfg = robot_cfg
        self.recording_camera = recording_camera
        self.skill_lookup = skill_lookup
        self.executable = executable
        self._popen = popen
        self._on_exit = on_exit
        self._lock = threading.RLock()
        self._process: Any | None = None
        self._log_thread: threading.Thread | None = None
        self._last_args: list[str] | None = None

    # ------------------------------------------------------------------
    @property
    def running(self) -> bool:
        with self._lock:
            proc = self._process
            if proc is None:
                return False
            if proc.poll() is not None:
                # Finished on its own; tidy up bookkeeping.
                self._process = None
                if self._on_exit is not None:
                    self._on_exit()
                return False
            return True

    @property
    def last_command(self) -> list[str] | None:
        return list(self._last_args) if self._last_args else None

    # ------------------------------------------------------------------
    def validate_skill(self, skill_name: str) -> dict[str, Any]:
        """Resolve and safety-check a policy skill before launch."""
        skill = self.skill_lookup(skill_name)
        if skill.get("type") != "policy":
            raise PolicyLaunchError(
                f"Skill {skill_name!r} is of type {skill.get('type')!r}, not a policy."
            )

        policy_path = skill.get("policy_path")
        if not policy_path or not str(policy_path).strip():
            raise PolicyLaunchError(
                f"Skill {skill_name!r} has no policy_path. Add the trained "
                "checkpoint (Hub repo id or local directory) to skills.yaml."
            )
        for token in PLACEHOLDER_TOKENS:
            if token in str(policy_path):
                raise PolicyLaunchError(
                    f"Skill {skill_name!r} still uses the placeholder policy path "
                    f"{policy_path!r}. Replace {token} in skills.yaml with your "
                    "real Hugging Face username or a local checkpoint path."
                )

        camera_cfg = skill.get("camera")
        if not camera_cfg:
            raise PolicyLaunchError(
                f"Skill {skill_name!r} has no camera profile. Rollout must use "
                "the exact camera profile the dataset was recorded with."
            )
        skill_camera = CameraProfile.from_dict(
            {
                **camera_cfg,
                "backend": self.recording_camera.backend,
                "color_mode": camera_cfg.get("color_mode", self.recording_camera.color_mode),
            }
        )
        if not skill_camera.matches_for_training(self.recording_camera):
            raise PolicyLaunchError(
                "Camera profile mismatch: the skill requests "
                f"[{skill_camera.describe()}] but datasets are recorded with "
                f"[{self.recording_camera.describe()}]. Training and rollout "
                "must use the exact same camera name, resolution, FPS, and "
                "color format as dataset collection. Fix skills.yaml or "
                "config.yaml."
            )
        return skill

    # ------------------------------------------------------------------
    def start(self, skill_name: str, task: str | None, duration_s: float | None) -> list[str]:
        """Launch the rollout subprocess.  Returns the argument list used."""
        with self._lock:
            if self.running:
                raise PolicyLaunchError("A policy rollout is already running. Stop it first.")
            skill = self.validate_skill(skill_name)
            task = task or skill.get("task") or ""
            if not task.strip():
                raise PolicyLaunchError(
                    f"Skill {skill_name!r} has no task instruction; provide one."
                )
            duration = float(duration_s or skill.get("duration_seconds") or 0)
            if duration <= 0:
                raise PolicyLaunchError(
                    "duration_seconds must be > 0 (an unlimited rollout is not "
                    "allowed from the voice assistant)."
                )

            camera = CameraProfile.from_dict(
                {
                    **skill["camera"],
                    "backend": self.recording_camera.backend,
                    "color_mode": skill["camera"].get(
                        "color_mode", self.recording_camera.color_mode
                    ),
                }
            )
            args = build_rollout_args(
                policy_path=str(skill["policy_path"]),
                task=task,
                duration_s=duration,
                robot_cfg=self.robot_cfg,
                camera=camera,
                fps=camera.fps,
                executable=self.executable,
            )
            logger.info("Launching rollout: %s", args)
            process = self._popen(
                args,
                shell=False,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            self._process = process
            self._last_args = args
            self._start_log_thread(process)
            return args

    def _start_log_thread(self, process: Any) -> None:
        stdout = getattr(process, "stdout", None)
        if stdout is None:
            return

        def _pump(stream: IO[str]) -> None:
            try:
                for line in stream:
                    print(f"[rollout] {line.rstrip()}", flush=True)
            except Exception:
                logger.exception("Rollout log streaming stopped")

        thread = threading.Thread(target=_pump, args=(stdout,), name="rollout-logs", daemon=True)
        self._log_thread = thread
        thread.start()

    # ------------------------------------------------------------------
    def stop(self, timeout_s: float = 10.0) -> None:
        """Terminate the subprocess and wait until it has fully exited."""
        with self._lock:
            process = self._process
            if process is None:
                return
            if process.poll() is None:
                logger.info("Terminating rollout subprocess (pid=%s)", getattr(process, "pid", "?"))
                process.terminate()
                try:
                    process.wait(timeout=timeout_s)
                except subprocess.TimeoutExpired:
                    logger.warning("Rollout did not exit after terminate(); killing.")
                    process.kill()
                    process.wait()
            else:
                process.wait()
            self._process = None
        thread = self._log_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)
        self._log_thread = None
        if self._on_exit is not None:
            self._on_exit()

    def shutdown(self) -> None:
        try:
            self.stop()
        except Exception:
            logger.exception("Error stopping rollout during shutdown")

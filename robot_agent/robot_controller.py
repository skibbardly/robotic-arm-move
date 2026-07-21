"""State machine and hardware ownership for the SO-101 arm.

States
------
DISCONNECTED    nothing owns the follower port
HOLD            everything stopped; robot may stay connected but idle
MANUAL          leader->follower teleoperation loop is running in-process
SAVED_ACTION    a saved pose or saved motion is being replayed
POLICY_RUNNING  an external `lerobot-rollout` subprocess owns the follower

Invariants
----------
* Exactly one component may own the follower serial port (COM6) at a time:
  either the in-process robot connection or the rollout subprocess.
* Entering MANUAL terminates any policy rollout first.
* Starting a policy rollout disconnects manual teleoperation first.
* HOLD immediately cancels saved actions and rollout.
* Any motor / camera / subprocess / API exception drives the system to HOLD.
* Skills never auto-repeat: after a saved action or rollout finishes the
  state returns to HOLD and stays there.
* The language model can never command raw servo targets:
  :meth:`RobotController.send_raw_joint_targets` always raises.

LeRobot imports happen lazily inside the default factories so that unit tests
(and machines without hardware) never touch the serial port.
"""

from __future__ import annotations

import enum
import json
import logging
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

logger = logging.getLogger(__name__)


class RobotState(enum.Enum):
    DISCONNECTED = "DISCONNECTED"
    HOLD = "HOLD"
    MANUAL = "MANUAL"
    SAVED_ACTION = "SAVED_ACTION"
    POLICY_RUNNING = "POLICY_RUNNING"


class ControlMode(enum.Enum):
    MANUAL = "manual"
    AI = "ai"
    HOLD = "hold"


class RawActionRejected(PermissionError):
    """Raised whenever anything asks for arbitrary joint targets."""


class StateError(RuntimeError):
    """Raised on an illegal state transition or ownership conflict."""


class PolicyRunnerProtocol(Protocol):
    """The subset of policy_runner.PolicyRunner the controller relies on."""

    @property
    def running(self) -> bool: ...

    def start(self, skill_name: str, task: str, duration_s: float) -> Any: ...

    def stop(self, timeout_s: float = 10.0) -> None: ...


def _default_robot_factory(robot_cfg: dict[str, Any]) -> Any:
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

    config = SO101FollowerConfig(
        port=robot_cfg["port"],
        id=robot_cfg.get("id"),
    )
    return SO101Follower(config)


def _default_leader_factory(teleop_cfg: dict[str, Any]) -> Any:
    from lerobot.teleoperators.so_leader import SO101Leader, SO101LeaderConfig

    config = SO101LeaderConfig(
        port=teleop_cfg["port"],
        id=teleop_cfg.get("id"),
    )
    return SO101Leader(config)


class RobotController:
    """Owns the follower/leader connections and enforces the state machine."""

    def __init__(
        self,
        robot_cfg: dict[str, Any],
        teleop_cfg: dict[str, Any],
        policy_runner: PolicyRunnerProtocol,
        poses_file: str | Path = "so101_poses.json",
        motions_file: str | Path = "so101_motions.json",
        robot_factory: Callable[[dict[str, Any]], Any] | None = None,
        leader_factory: Callable[[dict[str, Any]], Any] | None = None,
        teleop_fps: float = 60.0,
    ) -> None:
        self.robot_cfg = robot_cfg
        self.teleop_cfg = teleop_cfg
        self.policy_runner = policy_runner
        self.poses_file = Path(poses_file)
        self.motions_file = Path(motions_file)
        self._robot_factory = robot_factory or _default_robot_factory
        self._leader_factory = leader_factory or _default_leader_factory
        self.teleop_fps = teleop_fps

        self._lock = threading.RLock()
        self._state = RobotState.DISCONNECTED
        self._mode = ControlMode.HOLD
        # Which component currently owns the follower port: None,
        # "in_process" (manual teleop / saved actions), or "policy".
        self._com_owner: str | None = None

        self._robot: Any | None = None
        self._leader: Any | None = None
        self._teleop_thread: threading.Thread | None = None
        self._teleop_stop = threading.Event()
        self._cancel_saved_action = threading.Event()

    # ------------------------------------------------------------------
    # properties
    # ------------------------------------------------------------------
    @property
    def state(self) -> RobotState:
        return self._state

    @property
    def mode(self) -> ControlMode:
        return self._mode

    @property
    def com_port_owner(self) -> str | None:
        return self._com_owner

    # ------------------------------------------------------------------
    # raw-action guard
    # ------------------------------------------------------------------
    def send_raw_joint_targets(self, *_args: Any, **_kwargs: Any) -> None:
        """The language model must never generate raw servo targets."""
        raise RawActionRejected(
            "Arbitrary joint-angle / raw servo commands are not allowed. "
            "Only saved poses, saved motions, and registered policies may move "
            "the robot."
        )

    # ------------------------------------------------------------------
    # mode transitions (assistant tools)
    # ------------------------------------------------------------------
    def enter_manual_mode(self) -> str:
        """Leader->follower teleoperation.  Terminates any rollout first."""
        with self._lock:
            try:
                if self.policy_runner.running:
                    logger.info("Manual mode requested: stopping policy rollout first.")
                    self.policy_runner.stop()
                if self._com_owner == "policy":
                    self._com_owner = None
                self._cancel_saved_action.set()
                self._stop_teleop_loop()
                self._connect_in_process()
                self._connect_leader()
                self._start_teleop_loop()
                self._state = RobotState.MANUAL
                self._mode = ControlMode.MANUAL
                return "Manual teleoperation active: leader on COM5 drives follower on COM6."
            except Exception:
                self._panic_to_hold("entering manual mode")
                raise

    def enter_ai_mode(self) -> str:
        """Idle-but-armed: the assistant may execute registered skills."""
        with self._lock:
            try:
                self._halt_all_motion()
                self._state = RobotState.HOLD
                self._mode = ControlMode.AI
                return (
                    "AI mode active. I can run saved poses, saved motions, and "
                    "registered policies on request."
                )
            except Exception:
                self._panic_to_hold("entering AI mode")
                raise

    def enter_hold_mode(self) -> str:
        """Immediately cancel saved actions and rollout; freeze everything."""
        with self._lock:
            self._halt_all_motion()
            self._state = RobotState.HOLD
            self._mode = ControlMode.HOLD
            return "Hold mode: all motion stopped. Skills are disabled until AI or manual mode."

    # ------------------------------------------------------------------
    # saved poses / motions
    # ------------------------------------------------------------------
    def run_saved_pose(self, name: str) -> str:
        poses = self._load_json(self.poses_file, "poses")
        if name not in poses:
            raise KeyError(
                f"Unknown pose {name!r}. Available poses: {sorted(poses) or 'none saved yet'}"
            )
        with self._lock:
            self._require_ai_mode("run a saved pose")
            self._require_idle("run a saved pose")
            self._connect_in_process()
            self._state = RobotState.SAVED_ACTION
        try:
            robot = self._robot
            assert robot is not None
            robot.send_action(dict(poses[name]))
            time.sleep(0.5)
            return f"Moved to saved pose {name!r}."
        except Exception:
            self._panic_to_hold(f"running saved pose {name!r}")
            raise
        finally:
            with self._lock:
                if self._state is RobotState.SAVED_ACTION:
                    self._state = RobotState.HOLD  # never auto-repeat

    def run_saved_motion(self, name: str) -> str:
        motions = self._load_json(self.motions_file, "motions")
        if name not in motions:
            raise KeyError(
                f"Unknown motion {name!r}. Available motions: {sorted(motions) or 'none saved yet'}"
            )
        motion = motions[name]
        frames = motion.get("frames", [])
        fps = float(motion.get("fps", 15.0))
        if not frames:
            raise ValueError(f"Saved motion {name!r} contains no frames.")
        with self._lock:
            self._require_ai_mode("run a saved motion")
            self._require_idle("run a saved motion")
            self._connect_in_process()
            self._cancel_saved_action.clear()
            self._state = RobotState.SAVED_ACTION
        try:
            robot = self._robot
            assert robot is not None
            period = 1.0 / fps
            for frame in frames:
                if self._cancel_saved_action.is_set():
                    return f"Saved motion {name!r} cancelled."
                robot.send_action(dict(frame))
                time.sleep(period)
            return f"Finished saved motion {name!r} ({len(frames)} frames at {fps:g} fps)."
        except Exception:
            self._panic_to_hold(f"running saved motion {name!r}")
            raise
        finally:
            with self._lock:
                if self._state is RobotState.SAVED_ACTION:
                    self._state = RobotState.HOLD  # never auto-repeat

    # ------------------------------------------------------------------
    # policy rollout
    # ------------------------------------------------------------------
    def run_policy(self, skill_name: str, task: str, duration_s: float) -> str:
        with self._lock:
            try:
                self._require_ai_mode("run a policy")
                # Rollout needs exclusive access to COM6: manual teleop and any
                # in-process connection must be fully released first.
                self._cancel_saved_action.set()
                self._stop_teleop_loop()
                self._disconnect_in_process()
                if self._com_owner is not None:
                    raise StateError(
                        f"Follower port still owned by {self._com_owner!r}; cannot start rollout."
                    )
                self.policy_runner.start(skill_name, task, duration_s)
                self._com_owner = "policy"
                self._state = RobotState.POLICY_RUNNING
                return f"Policy {skill_name!r} rollout started for {duration_s:g}s. Task: {task}"
            except Exception:
                self._panic_to_hold(f"starting policy {skill_name!r}")
                raise

    def stop_policy(self) -> str:
        with self._lock:
            if not self.policy_runner.running and self._state is not RobotState.POLICY_RUNNING:
                return "No policy is running."
            try:
                self.policy_runner.stop()
            finally:
                # Regardless of how the subprocess died, the port is free now
                # and the robot sits in HOLD until told otherwise.
                self._com_owner = None
                self._state = RobotState.HOLD
            return "Policy rollout stopped. Robot is in HOLD."

    def notify_policy_finished(self) -> None:
        """Called when the rollout subprocess exits on its own."""
        with self._lock:
            if self._com_owner == "policy":
                self._com_owner = None
            if self._state is RobotState.POLICY_RUNNING:
                self._state = RobotState.HOLD  # never auto-repeat

    # ------------------------------------------------------------------
    # emergency stop / shutdown
    # ------------------------------------------------------------------
    def emergency_stop(self) -> str:
        """Local emergency stop.  No GPT, no network, no internet required."""
        logger.warning("EMERGENCY STOP triggered.")
        with self._lock:
            self._halt_all_motion()
            self._disconnect_in_process()
            self._disconnect_leader()
            self._state = RobotState.DISCONNECTED
            self._mode = ControlMode.HOLD
        return "EMERGENCY STOP complete: policy killed, teleop stopped, robot disconnected."

    def shutdown(self) -> None:
        """Clean shutdown used by Ctrl+C / Escape handling in main."""
        try:
            self.emergency_stop()
        except Exception:
            logger.exception("Error during shutdown cleanup")

    # ------------------------------------------------------------------
    # status
    # ------------------------------------------------------------------
    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "state": self._state.value,
                "mode": self._mode.value,
                "com_port_owner": self._com_owner,
                "follower": {
                    "type": self.robot_cfg.get("type"),
                    "port": self.robot_cfg.get("port"),
                    "id": self.robot_cfg.get("id"),
                    "connected": self._robot is not None,
                },
                "leader": {
                    "type": self.teleop_cfg.get("type"),
                    "port": self.teleop_cfg.get("port"),
                    "id": self.teleop_cfg.get("id"),
                    "connected": self._leader is not None,
                },
                "policy_running": self.policy_runner.running,
            }

    # ------------------------------------------------------------------
    # internals
    # ------------------------------------------------------------------
    def _require_ai_mode(self, action: str) -> None:
        if self._mode is not ControlMode.AI:
            raise StateError(
                f"Cannot {action} while in {self._mode.value} mode. Say 'enter AI mode' first."
            )

    def _require_idle(self, action: str) -> None:
        if self._state in (RobotState.MANUAL, RobotState.POLICY_RUNNING, RobotState.SAVED_ACTION):
            raise StateError(f"Cannot {action} while state is {self._state.value}.")

    def _halt_all_motion(self) -> None:
        """Cancel saved actions, stop teleop, and kill any rollout."""
        self._cancel_saved_action.set()
        self._stop_teleop_loop()
        if self.policy_runner.running:
            self.policy_runner.stop()
        if self._com_owner == "policy":
            self._com_owner = None

    def _panic_to_hold(self, context: str) -> None:
        """Any exception anywhere lands the system in HOLD."""
        logger.exception("Exception while %s; forcing HOLD.", context)
        try:
            self._halt_all_motion()
        except Exception:
            logger.exception("Secondary failure while halting motion")
        with self._lock:
            self._state = RobotState.HOLD
            self._mode = ControlMode.HOLD

    def _connect_in_process(self) -> None:
        if self._com_owner == "policy":
            raise StateError(
                "The rollout subprocess owns the follower port (COM6). "
                "Stop the policy before connecting manual control."
            )
        if self.policy_runner.running:
            raise StateError(
                "A policy rollout is still running; it must fully exit before "
                "the in-process robot connection may open COM6."
            )
        if self._robot is None:
            robot = self._robot_factory(self.robot_cfg)
            robot.connect()
            self._robot = robot
        self._com_owner = "in_process"

    def _disconnect_in_process(self) -> None:
        if self._robot is not None:
            try:
                self._robot.disconnect()
            except Exception:
                logger.exception("Error disconnecting follower")
            self._robot = None
        if self._com_owner == "in_process":
            self._com_owner = None

    def _connect_leader(self) -> None:
        if self._leader is None:
            leader = self._leader_factory(self.teleop_cfg)
            leader.connect()
            self._leader = leader

    def _disconnect_leader(self) -> None:
        if self._leader is not None:
            try:
                self._leader.disconnect()
            except Exception:
                logger.exception("Error disconnecting leader")
            self._leader = None

    def _start_teleop_loop(self) -> None:
        self._teleop_stop.clear()
        thread = threading.Thread(target=self._teleop_loop, name="teleop-loop", daemon=True)
        self._teleop_thread = thread
        thread.start()

    def _stop_teleop_loop(self) -> None:
        self._teleop_stop.set()
        thread = self._teleop_thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=5.0)
        self._teleop_thread = None

    def _teleop_loop(self) -> None:
        period = 1.0 / self.teleop_fps
        try:
            while not self._teleop_stop.is_set():
                leader = self._leader
                robot = self._robot
                if leader is None or robot is None:
                    break
                action = leader.get_action()
                robot.send_action(action)
                time.sleep(period)
        except Exception:
            self._panic_to_hold("teleoperation loop")

    @staticmethod
    def _load_json(path: Path, kind: str) -> dict[str, Any]:
        if not path.exists():
            raise FileNotFoundError(
                f"No saved {kind} file at {path}. Create it first (see README)."
            )
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            raise ValueError(f"Saved {kind} file {path} must contain a JSON object.")
        return data

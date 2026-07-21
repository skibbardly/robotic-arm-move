"""State machine: COM6 exclusivity, HOLD-on-error, no auto-repeat, e-stop."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from robot_controller import (
    ControlMode,
    RawActionRejected,
    RobotController,
    RobotState,
    StateError,
)
from tests.mocks import FakeLeader, FakePolicyRunner, FakeRobot


@pytest.fixture()
def motions_file(tmp_path: Path) -> Path:
    path = tmp_path / "so101_motions.json"
    path.write_text(
        json.dumps(
            {
                "wave": {"fps": 100.0, "frames": [{"j.pos": 1.0}, {"j.pos": 2.0}]},
            }
        )
    )
    return path


@pytest.fixture()
def poses_file(tmp_path: Path) -> Path:
    path = tmp_path / "so101_poses.json"
    path.write_text(json.dumps({"home": {"j.pos": 0.0}}))
    return path


def make_controller(
    motions_file: Path,
    poses_file: Path,
    robot: FakeRobot | None = None,
) -> tuple[RobotController, FakePolicyRunner, FakeRobot]:
    runner = FakePolicyRunner()
    robot = robot or FakeRobot()
    controller = RobotController(
        robot_cfg={"type": "so101_follower", "port": "COM6", "id": "my_follower_arm"},
        teleop_cfg={"type": "so101_leader", "port": "COM5", "id": "my_leader_arm"},
        policy_runner=runner,
        poses_file=poses_file,
        motions_file=motions_file,
        robot_factory=lambda cfg: robot,
        leader_factory=lambda cfg: FakeLeader(),
        teleop_fps=1000.0,
    )
    return controller, runner, robot


def test_initial_state_is_disconnected(motions_file: Path, poses_file: Path) -> None:
    controller, _, _ = make_controller(motions_file, poses_file)
    assert controller.state is RobotState.DISCONNECTED
    assert controller.com_port_owner is None


def test_manual_and_policy_cannot_both_own_com6(motions_file: Path, poses_file: Path) -> None:
    controller, runner, _ = make_controller(motions_file, poses_file)
    controller.enter_ai_mode()
    controller.run_policy("skill", "task", 10)
    assert controller.com_port_owner == "policy"
    assert controller.state is RobotState.POLICY_RUNNING

    # While the rollout owns COM6, the in-process connection must refuse.
    with pytest.raises(StateError, match="COM6|port"):
        controller._connect_in_process()
    controller.enter_hold_mode()  # cleanup


def test_entering_manual_terminates_policy_first(motions_file: Path, poses_file: Path) -> None:
    controller, runner, robot = make_controller(motions_file, poses_file)
    controller.enter_ai_mode()
    controller.run_policy("skill", "task", 10)
    assert runner.running

    controller.enter_manual_mode()
    assert runner.stop_calls == 1
    assert not runner.running
    assert controller.state is RobotState.MANUAL
    assert controller.com_port_owner == "in_process"
    assert robot.connected
    controller.shutdown()


def test_starting_policy_disconnects_manual_first(motions_file: Path, poses_file: Path) -> None:
    controller, runner, robot = make_controller(motions_file, poses_file)
    controller.enter_manual_mode()
    assert robot.connected
    controller.enter_ai_mode()
    controller.run_policy("skill", "task", 10)
    assert not robot.connected  # in-process connection fully released
    assert controller.com_port_owner == "policy"
    controller.enter_hold_mode()


def test_hold_cancels_saved_actions_and_rollout(motions_file: Path, poses_file: Path) -> None:
    controller, runner, _ = make_controller(motions_file, poses_file)
    controller.enter_ai_mode()
    controller.run_policy("skill", "task", 10)
    result = controller.enter_hold_mode()
    assert "stopped" in result.lower() or "hold" in result.lower()
    assert controller.state is RobotState.HOLD
    assert runner.stop_calls == 1
    assert not runner.running
    assert controller.com_port_owner is None


def test_motor_exception_forces_hold(motions_file: Path, poses_file: Path) -> None:
    """Any motor exception places the system in HOLD."""
    failing_robot = FakeRobot(fail_on_action=True)
    controller, _, _ = make_controller(motions_file, poses_file, robot=failing_robot)
    controller.enter_ai_mode()
    with pytest.raises(RuntimeError, match="simulated motor failure"):
        controller.run_saved_motion("wave")
    assert controller.state is RobotState.HOLD
    assert controller.mode is ControlMode.HOLD


def test_policy_launch_exception_forces_hold(motions_file: Path, poses_file: Path) -> None:
    controller, runner, _ = make_controller(motions_file, poses_file)
    runner.fail_on_start = True
    controller.enter_ai_mode()
    with pytest.raises(RuntimeError, match="launch failure"):
        controller.run_policy("skill", "task", 10)
    assert controller.state is RobotState.HOLD


def test_saved_motion_never_auto_repeats(motions_file: Path, poses_file: Path) -> None:
    """After a skill completes the state returns to HOLD; nothing re-runs it."""
    controller, _, robot = make_controller(motions_file, poses_file)
    controller.enter_ai_mode()
    result = controller.run_saved_motion("wave")
    assert "Finished" in result
    assert controller.state is RobotState.HOLD
    frames_after_first_run = len(robot.actions)
    assert frames_after_first_run == 2
    # No background thread continues sending actions.
    import time

    time.sleep(0.05)
    assert len(robot.actions) == frames_after_first_run


def test_saved_actions_require_ai_mode(motions_file: Path, poses_file: Path) -> None:
    controller, _, _ = make_controller(motions_file, poses_file)
    with pytest.raises(StateError, match="AI mode"):
        controller.run_saved_motion("wave")
    with pytest.raises(StateError, match="AI mode"):
        controller.run_saved_pose("home")
    with pytest.raises(StateError, match="AI mode"):
        controller.run_policy("skill", "task", 10)


def test_unknown_pose_and_motion_rejected(motions_file: Path, poses_file: Path) -> None:
    controller, _, _ = make_controller(motions_file, poses_file)
    controller.enter_ai_mode()
    with pytest.raises(KeyError, match="Unknown motion"):
        controller.run_saved_motion("backflip")
    with pytest.raises(KeyError, match="Unknown pose"):
        controller.run_saved_pose("upside_down")


def test_arbitrary_joint_angle_requests_rejected(motions_file: Path, poses_file: Path) -> None:
    """The controller refuses raw servo targets no matter the state."""
    controller, _, _ = make_controller(motions_file, poses_file)
    with pytest.raises(RawActionRejected):
        controller.send_raw_joint_targets({"shoulder_pan.pos": 90.0})
    controller.enter_ai_mode()
    with pytest.raises(RawActionRejected):
        controller.send_raw_joint_targets(joint1=45)


def test_emergency_stop_is_local_and_complete(motions_file: Path, poses_file: Path) -> None:
    """E-stop kills the policy, disconnects everything, needs no network."""
    controller, runner, robot = make_controller(motions_file, poses_file)
    controller.enter_ai_mode()
    controller.run_policy("skill", "task", 10)
    message = controller.emergency_stop()
    assert "EMERGENCY STOP" in message
    assert controller.state is RobotState.DISCONNECTED
    assert controller.mode is ControlMode.HOLD
    assert not runner.running
    assert not robot.connected
    assert controller.com_port_owner is None


def test_policy_finish_returns_to_hold_without_repeat(motions_file: Path, poses_file: Path) -> None:
    controller, runner, _ = make_controller(motions_file, poses_file)
    controller.enter_ai_mode()
    controller.run_policy("skill", "task", 10)
    runner._running = False  # subprocess exited on its own
    controller.notify_policy_finished()
    assert controller.state is RobotState.HOLD
    assert controller.com_port_owner is None
    assert len(runner.start_calls) == 1  # never re-launched


def test_stop_policy_when_nothing_running(motions_file: Path, poses_file: Path) -> None:
    controller, _, _ = make_controller(motions_file, poses_file)
    assert controller.stop_policy() == "No policy is running."

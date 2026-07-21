"""PolicyRunner: safe launch, strict stop, camera-profile enforcement."""

from __future__ import annotations

from typing import Any

import pytest

from camera_manager import CameraProfile
from policy_runner import PolicyLaunchError, PolicyRunner, build_rollout_args
from tests.mocks import FakeProcess

RECORDING_CAMERA = CameraProfile(
    name="front",
    index=1,
    width=1920,
    height=1080,
    fps=30,
    fourcc="MJPG",
    backend="DSHOW",
    color_mode="RGB",
)

ROBOT_CFG = {"type": "so101_follower", "port": "COM6", "id": "my_follower_arm"}

GOOD_SKILL: dict[str, Any] = {
    "type": "policy",
    "policy_path": "user/act_pick_place_1080p",
    "task": "Pick up the red cube and place it in the blue bin",
    "duration_seconds": 30,
    "camera": {
        "name": "front",
        "index": 1,
        "width": 1920,
        "height": 1080,
        "fps": 30,
        "fourcc": "MJPG",
    },
}


class RecordingPopen:
    """Captures Popen invocations and hands back FakeProcess objects."""

    def __init__(self) -> None:
        self.calls: list[tuple[Any, dict[str, Any]]] = []
        self.process: FakeProcess | None = None

    def __call__(self, args: Any, **kwargs: Any) -> FakeProcess:
        self.calls.append((args, kwargs))
        self.process = FakeProcess(args, **kwargs)
        return self.process


def make_runner(
    skill: dict[str, Any] | None = None, on_exit: Any = None
) -> tuple[PolicyRunner, RecordingPopen]:
    skill = skill if skill is not None else GOOD_SKILL
    popen = RecordingPopen()
    runner = PolicyRunner(
        robot_cfg=ROBOT_CFG,
        recording_camera=RECORDING_CAMERA,
        skill_lookup=lambda name: skill,
        popen=popen,
        on_exit=on_exit,
    )
    return runner, popen


def test_launch_uses_argument_list_and_never_shell() -> None:
    runner, popen = make_runner()
    runner.start("pick_place_red_cube", None, None)
    args, kwargs = popen.calls[0]
    assert isinstance(args, list)
    assert all(isinstance(a, str) for a in args)
    assert kwargs.get("shell") is False


def test_rollout_args_include_exact_camera_profile_and_flags() -> None:
    args = build_rollout_args(
        policy_path="user/act_pick_place_1080p",
        task="Pick up the red cube and place it in the blue bin",
        duration_s=30,
        robot_cfg=ROBOT_CFG,
        camera=RECORDING_CAMERA,
        fps=30,
    )
    assert args[0] == "lerobot-rollout"
    assert "--strategy.type=base" in args
    assert "--robot.type=so101_follower" in args
    assert "--robot.port=COM6" in args
    assert "--robot.id=my_follower_arm" in args
    camera_arg = next(a for a in args if a.startswith("--robot.cameras="))
    assert camera_arg == (
        "--robot.cameras={front: {type: opencv, index_or_path: 1, "
        "width: 1920, height: 1080, fps: 30, fourcc: MJPG}}"
    )
    assert "--display_data=true" in args
    assert "--fps=30" in args
    assert "--duration=30" in args


def test_stop_terminates_and_waits_for_subprocess() -> None:
    exits: list[bool] = []
    runner, popen = make_runner(on_exit=lambda: exits.append(True))
    runner.start("pick_place_red_cube", None, None)
    assert runner.running
    runner.stop()
    process = popen.process
    assert process is not None
    assert process.terminated
    assert process.waited
    assert not runner.running
    assert exits == [True]


def test_stop_kills_when_terminate_hangs() -> None:
    runner, popen = make_runner()
    runner.start("pick_place_red_cube", None, None)
    process = popen.process
    assert process is not None
    process.hang_on_terminate = True
    runner.stop(timeout_s=0.01)
    assert process.killed
    assert not runner.running


def test_cannot_start_second_rollout_while_running() -> None:
    runner, _ = make_runner()
    runner.start("pick_place_red_cube", None, None)
    with pytest.raises(PolicyLaunchError, match="already running"):
        runner.start("pick_place_red_cube", None, None)
    runner.stop()


def test_missing_policy_path_rejected() -> None:
    skill = {**GOOD_SKILL, "policy_path": ""}
    runner, popen = make_runner(skill)
    with pytest.raises(PolicyLaunchError, match="no policy_path"):
        runner.start("pick_place_red_cube", None, None)
    assert popen.calls == []  # nothing was launched


def test_placeholder_policy_path_rejected() -> None:
    skill = {**GOOD_SKILL, "policy_path": "YOUR_HF_USERNAME/act_pick_place_1080p"}
    runner, popen = make_runner(skill)
    with pytest.raises(PolicyLaunchError, match="placeholder"):
        runner.start("pick_place_red_cube", None, None)
    assert popen.calls == []


def test_non_policy_skill_rejected() -> None:
    skill = {"type": "saved_motion", "file": "m.json", "motion_name": "wave"}
    runner, _ = make_runner(skill)
    with pytest.raises(PolicyLaunchError, match="not a policy"):
        runner.start("wave", None, None)


def test_camera_profile_mismatch_rejected() -> None:
    """Rollout camera must match the recording camera profile exactly."""
    for key, bad_value in [
        ("width", 1280),
        ("height", 720),
        ("fps", 60),
        ("fourcc", "YUYV"),
        ("name", "wrist"),
        ("index", 0),
    ]:
        skill = {**GOOD_SKILL, "camera": {**GOOD_SKILL["camera"], key: bad_value}}
        runner, popen = make_runner(skill)
        with pytest.raises(PolicyLaunchError, match="Camera profile mismatch"):
            runner.start("pick_place_red_cube", None, None)
        assert popen.calls == []


def test_matching_camera_profile_accepted() -> None:
    runner, popen = make_runner()
    runner.validate_skill("pick_place_red_cube")  # no exception
    runner.start("pick_place_red_cube", None, None)
    assert len(popen.calls) == 1
    runner.stop()


def test_zero_duration_rejected() -> None:
    skill = {**GOOD_SKILL, "duration_seconds": 0}
    runner, _ = make_runner(skill)
    with pytest.raises(PolicyLaunchError, match="duration_seconds"):
        runner.start("pick_place_red_cube", None, None)


def test_natural_exit_reports_not_running_and_fires_on_exit() -> None:
    exits: list[bool] = []
    runner, popen = make_runner(on_exit=lambda: exits.append(True))
    runner.start("pick_place_red_cube", None, None)
    assert popen.process is not None
    popen.process.finish(0)  # rollout ended on its own
    assert runner.running is False
    assert exits == [True]

"""Generated dataset commands must pin every required flag explicitly."""

from __future__ import annotations

import pytest

from camera_manager import CameraProfile
from dataset_commands import (
    build_full_record_command,
    build_rollout_command,
    build_teleoperate_command,
    build_test_record_command,
)

CAMERA = CameraProfile(
    name="front", index=1, width=1920, height=1080, fps=30, fourcc="MJPG", backend="DSHOW"
)
ROBOT = {"type": "so101_follower", "port": "COM6", "id": "my_follower_arm"}
TELEOP = {"type": "so101_leader", "port": "COM5", "id": "my_leader_arm"}
DATASET = {
    "repo_id_prefix": "someuser",
    "fps": 30,
    "episode_time_s": 60,
    "reset_time_s": 15,
    "test_num_episodes": 5,
    "full_num_episodes": 50,
    "streaming_encoding": True,
    "encoder_threads": 4,
    "task": "Pick up the red cube and place it in the blue bin",
}

REQUIRED_RECORD_FRAGMENTS = [
    "--dataset.fps=30",
    "index_or_path: 1",
    "width: 1920",
    "height: 1080",
    "fps: 30",
    "fourcc: MJPG",
    "--robot.port=COM6",
    "--teleop.port=COM5",
    '--dataset.single_task="Pick up the red cube and place it in the blue bin"',
    "--dataset.episode_time_s=60",
    "--dataset.reset_time_s=15",
    "--dataset.streaming_encoding=true",
    "--dataset.encoder_threads=4",
    "--display_data=true",
]


@pytest.mark.parametrize(
    "builder,episodes",
    [
        (build_test_record_command, "--dataset.num_episodes=5"),
        (build_full_record_command, "--dataset.num_episodes=50"),
    ],
)
def test_record_commands_include_every_required_flag(builder, episodes) -> None:
    cmd = builder(ROBOT, TELEOP, CAMERA, DATASET)
    assert cmd.startswith("lerobot-record ")
    assert episodes in cmd
    for fragment in REQUIRED_RECORD_FRAGMENTS:
        assert fragment in cmd, f"missing {fragment!r} in: {cmd}"
    assert "640" not in cmd and "480" not in cmd


def test_teleoperate_command_pins_camera_profile() -> None:
    cmd = build_teleoperate_command(ROBOT, TELEOP, CAMERA)
    assert cmd.startswith("lerobot-teleoperate ")
    for fragment in [
        "width: 1920",
        "height: 1080",
        "fps: 30",
        "fourcc: MJPG",
        "--robot.port=COM6",
        "--teleop.port=COM5",
        "--fps=30",
        "--display_data=true",
    ]:
        assert fragment in cmd


def test_rollout_command_matches_recording_profile() -> None:
    cmd = build_rollout_command(
        ROBOT,
        CAMERA,
        "someuser/act_pick_place_1080p",
        "Pick up the red cube and place it in the blue bin",
        30,
    )
    for fragment in [
        "--strategy.type=base",
        "--policy.path=someuser/act_pick_place_1080p",
        "width: 1920",
        "height: 1080",
        "fps: 30",
        "fourcc: MJPG",
        "--fps=30",
        "--duration=30",
        "--display_data=true",
    ]:
        assert fragment in cmd

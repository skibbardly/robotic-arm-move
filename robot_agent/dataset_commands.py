"""Generates exact Windows LeRobot commands (never executes them).

Every generated command explicitly pins:
  * the dataset FPS (LeRobot 0.6.0 spells this ``--dataset.fps`` for
    ``lerobot-record``; ``lerobot-rollout`` and ``lerobot-teleoperate`` use
    ``--fps``),
  * camera index / width / height / fps / fourcc,
  * COM6 follower and COM5 leader,
  * task description, episode duration, reset duration,
  * streaming encoding and encoder threads,
  * ``--display_data=true``.

Nothing here touches hardware: the functions only return strings for the user
to review and paste into an Anaconda Prompt.
"""

from __future__ import annotations

from typing import Any

from camera_manager import CameraProfile


def camera_dict_arg(profile: CameraProfile) -> str:
    return (
        f"{{{profile.name}: {{type: opencv, index_or_path: {profile.index}, "
        f"width: {profile.width}, height: {profile.height}, "
        f"fps: {profile.fps}, fourcc: {profile.fourcc}}}}}"
    )


def build_record_command(
    robot_cfg: dict[str, Any],
    teleop_cfg: dict[str, Any],
    camera: CameraProfile,
    repo_id: str,
    task: str,
    num_episodes: int,
    fps: int = 30,
    episode_time_s: float = 60,
    reset_time_s: float = 15,
    streaming_encoding: bool = True,
    encoder_threads: int = 4,
) -> str:
    """One-line `lerobot-record` command ready to paste into cmd/Anaconda Prompt."""
    parts = [
        "lerobot-record",
        f"--robot.type={robot_cfg['type']}",
        f"--robot.port={robot_cfg['port']}",
        f"--robot.id={robot_cfg['id']}",
        f'--robot.cameras="{camera_dict_arg(camera)}"',
        f"--teleop.type={teleop_cfg['type']}",
        f"--teleop.port={teleop_cfg['port']}",
        f"--teleop.id={teleop_cfg['id']}",
        f"--dataset.repo_id={repo_id}",
        f'--dataset.single_task="{task}"',
        f"--dataset.fps={fps}",
        f"--dataset.num_episodes={num_episodes}",
        f"--dataset.episode_time_s={episode_time_s:g}",
        f"--dataset.reset_time_s={reset_time_s:g}",
        f"--dataset.streaming_encoding={str(streaming_encoding).lower()}",
        f"--dataset.encoder_threads={encoder_threads}",
        "--display_data=true",
    ]
    return " ".join(parts)


def build_test_record_command(
    robot_cfg: dict[str, Any],
    teleop_cfg: dict[str, Any],
    camera: CameraProfile,
    dataset_cfg: dict[str, Any],
) -> str:
    """Five test episodes at the exact configured camera profile."""
    repo_id = f"{dataset_cfg['repo_id_prefix']}/so101_test_{camera.height}p{camera.fps}"
    return build_record_command(
        robot_cfg=robot_cfg,
        teleop_cfg=teleop_cfg,
        camera=camera,
        repo_id=repo_id,
        task=dataset_cfg["task"],
        num_episodes=int(dataset_cfg.get("test_num_episodes", 5)),
        fps=int(dataset_cfg.get("fps", camera.fps)),
        episode_time_s=float(dataset_cfg.get("episode_time_s", 60)),
        reset_time_s=float(dataset_cfg.get("reset_time_s", 15)),
        streaming_encoding=bool(dataset_cfg.get("streaming_encoding", True)),
        encoder_threads=int(dataset_cfg.get("encoder_threads", 4)),
    )


def build_full_record_command(
    robot_cfg: dict[str, Any],
    teleop_cfg: dict[str, Any],
    camera: CameraProfile,
    dataset_cfg: dict[str, Any],
) -> str:
    """Fifty training episodes at the exact configured camera profile."""
    repo_id = f"{dataset_cfg['repo_id_prefix']}/so101_pick_place_{camera.height}p{camera.fps}"
    return build_record_command(
        robot_cfg=robot_cfg,
        teleop_cfg=teleop_cfg,
        camera=camera,
        repo_id=repo_id,
        task=dataset_cfg["task"],
        num_episodes=int(dataset_cfg.get("full_num_episodes", 50)),
        fps=int(dataset_cfg.get("fps", camera.fps)),
        episode_time_s=float(dataset_cfg.get("episode_time_s", 60)),
        reset_time_s=float(dataset_cfg.get("reset_time_s", 15)),
        streaming_encoding=bool(dataset_cfg.get("streaming_encoding", True)),
        encoder_threads=int(dataset_cfg.get("encoder_threads", 4)),
    )


def build_teleoperate_command(
    robot_cfg: dict[str, Any],
    teleop_cfg: dict[str, Any],
    camera: CameraProfile,
) -> str:
    """Teleoperation sanity-check command at the exact configured camera profile."""
    parts = [
        "lerobot-teleoperate",
        f"--robot.type={robot_cfg['type']}",
        f"--robot.port={robot_cfg['port']}",
        f"--robot.id={robot_cfg['id']}",
        f'--robot.cameras="{camera_dict_arg(camera)}"',
        f"--teleop.type={teleop_cfg['type']}",
        f"--teleop.port={teleop_cfg['port']}",
        f"--teleop.id={teleop_cfg['id']}",
        f"--fps={camera.fps}",
        "--display_data=true",
    ]
    return " ".join(parts)


def build_train_command(
    repo_id: str,
    policy_repo_id: str,
    job_name: str = "act_so101",
    batch_size: int = 8,
    steps: int = 100_000,
) -> str:
    """ACT training command for the recorded dataset."""
    parts = [
        "lerobot-train",
        f"--dataset.repo_id={repo_id}",
        "--policy.type=act",
        "--policy.device=cuda",
        "--policy.push_to_hub=true",
        f"--policy.repo_id={policy_repo_id}",
        f"--output_dir=outputs/train/{job_name}",
        f"--job_name={job_name}",
        f"--batch_size={batch_size}",
        f"--steps={steps}",
        "--wandb.enable=false",
    ]
    return " ".join(parts)


def build_rollout_command(
    robot_cfg: dict[str, Any],
    camera: CameraProfile,
    policy_path: str,
    task: str,
    duration_s: float,
) -> str:
    """Rollout command at the exact configured camera profile (same shape as PolicyRunner)."""
    parts = [
        "lerobot-rollout",
        "--strategy.type=base",
        f"--robot.type={robot_cfg['type']}",
        f"--robot.port={robot_cfg['port']}",
        f"--robot.id={robot_cfg['id']}",
        f'--robot.cameras="{camera_dict_arg(camera)}"',
        f"--policy.path={policy_path}",
        f'--task="{task}"',
        f"--duration={duration_s:g}",
        f"--fps={camera.fps}",
        "--display_data=true",
    ]
    return " ".join(parts)

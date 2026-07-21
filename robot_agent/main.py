"""Entry point for the SO-101 voice robot agent.

Usage (from an Anaconda Prompt inside the `lerobot` conda environment):

    python main.py                     # start the voice assistant
    python main.py --diagnose-camera   # run the strict camera diagnostic
    python main.py --diagnose-camera --alt-profile   # also test camera_alt (if set)
    python main.py --print-commands    # print recording/train/rollout commands
    python main.py --text-only         # typed chat only (no mic/speaker)

Ctrl+C anywhere performs a clean shutdown: policy subprocess terminated,
teleoperation stopped, robot and leader disconnected, camera released,
audio closed.
"""

from __future__ import annotations

import argparse
import logging
import signal
import sys
from pathlib import Path
from typing import Any

import yaml

from camera_manager import CameraManager, CameraProfile
from dataset_commands import (
    build_full_record_command,
    build_rollout_command,
    build_teleoperate_command,
    build_test_record_command,
    build_train_command,
)
from policy_runner import PolicyRunner
from robot_controller import RobotController
from skill_registry import SkillRegistry

logger = logging.getLogger("robot_agent")

HERE = Path(__file__).resolve().parent


def load_config(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    if not isinstance(config, dict):
        raise SystemExit(f"{path} is not a valid YAML mapping.")
    return config


def build_components(
    config: dict[str, Any],
) -> tuple[RobotController, PolicyRunner, CameraManager, SkillRegistry]:
    camera_profile = CameraProfile.from_dict(config["camera"])
    paths = config.get("paths", {})
    camera = CameraManager(camera_profile, snapshot_dir=paths.get("snapshot_dir", "snapshots"))
    skills = SkillRegistry.from_file(HERE / "skills.yaml")

    controller_holder: dict[str, RobotController] = {}

    def _on_rollout_exit() -> None:
        controller = controller_holder.get("controller")
        if controller is not None:
            controller.notify_policy_finished()

    policy_runner = PolicyRunner(
        robot_cfg=config["robot"],
        recording_camera=camera_profile,
        skill_lookup=skills.get,
        on_exit=_on_rollout_exit,
    )
    controller = RobotController(
        robot_cfg=config["robot"],
        teleop_cfg=config["teleop"],
        policy_runner=policy_runner,
        poses_file=HERE / paths.get("poses_file", "so101_poses.json"),
        motions_file=HERE / paths.get("motions_file", "so101_motions.json"),
    )
    controller_holder["controller"] = controller
    return controller, policy_runner, camera, skills


def run_camera_diagnostic(config: dict[str, Any], test_alt: bool) -> int:
    camera_profile = CameraProfile.from_dict(config["camera"])
    manager = CameraManager(
        camera_profile, snapshot_dir=config.get("paths", {}).get("snapshot_dir", "snapshots")
    )
    print("=== Camera diagnostic: primary profile ===")
    result = manager.diagnose()
    for message in result.messages:
        print(f"  {message}")
    exit_code = 0 if result.ok else 1

    if test_alt and "camera_alt" in config:
        alt_profile = CameraProfile.from_dict(config["camera_alt"])
        print("\n=== Camera diagnostic: optional high-FPS profile ===")
        alt_result = manager.diagnose(profile=alt_profile)
        for message in alt_result.messages:
            print(f"  {message}")
        if not alt_result.ok:
            print("  (The alternate profile is optional; the primary profile is what matters.)")
    return exit_code


def print_commands(config: dict[str, Any]) -> None:
    camera_profile = CameraProfile.from_dict(config["camera"])
    robot_cfg, teleop_cfg = config["robot"], config["teleop"]
    dataset_cfg = config["dataset"]
    prefix = dataset_cfg["repo_id_prefix"]
    dataset_repo = f"{prefix}/so101_pick_place_{camera_profile.height}p{camera_profile.fps}"
    policy_repo = f"{prefix}/act_pick_place_{camera_profile.height}p"

    print("All commands below are generated for review only - nothing is executed.\n")
    profile_label = f"{camera_profile.height}p{camera_profile.fps}"
    print(f"--- {profile_label} teleoperation check ---")
    print(build_teleoperate_command(robot_cfg, teleop_cfg, camera_profile))
    print("\n--- 5 test episodes ---")
    print(build_test_record_command(robot_cfg, teleop_cfg, camera_profile, dataset_cfg))
    print("\n--- 50 training episodes ---")
    print(build_full_record_command(robot_cfg, teleop_cfg, camera_profile, dataset_cfg))
    print("\n--- ACT training ---")
    print(build_train_command(dataset_repo, policy_repo, job_name=f"act_so101_{profile_label}"))
    print(f"\n--- {profile_label} rollout ---")
    print(build_rollout_command(robot_cfg, camera_profile, policy_repo, dataset_cfg["task"], 30))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SO-101 voice robot agent")
    parser.add_argument("--config", default=str(HERE / "config.yaml"))
    parser.add_argument(
        "--diagnose-camera", action="store_true", help="Run the strict camera diagnostic and exit."
    )
    parser.add_argument(
        "--alt-profile",
        action="store_true",
        help="Also test the optional camera_alt profile from config.yaml (if defined).",
    )
    parser.add_argument(
        "--print-commands",
        action="store_true",
        help="Print dataset/train/rollout commands and exit.",
    )
    parser.add_argument(
        "--text-only",
        action="store_true",
        help="Skip audio; still uses the Realtime API for chat/tools.",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )

    config = load_config(Path(args.config))

    if args.diagnose_camera:
        return run_camera_diagnostic(config, test_alt=args.alt_profile)
    if args.print_commands:
        print_commands(config)
        return 0

    controller, policy_runner, camera, skills = build_components(config)

    # Deferred import: keeps camera/robot tooling usable without the openai SDK.
    from realtime_voice import (
        RealtimeVoiceAssistant,
        ToolDispatcher,
        build_command_generators,
    )

    dispatcher = ToolDispatcher(
        controller=controller,
        camera=camera,
        skills=skills,
        command_generators=build_command_generators(
            config["robot"],
            config["teleop"],
            CameraProfile.from_dict(config["camera"]),
            config["dataset"],
        ),
    )
    realtime_cfg = config.get("realtime", {})
    assistant = RealtimeVoiceAssistant(
        dispatcher=dispatcher,
        controller=controller,
        model=realtime_cfg.get("model", "gpt-realtime-2"),
        voice=realtime_cfg.get("voice", "marin"),
        sample_rate=int(realtime_cfg.get("sample_rate_hz", 24000)),
        transcription_model=realtime_cfg.get("transcription_model", "gpt-4o-mini-transcribe"),
        enable_audio=not args.text_only,
    )

    def _cleanup(*_: Any) -> None:
        print("\nShutting down: stopping policy, teleop, robot, camera, audio ...")
        try:
            policy_runner.shutdown()
        finally:
            try:
                controller.shutdown()
            finally:
                camera.release()

    signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        assistant.run()
        return 0
    except KeyboardInterrupt:
        return 0
    finally:
        _cleanup()


if __name__ == "__main__":
    sys.exit(main())

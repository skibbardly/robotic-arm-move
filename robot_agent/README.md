# robot_agent - SO-101 Voice Robot Assistant

A standalone Windows Python application that adds a persistent, natural,
**AI-voiced** assistant on top of a Hugging Face LeRobot SO-101
leader/follower system. It can chat, switch between manual / AI / hold modes,
run saved poses and motions, launch and stop trained LeRobot policies, inspect
robot and camera status, and capture camera snapshots at the exact configured
profile (640x480 @ 30 FPS MJPG for this camera).

> **Disclosure: the assistant's voice is AI-generated** (OpenAI Realtime
> voice `marin` or `cedar`). It is not a recording of a real person, and the
> assistant announces this at the start of every session.

The LeRobot package source is **not** modified: everything here runs on top of
the installed `lerobot` package (>= 0.6.0) and its official CLI entry points.

---

## Hardware assumed

| Component | Value |
| --- | --- |
| Follower arm | `so101_follower`, port `COM6`, id `my_follower_arm` |
| Leader arm | `so101_leader`, port `COM5`, id `my_leader_arm` |
| Front camera | OpenCV index `1`, **640x480 @ 30 FPS, MJPG**, DirectShow |

The camera index, resolution, FPS, FOURCC, and backend are all configurable in
`config.yaml`. The app **never silently substitutes a different profile**: if
the driver delivers anything other than the exact requested width, height,
FPS, and FOURCC, it fails loudly. (The classic Windows failure of quietly
falling back to 640x480 is only acceptable here because 640x480 *is* this
camera's explicitly requested native profile - request anything else and a
640x480 answer is still a hard error.) If you later swap in a higher-resolution
camera, change `config.yaml` and the `camera` block of every policy skill in
`skills.yaml` together, then re-record datasets: training and rollout must use
the exact same camera profile as collection.

---

## 1. Anaconda setup (exact steps)

Open **Anaconda Prompt** and run:

```bat
conda activate lerobot
cd C:\Users\deepg\robot_agent
pip install -r requirements.txt
```

If LeRobot is not already installed in the `lerobot` environment:

```bat
pip install "lerobot[dataset]>=0.6.0"
```

Verify the CLI entry points exist:

```bat
lerobot-teleoperate --help
lerobot-record --help
lerobot-train --help
lerobot-rollout --help
```

## 2. API key setup

`OPENAI_API_KEY` is read **from the environment only** - it is never stored in
any file of this project.

```bat
:: cmd / Anaconda Prompt (current session)
set OPENAI_API_KEY=sk-your-key

:: PowerShell (current session)
$env:OPENAI_API_KEY="sk-your-key"

:: Persist for your user account (new terminals only)
setx OPENAI_API_KEY "sk-your-key"
```

## 3. Camera profile testing (do this first)

Run the strict camera diagnostic. It opens index 1 with `cv2.CAP_DSHOW`,
requests MJPG 640x480 @ 30 FPS, prints requested vs actual
width/height/FPS/FOURCC, captures 10 frames, saves a full-resolution JPG to
`snapshots\`, and **fails clearly** if the driver rejected or silently changed
the profile:

```bat
python main.py --diagnose-camera
```

To also test an optional second profile, uncomment and edit the `camera_alt`
block in `config.yaml`, then run:

```bat
python main.py --diagnose-camera --alt-profile
```

Do not record datasets until the primary profile passes.

## 4. 480p30 teleoperation command

Sanity-check leader -> follower control with the exact camera profile:

```bat
lerobot-teleoperate --robot.type=so101_follower --robot.port=COM6 --robot.id=my_follower_arm --robot.cameras="{front: {type: opencv, index_or_path: 1, width: 640, height: 480, fps: 30, fourcc: MJPG}}" --teleop.type=so101_leader --teleop.port=COM5 --teleop.id=my_leader_arm --fps=30 --display_data=true
```

## 5. Record 5 test episodes (480p30)

Replace `YOUR_HF_USERNAME` with your Hugging Face username (also update
`dataset.repo_id_prefix` in `config.yaml`).

```bat
lerobot-record --robot.type=so101_follower --robot.port=COM6 --robot.id=my_follower_arm --robot.cameras="{front: {type: opencv, index_or_path: 1, width: 640, height: 480, fps: 30, fourcc: MJPG}}" --teleop.type=so101_leader --teleop.port=COM5 --teleop.id=my_leader_arm --dataset.repo_id=YOUR_HF_USERNAME/so101_test_480p30 --dataset.single_task="Pick up the red cube and place it in the blue bin" --dataset.fps=30 --dataset.num_episodes=5 --dataset.episode_time_s=60 --dataset.reset_time_s=15 --dataset.streaming_encoding=true --dataset.encoder_threads=4 --display_data=true
```

> Note: in LeRobot 0.6.0 the recording frame rate flag is spelled
> `--dataset.fps` (verified against `lerobot-record --help`); the camera's own
> 30 FPS is pinned separately inside `--robot.cameras`.

## 6. Record 50 training episodes (480p30)

```bat
lerobot-record --robot.type=so101_follower --robot.port=COM6 --robot.id=my_follower_arm --robot.cameras="{front: {type: opencv, index_or_path: 1, width: 640, height: 480, fps: 30, fourcc: MJPG}}" --teleop.type=so101_leader --teleop.port=COM5 --teleop.id=my_leader_arm --dataset.repo_id=YOUR_HF_USERNAME/so101_pick_place_480p30 --dataset.single_task="Pick up the red cube and place it in the blue bin" --dataset.fps=30 --dataset.num_episodes=50 --dataset.episode_time_s=60 --dataset.reset_time_s=15 --dataset.streaming_encoding=true --dataset.encoder_threads=4 --display_data=true
```

Both commands can also be regenerated at any time (never executed
automatically) with:

```bat
python main.py --print-commands
```

or by asking the assistant to "print the test record command".

## 7. ACT training command

```bat
lerobot-train --dataset.repo_id=YOUR_HF_USERNAME/so101_pick_place_480p30 --policy.type=act --policy.device=cuda --policy.push_to_hub=true --policy.repo_id=YOUR_HF_USERNAME/act_pick_place_480p --output_dir=outputs/train/act_so101_480p30 --job_name=act_so101_480p30 --batch_size=8 --steps=100000 --wandb.enable=false
```

Training consumes the dataset exactly as recorded, so the policy sees the same
camera name (`front`), 640x480 resolution, 30 FPS, and RGB color format used
during collection.

## 8. 480p30 rollout command

```bat
lerobot-rollout --strategy.type=base --robot.type=so101_follower --robot.port=COM6 --robot.id=my_follower_arm --robot.cameras="{front: {type: opencv, index_or_path: 1, width: 640, height: 480, fps: 30, fourcc: MJPG}}" --policy.path=YOUR_HF_USERNAME/act_pick_place_480p --task="Pick up the red cube and place it in the blue bin" --duration=30 --fps=30 --display_data=true
```

The voice assistant launches exactly this command (as an argument list via
`subprocess.Popen`, never through a shell) when you ask it to run a policy
skill, and it refuses to launch if the skill's camera profile differs in any
way from the recording profile in `config.yaml`.

## 9. Starting the voice assistant

```bat
conda activate lerobot
cd C:\Users\deepg\robot_agent
set OPENAI_API_KEY=sk-your-key
python main.py
```

Controls:

| Input | Action |
| --- | --- |
| `Enter` (empty line) | start push-to-talk recording |
| `Enter` (while recording) | stop recording and send |
| `Esc` | cancel recording and return to typed mode |
| type text + `Enter` | send a typed command (works whenever not recording) |
| `estop` | **local emergency stop** - no GPT, no internet needed |
| `quit` | clean shutdown |
| `Ctrl+C` | clean shutdown |

The microphone **never restarts automatically** - each recording requires a
fresh Enter press. `python main.py --text-only` runs without audio devices.

Things to say or type:

- "enter manual mode" / "enter AI mode" / "hold"
- "list skills", then "run skill three" or "run the wave"
- "run the pick-and-place policy for 30 seconds"
- "stop the policy"
- "what's the robot status?", "what's the camera status?"
- "take a snapshot", "preview the camera"
- "print the test record command" / "print the full record command"

## 10. Adding policies to skills.yaml

After training finishes, add the checkpoint to `skills.yaml`:

```yaml
skills:
  my_new_skill:
    type: policy
    policy_path: YOUR_HF_USERNAME/act_my_new_skill_480p   # Hub id or local dir
    task: Describe the task exactly as during recording
    duration_seconds: 30
    camera:
      name: front
      index: 1
      width: 640
      height: 480
      fps: 30
      fourcc: MJPG
```

Rules enforced by the app:

- The AI can only execute skills present in this registry - never arbitrary
  motions and **never raw servo/joint targets**.
- The `camera` block must match the recording profile in `config.yaml`
  exactly (name, index, resolution, FPS, FOURCC, color format), or the launch
  is rejected.
- Missing or placeholder (`YOUR_HF_USERNAME`) policy paths are rejected with a
  clear message.

## 11. Switching manual / AI / hold

- **Manual** ("enter manual mode"): the leader arm on COM5 drives the follower
  on COM6 in-process. Any running policy rollout is terminated *first* -
  only one component may own COM6 at a time.
- **AI** ("enter AI mode"): the robot idles and the assistant may run
  registered skills on request. Starting a policy rollout disconnects the
  in-process robot connection before the subprocess opens COM6.
- **Hold** ("hold" / "stop"): immediately cancels saved actions and policy
  rollout and freezes. Any motor, camera, subprocess, or API exception also
  drops the system into HOLD automatically. Skills never repeat on their own
  after completing.

## 12. Emergency stop

Type `estop` (or `emergency stop`) at the console at any time. This path is
**completely local**: it does not use GPT, the OpenAI API, or any network. It
terminates the rollout subprocess (and waits for it to exit), stops
teleoperation, and disconnects the follower and leader arms.

## 13. Safe shutdown

Type `quit`, or press `Ctrl+C` (or `Esc` then `quit`). Shutdown always cleans
up, in order: policy subprocess (terminate + wait), teleoperation thread,
follower arm, leader arm, camera (released in `finally` blocks), and audio
streams.

---

## Development

Run the test suite (no hardware, no API key, no audio devices required - all
hardware is mocked):

```bat
pytest tests -v
```

Formatting, lint, and type checks:

```bat
ruff format .
ruff check .
mypy .
```

### Project layout

```
robot_agent\
├── main.py                  entry point, CLI flags, cleanup handling
├── realtime_voice.py        OpenAI Realtime GA session, push-to-talk,
│                            transactional tool-call ledger
├── robot_controller.py      state machine, COM6 ownership, poses/motions,
│                            local emergency stop
├── policy_runner.py         lerobot-rollout subprocess supervisor
├── camera_manager.py        strict camera profiles, diagnostic, snapshots
├── skill_registry.py        skills.yaml validation + numbered lookup
├── dataset_commands.py      exact Windows command generation (print-only)
├── config.yaml              hardware + camera + realtime configuration
├── skills.yaml              the only skills the AI may execute
└── tests\                   mock-based unit tests
```

### Tool-call correctness

Every `function_call` emitted by the Realtime model receives **exactly one**
matching `function_call_output`. Tool turns are transactional: if an
OpenAI/API/transport error occurs mid-turn, that turn (and only that turn) is
rolled back and its dangling conversation items are deleted, so history never
contains an unfinished function call. This prevents the
"No tool output found for function call" failure. See
`tests/test_tool_call_history.py`.

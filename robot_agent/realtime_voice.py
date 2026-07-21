"""OpenAI Realtime (GA) voice assistant with transactional tool calls.

Key design points
-----------------
* Uses the GA Realtime WebSocket interface from the official ``openai`` SDK
  (``client.realtime.connect``), model ``gpt-realtime-2`` and a natural
  AI-generated voice (``marin`` by default).  The assistant always discloses
  that its voice is AI-generated.
* Push-to-talk: Enter begins recording, Enter again stops and submits, the
  microphone NEVER restarts automatically, and Escape returns to typed mode.
  Typed commands are accepted whenever no recording is active.
* OPENAI_API_KEY is read from the environment only.
* Tool-call correctness: every ``function_call`` the model emits receives
  exactly one matching ``function_call_output``.  Tool turns are transactional:
  a turn is only committed once all of its calls have outputs, and if an
  OpenAI/API/transport error occurs mid-turn the whole turn is rolled back
  (the dangling items are deleted from the server conversation) so history
  never contains an unfinished function call.  This prevents the classic
  "No tool output found for function call" failure.
* Local emergency stop: typing ``estop`` (or ``emergency stop`` / ``stop!``)
  is handled locally and never goes through GPT or the network.

The pure-logic pieces (:class:`ToolCallLedger`, :class:`ToolDispatcher`) are
separate from the network/audio loop so they can be unit tested without
hardware, audio devices, or an API key.
"""

from __future__ import annotations

import base64
import json
import logging
import os
import queue
import sys
import threading
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from camera_manager import CameraManager
    from robot_controller import RobotController
    from skill_registry import SkillRegistry

logger = logging.getLogger(__name__)

AI_VOICE_DISCLOSURE = (
    "Heads up: this assistant speaks with an AI-generated voice. "
    "It is not a recording of a real person."
)

LOCAL_ESTOP_COMMANDS = {"estop", "e-stop", "emergency stop", "stop!", "!stop"}
LOCAL_QUIT_COMMANDS = {"quit", "exit", ":q"}

# The Realtime API rejects client-generated conversation item ids longer than
# 32 characters ("Invalid 'item.id': string too long.").
MAX_ITEM_ID_LENGTH = 32


def make_item_id(prefix: str = "itm") -> str:
    """Generate a client-side conversation item id of at most 32 characters.

    Client-generated ids are only used where the client must know the id in
    advance (e.g. so a failed tool turn can delete its dangling
    ``function_call_output`` items server-side).  Everywhere else the server
    is left to generate item ids.  Never use this for ``call_id``: the
    server-provided ``call_id`` must be echoed back verbatim.
    """
    safe_prefix = prefix[:6]
    remaining = MAX_ITEM_ID_LENGTH - len(safe_prefix) - 1
    return f"{safe_prefix}_{uuid.uuid4().hex[:remaining]}"

SYSTEM_INSTRUCTIONS = """\
You are the voice interface for a Hugging Face LeRobot SO-101 robot arm
workstation. Always begin the very first spoken response of a session by
disclosing that your voice is AI-generated.

Hard rules you must never break:
1. You may only move the robot through the provided tools. You must NEVER
   invent, compute, or transmit raw servo targets, joint angles, motor IDs, or
   torque values. If the user asks for a specific joint angle or raw motor
   command, refuse and offer saved poses, saved motions, or registered
   policies instead.
2. You may only run skills that appear in list_skills(). If the user asks for
   an unknown skill, say it is not registered and list what is available.
3. Users may refer to skills by number ("run skill three"); pass the user's
   words (e.g. "three" or "3") directly to the tools - they resolve numbers.
4. Safety words: if the user says anything like "stop", "halt", "freeze", or
   "hold", immediately call enter_hold_mode() or stop_policy() as appropriate
   before saying anything else.
5. Only one thing may own the follower arm's serial port at a time; the tools
   enforce this. Report tool errors honestly and briefly.
6. Never chain robot motions the user did not ask for, and never repeat a
   skill after it completes unless the user asks again.
Otherwise, chat naturally and keep answers short and friendly.
"""


# ---------------------------------------------------------------------------
# Tool schema (GA Realtime "tools" format)
# ---------------------------------------------------------------------------
def _tool(
    name: str,
    description: str,
    properties: dict[str, Any] | None = None,
    required: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "type": "function",
        "name": name,
        "description": description,
        "parameters": {
            "type": "object",
            "properties": properties or {},
            "required": required or [],
        },
    }


TOOL_SCHEMAS: list[dict[str, Any]] = [
    _tool(
        "enter_manual_mode",
        "Switch to manual leader->follower teleoperation. Stops any running policy first.",
    ),
    _tool(
        "enter_ai_mode",
        "Switch to AI mode so registered skills (poses, motions, policies) can be run.",
    ),
    _tool(
        "enter_hold_mode",
        "Immediately stop all motion (saved actions and policy rollout) and hold.",
    ),
    _tool("list_skills", "List the registered skills with their numbers, names, and types."),
    _tool(
        "run_saved_pose",
        "Move to a saved named pose. Accepts a pose name.",
        {"name": {"type": "string", "description": "Saved pose name."}},
        ["name"],
    ),
    _tool(
        "run_saved_motion",
        "Replay a saved motion. Accepts a skill name or number reference like 'three'.",
        {"name": {"type": "string", "description": "Saved motion / skill name or number."}},
        ["name"],
    ),
    _tool(
        "run_policy",
        "Run a trained LeRobot policy skill from the registry via lerobot-rollout.",
        {
            "skill_name": {
                "type": "string",
                "description": "Registered skill name or number reference.",
            },
            "task_instruction": {
                "type": "string",
                "description": "Task text passed to the policy. Omit to use the skill's default.",
            },
            "duration_seconds": {
                "type": "number",
                "description": "Rollout duration in seconds. Omit to use the skill's default.",
            },
        },
        ["skill_name"],
    ),
    _tool("stop_policy", "Stop the running policy rollout immediately and wait for it to exit."),
    _tool("robot_status", "Report the state machine, mode, port ownership, and connections."),
    _tool("camera_status", "Report the configured camera profile and whether it is open."),
    _tool(
        "capture_camera_snapshot",
        "Capture one JPG snapshot from the front camera at its full configured resolution.",
    ),
    _tool(
        "preview_camera",
        "Open a live camera preview window at the exact configured profile.",
        {
            "duration_seconds": {
                "type": "number",
                "description": "How long to preview (default 10s).",
            }
        },
    ),
    _tool(
        "print_test_record_command",
        "Print (but never execute) the exact Windows command to record 5 test episodes.",
    ),
    _tool(
        "print_full_record_command",
        "Print (but never execute) the exact Windows command to record 50 training episodes.",
    ),
]


# ---------------------------------------------------------------------------
# Transactional tool-call ledger
# ---------------------------------------------------------------------------
class LedgerError(RuntimeError):
    """Raised when tool-call bookkeeping invariants would be violated."""


@dataclass
class ToolCallRecord:
    call_id: str
    name: str
    arguments: str
    item_id: str | None = None  # server item id of the function_call
    output: str | None = None
    output_item_id: str | None = None  # client-chosen id of the output item
    committed: bool = False


@dataclass
class ToolCallLedger:
    """Guarantees: one output per call; unfinished calls are never committed.

    Lifecycle per call:
        begin_call() -> attach_output() -> commit_call()
    On any turn failure, ``rollback_pending()`` discards every uncommitted
    call and returns the conversation item ids that must be deleted server-side
    so no dangling ``function_call`` (or orphan output) remains in history.
    """

    _records: dict[str, ToolCallRecord] = field(default_factory=dict)
    _committed_order: list[str] = field(default_factory=list)

    def begin_call(
        self, call_id: str, name: str, arguments: str, item_id: str | None = None
    ) -> ToolCallRecord:
        if not call_id:
            raise LedgerError("Function call is missing a call_id.")
        if call_id in self._records:
            raise LedgerError(f"Duplicate function call id {call_id!r}.")
        record = ToolCallRecord(call_id=call_id, name=name, arguments=arguments, item_id=item_id)
        self._records[call_id] = record
        return record

    def attach_output(
        self, call_id: str, output: str, output_item_id: str | None = None
    ) -> ToolCallRecord:
        record = self._records.get(call_id)
        if record is None:
            raise LedgerError(f"No function call with id {call_id!r} was begun.")
        if record.output is not None:
            raise LedgerError(
                f"Function call {call_id!r} already has an output; "
                "each call must receive exactly one output."
            )
        record.output = output
        record.output_item_id = output_item_id
        return record

    def commit_call(self, call_id: str) -> ToolCallRecord:
        record = self._records.get(call_id)
        if record is None:
            raise LedgerError(f"No function call with id {call_id!r} was begun.")
        if record.output is None:
            raise LedgerError(
                f"Refusing to commit function call {call_id!r} without an output. "
                "An unfinished function call must never enter conversation history."
            )
        if not record.committed:
            record.committed = True
            self._committed_order.append(call_id)
        return record

    def rollback_pending(self) -> list[str]:
        """Drop all uncommitted calls; return conversation item ids to delete."""
        to_delete: list[str] = []
        for call_id in [cid for cid, r in self._records.items() if not r.committed]:
            record = self._records.pop(call_id)
            if record.item_id:
                to_delete.append(record.item_id)
            if record.output_item_id:
                to_delete.append(record.output_item_id)
        return to_delete

    # -- views used by the loop and tests ---------------------------------
    @property
    def pending_call_ids(self) -> list[str]:
        return [cid for cid, r in self._records.items() if not r.committed]

    @property
    def committed_call_ids(self) -> list[str]:
        return list(self._committed_order)

    def get(self, call_id: str) -> ToolCallRecord:
        record = self._records.get(call_id)
        if record is None:
            raise LedgerError(f"No function call with id {call_id!r}.")
        return record

    def assert_consistent(self) -> None:
        """Every committed call has exactly one output; no half-committed state."""
        for cid in self._committed_order:
            record = self._records[cid]
            if record.output is None:
                raise LedgerError(f"Committed call {cid!r} has no output.")


# ---------------------------------------------------------------------------
# Tool dispatcher
# ---------------------------------------------------------------------------
class ToolDispatcher:
    """Executes assistant tool calls against the real components.

    Tool execution failures are NOT transport failures: they still produce
    exactly one (error) output for the call, so the turn commits.  Only
    OpenAI/API/socket errors trigger a turn rollback in the voice loop.
    """

    def __init__(
        self,
        controller: RobotController,
        camera: CameraManager,
        skills: SkillRegistry,
        command_generators: dict[str, Callable[[], str]],
    ) -> None:
        self.controller = controller
        self.camera = camera
        self.skills = skills
        self.command_generators = command_generators

    def dispatch(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        try:
            result = self._dispatch_inner(name, arguments)
            return {"ok": True, "result": result}
        except Exception as exc:  # tool errors become the call's single output
            logger.exception("Tool %s failed", name)
            try:
                # Any tool exception must leave the robot in HOLD.
                self.controller.enter_hold_mode()
            except Exception:
                logger.exception("Failed to force HOLD after tool error")
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    def _dispatch_inner(self, name: str, args: dict[str, Any]) -> Any:
        if name == "enter_manual_mode":
            return self.controller.enter_manual_mode()
        if name == "enter_ai_mode":
            return self.controller.enter_ai_mode()
        if name == "enter_hold_mode":
            return self.controller.enter_hold_mode()
        if name == "list_skills":
            return self.skills.list_skills()
        if name == "run_saved_pose":
            return self.controller.run_saved_pose(str(args["name"]))
        if name == "run_saved_motion":
            skill_name = self.skills.resolve(str(args["name"]))
            skill = self.skills.get(skill_name)
            if skill["type"] != "saved_motion":
                raise ValueError(f"Skill {skill_name!r} is not a saved motion.")
            return self.controller.run_saved_motion(skill["motion_name"])
        if name == "run_policy":
            skill_name = self.skills.resolve(str(args["skill_name"]))
            skill = self.skills.get(skill_name)
            task = args.get("task_instruction") or skill.get("task") or ""
            duration = float(args.get("duration_seconds") or skill.get("duration_seconds") or 0)
            return self.controller.run_policy(skill_name, task, duration)
        if name == "stop_policy":
            return self.controller.stop_policy()
        if name == "robot_status":
            return self.controller.status()
        if name == "camera_status":
            return self.camera.status()
        if name == "capture_camera_snapshot":
            path = self.camera.capture_snapshot()
            return f"Snapshot saved to {path} at the full configured resolution."
        if name == "preview_camera":
            duration = float(args.get("duration_seconds") or 10.0)
            frames = self.camera.preview(duration_s=duration)
            return f"Preview closed after {frames} frames at the configured profile."
        if name in self.command_generators:
            return self.command_generators[name]()
        # Unknown tool name: reject loudly (also covers raw-servo attempts).
        raise ValueError(f"Unknown tool {name!r}. Raw joint/servo commands are not available.")


# ---------------------------------------------------------------------------
# Audio I/O (lazy imports so tests never need sounddevice)
# ---------------------------------------------------------------------------
class MicrophoneRecorder:
    """Explicit start/stop microphone capture.  Never restarts on its own."""

    def __init__(self, sample_rate: int, on_chunk: Callable[[bytes], None]) -> None:
        self.sample_rate = sample_rate
        self.on_chunk = on_chunk
        self._stream: Any | None = None

    @property
    def recording(self) -> bool:
        return self._stream is not None

    def start(self) -> None:
        if self._stream is not None:
            return
        import sounddevice as sd

        def _callback(indata: Any, _frames: int, _time: Any, status: Any) -> None:
            if status:
                logger.warning("Mic status: %s", status)
            self.on_chunk(bytes(indata))

        stream = sd.RawInputStream(
            samplerate=self.sample_rate,
            channels=1,
            dtype="int16",
            callback=_callback,
        )
        stream.start()
        self._stream = stream

    def stop(self) -> None:
        stream = self._stream
        self._stream = None
        if stream is not None:
            try:
                stream.stop()
            finally:
                stream.close()


class SpeakerPlayer:
    """Plays PCM16 audio deltas as they stream in."""

    def __init__(self, sample_rate: int) -> None:
        self.sample_rate = sample_rate
        self._queue: queue.Queue[bytes | None] = queue.Queue()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()

    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="speaker", daemon=True)
        self._thread.start()

    def play(self, pcm: bytes) -> None:
        self._queue.put(pcm)

    def flush(self) -> None:
        """Drop queued audio (used when the user interrupts)."""
        try:
            while True:
                self._queue.get_nowait()
        except queue.Empty:
            pass

    def stop(self) -> None:
        self._stop.set()
        self._queue.put(None)
        thread = self._thread
        self._thread = None
        if thread is not None:
            thread.join(timeout=2.0)

    def _run(self) -> None:
        try:
            import sounddevice as sd

            with sd.RawOutputStream(
                samplerate=self.sample_rate, channels=1, dtype="int16"
            ) as stream:
                while not self._stop.is_set():
                    chunk = self._queue.get()
                    if chunk is None:
                        break
                    stream.write(chunk)
        except Exception:
            logger.exception("Speaker playback stopped")


# ---------------------------------------------------------------------------
# The realtime session loop
# ---------------------------------------------------------------------------
class RealtimeVoiceAssistant:
    def __init__(
        self,
        dispatcher: ToolDispatcher,
        controller: RobotController,
        model: str = "gpt-realtime-2",
        voice: str = "marin",
        sample_rate: int = 24000,
        transcription_model: str = "gpt-4o-mini-transcribe",
        enable_audio: bool = True,
    ) -> None:
        self.dispatcher = dispatcher
        self.controller = controller
        self.model = model
        self.voice = voice
        self.sample_rate = sample_rate
        self.transcription_model = transcription_model
        self.enable_audio = enable_audio
        self.ledger = ToolCallLedger()
        self._ledger_lock = threading.Lock()
        self._connection: Any | None = None
        self._send_lock = threading.Lock()
        self._shutdown = threading.Event()
        self.player = SpeakerPlayer(sample_rate)
        self.mic = MicrophoneRecorder(sample_rate, self._on_mic_chunk)

    # ------------------------------------------------------------------
    # connection / session
    # ------------------------------------------------------------------
    def run(self) -> None:
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise SystemExit(
                "OPENAI_API_KEY is not set. Set it in this shell first, e.g.\n"
                "  set OPENAI_API_KEY=sk-...        (cmd)\n"
                '  $env:OPENAI_API_KEY="sk-..."     (PowerShell)\n'
                "The key is read from the environment only."
            )
        from openai import OpenAI

        client = OpenAI()  # picks up OPENAI_API_KEY from the environment
        print(AI_VOICE_DISCLOSURE)
        print(f"Connecting to Realtime model {self.model} (voice: {self.voice}) ...")
        with client.realtime.connect(model=self.model) as connection:
            self._connection = connection
            self._send(self._session_update_event())
            if self.enable_audio:
                self.player.start()
            listener = threading.Thread(
                target=self._event_loop, args=(connection,), name="realtime-events", daemon=True
            )
            listener.start()
            try:
                self._console_loop()
            finally:
                self._shutdown.set()
                self.mic.stop()
                self.player.stop()
                self._connection = None

    def _session_update_event(self) -> dict[str, Any]:
        return {
            "type": "session.update",
            "session": {
                "type": "realtime",
                "model": self.model,
                "output_modalities": ["audio"] if self.enable_audio else ["text"],
                "instructions": SYSTEM_INSTRUCTIONS,
                "audio": {
                    "input": {
                        "format": {"type": "audio/pcm", "rate": self.sample_rate},
                        # Push-to-talk: no server VAD, no auto-responses.
                        "turn_detection": None,
                        "transcription": {"model": self.transcription_model},
                    },
                    "output": {
                        "format": {"type": "audio/pcm", "rate": self.sample_rate},
                        "voice": self.voice,
                    },
                },
                "tools": TOOL_SCHEMAS,
                "tool_choice": "auto",
            },
        }

    def _send(self, event: dict[str, Any]) -> None:
        connection = self._connection
        if connection is None:
            raise RuntimeError("Realtime connection is not open.")
        with self._send_lock:
            connection.send(event)

    # ------------------------------------------------------------------
    # microphone / push-to-talk
    # ------------------------------------------------------------------
    def _on_mic_chunk(self, pcm: bytes) -> None:
        try:
            self._send(
                {
                    "type": "input_audio_buffer.append",
                    "audio": base64.b64encode(pcm).decode("ascii"),
                }
            )
        except Exception:
            logger.exception("Failed to stream mic audio; stopping recording.")
            self.mic.stop()

    def start_recording(self) -> None:
        if not self.enable_audio:
            print("[text-only mode] Audio is disabled; type your message instead.")
            return
        self.player.flush()
        self.mic.start()
        print("[recording] Press Enter to stop and send. Press Esc to cancel.")

    def stop_recording_and_submit(self) -> None:
        self.mic.stop()
        try:
            self._send({"type": "input_audio_buffer.commit"})
            self._send({"type": "response.create"})
        except Exception:
            logger.exception("Failed to submit recording")
        print("[sent] (microphone off - it never restarts automatically)")

    def cancel_recording(self) -> None:
        self.mic.stop()
        try:
            self._send({"type": "input_audio_buffer.clear"})
        except Exception:
            logger.exception("Failed to clear input audio buffer")
        print("[cancelled] Back to typed mode.")

    def send_text(self, text: str) -> None:
        self._send(
            {
                "type": "conversation.item.create",
                "item": {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": text}],
                },
            }
        )
        self._send({"type": "response.create"})

    # ------------------------------------------------------------------
    # console loop (typed commands + push-to-talk)
    # ------------------------------------------------------------------
    def _console_loop(self) -> None:
        print(
            "\nControls:\n"
            "  Enter (empty line)  start push-to-talk recording\n"
            "  Enter (again)       stop recording and send\n"
            "  Esc                 cancel recording / stay in typed mode\n"
            "  type + Enter        send a typed command\n"
            "  'estop'             LOCAL emergency stop (no GPT, no internet)\n"
            "  'quit'              clean shutdown\n"
        )
        if os.name == "nt":
            self._console_loop_windows()
        else:
            self._console_loop_lines()

    def handle_local_command(self, text: str) -> bool:
        """Handle commands that must work without OpenAI. True if handled."""
        lowered = text.strip().lower()
        if lowered in LOCAL_ESTOP_COMMANDS:
            print(self.controller.emergency_stop())
            return True
        if lowered in LOCAL_QUIT_COMMANDS:
            self._shutdown.set()
            return True
        return False

    def _console_loop_windows(self) -> None:  # pragma: no cover - needs msvcrt
        import msvcrt
        import time as _time

        buffer = ""
        sys.stdout.write("> ")
        sys.stdout.flush()
        while not self._shutdown.is_set():
            if not msvcrt.kbhit():  # type: ignore[attr-defined]
                _time.sleep(0.02)
                continue
            ch = msvcrt.getwch()  # type: ignore[attr-defined]
            if ch == "\x1b":  # Escape
                if self.mic.recording:
                    self.cancel_recording()
                buffer = ""
                sys.stdout.write("\n> ")
                sys.stdout.flush()
            elif ch in ("\r", "\n"):
                sys.stdout.write("\n")
                text = buffer.strip()
                buffer = ""
                if self.mic.recording:
                    self.stop_recording_and_submit()
                elif text:
                    if not self.handle_local_command(text):
                        self.send_text(text)
                else:
                    self.start_recording()
                sys.stdout.write("> ")
                sys.stdout.flush()
            elif ch == "\x08":  # Backspace
                if buffer:
                    buffer = buffer[:-1]
                    sys.stdout.write("\b \b")
                    sys.stdout.flush()
            elif ch == "\x03":  # Ctrl+C
                raise KeyboardInterrupt
            else:
                if not self.mic.recording:
                    buffer += ch
                    sys.stdout.write(ch)
                    sys.stdout.flush()

    def _console_loop_lines(self) -> None:
        """Fallback for non-Windows terminals: line-based push-to-talk."""
        while not self._shutdown.is_set():
            try:
                line = input("> ")
            except EOFError:
                break
            text = line.strip()
            if self.mic.recording:
                if text.lower() == "esc":
                    self.cancel_recording()
                else:
                    self.stop_recording_and_submit()
                continue
            if not text:
                self.start_recording()
                continue
            if not self.handle_local_command(text):
                self.send_text(text)

    # ------------------------------------------------------------------
    # server events
    # ------------------------------------------------------------------
    def _event_loop(self, connection: Any) -> None:
        try:
            for event in connection:
                if self._shutdown.is_set():
                    break
                self._handle_event(event)
        except Exception:
            if not self._shutdown.is_set():
                logger.exception("Realtime event loop ended unexpectedly")

    def _handle_event(self, event: Any) -> None:
        etype = getattr(event, "type", None) or (
            event.get("type") if isinstance(event, dict) else None
        )
        if etype in ("response.output_audio.delta", "response.audio.delta"):
            delta = getattr(event, "delta", None) or event.get("delta", "")
            if delta:
                self.player.play(base64.b64decode(delta))
        elif etype in (
            "response.output_audio_transcript.delta",
            "response.audio_transcript.delta",
            "response.output_text.delta",
        ):
            delta = getattr(event, "delta", None) or ""
            if delta:
                sys.stdout.write(delta)
                sys.stdout.flush()
        elif etype in ("response.output_audio_transcript.done", "response.output_text.done"):
            sys.stdout.write("\n")
            sys.stdout.flush()
        elif etype == "response.done":
            self._handle_response_done(event)
        elif etype == "error":
            error = getattr(event, "error", None)
            message = getattr(error, "message", None) or str(error)
            logger.error("Realtime API error: %s", message)
            print(f"\n[api error] {message}")

    def _extract_function_calls(self, event: Any) -> list[dict[str, Any]]:
        response = getattr(event, "response", None)
        output = getattr(response, "output", None) or []
        calls = []
        for item in output:
            item_type = getattr(item, "type", None) or (
                item.get("type") if isinstance(item, dict) else None
            )
            if item_type == "function_call":

                def _get(obj: Any, key: str) -> Any:
                    return getattr(obj, key, None) if not isinstance(obj, dict) else obj.get(key)

                calls.append(
                    {
                        "call_id": _get(item, "call_id"),
                        "name": _get(item, "name"),
                        "arguments": _get(item, "arguments") or "{}",
                        "item_id": _get(item, "id"),
                    }
                )
        return calls

    def _handle_response_done(self, event: Any) -> None:
        calls = self._extract_function_calls(event)
        if not calls:
            return
        self.process_tool_calls(calls)

    def process_tool_calls(self, calls: list[dict[str, Any]]) -> None:
        """Transactional tool turn: all calls answered + committed, or rolled back."""
        with self._ledger_lock:
            try:
                for call in calls:
                    self.ledger.begin_call(
                        call_id=call["call_id"],
                        name=call["name"],
                        arguments=call["arguments"],
                        item_id=call.get("item_id"),
                    )
                for call in calls:
                    try:
                        arguments = json.loads(call["arguments"]) if call["arguments"] else {}
                    except json.JSONDecodeError:
                        arguments = {"_malformed_arguments": call["arguments"]}
                    print(f"\n[tool] {call['name']}({call['arguments']})")
                    result = self.dispatcher.dispatch(call["name"], arguments)
                    output = json.dumps(result, default=str)
                    # A client-generated id is required here (and only here):
                    # if a later send in this turn fails, the rollback must be
                    # able to delete this output item from server history.
                    output_item_id = make_item_id("fco")
                    # Send the output BEFORE committing locally; if the send
                    # blows up we roll the whole turn back.
                    self._send(
                        {
                            "type": "conversation.item.create",
                            "item": {
                                "id": output_item_id,
                                "type": "function_call_output",
                                "call_id": call["call_id"],
                                "output": output,
                            },
                        }
                    )
                    self.ledger.attach_output(call["call_id"], output, output_item_id)
                    self.ledger.commit_call(call["call_id"])
                self.ledger.assert_consistent()
                self._send({"type": "response.create"})
            except Exception:
                logger.exception("Tool turn failed; rolling back this turn only.")
                self._rollback_turn()

    def _rollback_turn(self) -> None:
        """Delete every dangling item from this failed turn (and only this turn)."""
        item_ids = self.ledger.rollback_pending()
        for item_id in item_ids:
            try:
                self._send({"type": "conversation.item.delete", "item_id": item_id})
            except Exception:
                logger.exception("Could not delete dangling item %s", item_id)
        print(
            "\n[recovered] That tool request failed and was rolled back; "
            "the conversation is still healthy - just ask again."
        )


def build_command_generators(
    robot_cfg: dict[str, Any],
    teleop_cfg: dict[str, Any],
    camera_profile: Any,
    dataset_cfg: dict[str, Any],
) -> dict[str, Callable[[], str]]:
    """The two print-only dataset command tools."""
    import dataset_commands as dc

    def _test() -> str:
        cmd = dc.build_test_record_command(robot_cfg, teleop_cfg, camera_profile, dataset_cfg)
        print("\n--- 5-episode TEST recording command (copy/paste; NOT executed) ---")
        print(cmd)
        return cmd

    def _full() -> str:
        cmd = dc.build_full_record_command(robot_cfg, teleop_cfg, camera_profile, dataset_cfg)
        print("\n--- 50-episode TRAINING recording command (copy/paste; NOT executed) ---")
        print(cmd)
        return cmd

    return {
        "print_test_record_command": _test,
        "print_full_record_command": _full,
    }

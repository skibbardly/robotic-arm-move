"""Tool-call correctness: one output per call, transactional turns, rollback.

These tests target the exact failure the previous implementation hit:
"No tool output found for function call" - i.e. a function_call item entering
conversation history without its matching function_call_output.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from camera_manager import (
    CAP_PROP_FOURCC,
    CAP_PROP_FPS,
    CAP_PROP_FRAME_HEIGHT,
    CAP_PROP_FRAME_WIDTH,
    CameraManager,
    CameraProfile,
    fourcc_to_int,
)
from realtime_voice import (
    MAX_ITEM_ID_LENGTH,
    LedgerError,
    RealtimeVoiceAssistant,
    ToolCallLedger,
    ToolDispatcher,
    make_item_id,
)
from robot_controller import RobotController
from skill_registry import SkillRegistry
from tests.mocks import FakeCv2, FakeLeader, FakePolicyRunner, FakeRobot, FakeVideoCapture


# ---------------------------------------------------------------------------
# ToolCallLedger unit tests
# ---------------------------------------------------------------------------
def test_every_call_gets_exactly_one_output() -> None:
    ledger = ToolCallLedger()
    ledger.begin_call("call_1", "robot_status", "{}", item_id="item_1")
    ledger.attach_output("call_1", '{"ok": true}', output_item_id="out_1")
    ledger.commit_call("call_1")
    ledger.assert_consistent()
    assert ledger.committed_call_ids == ["call_1"]
    assert ledger.pending_call_ids == []


def test_second_output_for_same_call_is_rejected() -> None:
    ledger = ToolCallLedger()
    ledger.begin_call("call_1", "robot_status", "{}")
    ledger.attach_output("call_1", "a")
    with pytest.raises(LedgerError, match="exactly one output"):
        ledger.attach_output("call_1", "b")


def test_unfinished_call_cannot_be_committed() -> None:
    """An unfinished function call must never enter conversation history."""
    ledger = ToolCallLedger()
    ledger.begin_call("call_1", "run_policy", "{}")
    with pytest.raises(LedgerError, match="without an output"):
        ledger.commit_call("call_1")


def test_missing_call_id_rejected() -> None:
    ledger = ToolCallLedger()
    with pytest.raises(LedgerError):
        ledger.begin_call("", "x", "{}")


def test_duplicate_call_id_rejected() -> None:
    ledger = ToolCallLedger()
    ledger.begin_call("call_1", "x", "{}")
    with pytest.raises(LedgerError, match="Duplicate"):
        ledger.begin_call("call_1", "x", "{}")


def test_rollback_discards_only_uncommitted_calls() -> None:
    """A failed turn rolls back that turn only; earlier turns stay committed."""
    ledger = ToolCallLedger()
    # Turn 1: committed successfully.
    ledger.begin_call("call_1", "robot_status", "{}", item_id="item_1")
    ledger.attach_output("call_1", "ok", output_item_id="out_1")
    ledger.commit_call("call_1")
    # Turn 2: fails midway (output item was created but the turn broke).
    ledger.begin_call("call_2", "run_policy", "{}", item_id="item_2")
    ledger.attach_output("call_2", "partial", output_item_id="out_2")
    ledger.begin_call("call_3", "stop_policy", "{}", item_id="item_3")

    to_delete = ledger.rollback_pending()

    assert sorted(to_delete) == ["item_2", "item_3", "out_2"]
    assert ledger.committed_call_ids == ["call_1"]
    assert ledger.pending_call_ids == []
    ledger.assert_consistent()


# ---------------------------------------------------------------------------
# End-to-end turn processing against a fake connection
# ---------------------------------------------------------------------------
class FakeConnection:
    def __init__(self, fail_on: str | None = None) -> None:
        self.sent: list[dict[str, Any]] = []
        self.fail_on = fail_on

    def send(self, event: dict[str, Any]) -> None:
        if self.fail_on and event.get("type") == self.fail_on:
            raise ConnectionError("simulated OpenAI API failure")
        # Mirror the real Realtime API validation: client-generated item ids
        # longer than 32 characters are rejected.
        item = event.get("item")
        if isinstance(item, dict) and item.get("id") is not None:
            item_id = item["id"]
            if len(item_id) > MAX_ITEM_ID_LENGTH:
                raise ValueError(
                    f"Invalid 'item.id': string too long. Expected maximum length "
                    f"{MAX_ITEM_ID_LENGTH}, but received length {len(item_id)}."
                )
        self.sent.append(event)


def make_assistant(fail_on: str | None = None) -> tuple[RealtimeVoiceAssistant, FakeConnection]:
    skills = SkillRegistry.from_dict(
        {
            "skills": {
                "wave": {"type": "saved_motion", "file": "m.json", "motion_name": "wave"},
            }
        }
    )
    runner = FakePolicyRunner()
    controller = RobotController(
        robot_cfg={"type": "so101_follower", "port": "COM6", "id": "f"},
        teleop_cfg={"type": "so101_leader", "port": "COM5", "id": "l"},
        policy_runner=runner,
        robot_factory=lambda cfg: FakeRobot(),
        leader_factory=lambda cfg: FakeLeader(),
    )
    profile = CameraProfile()
    cv2 = FakeCv2(
        FakeVideoCapture(
            actual={
                CAP_PROP_FRAME_WIDTH: 640,
                CAP_PROP_FRAME_HEIGHT: 480,
                CAP_PROP_FPS: 30,
                CAP_PROP_FOURCC: fourcc_to_int("MJPG"),
            }
        )
    )
    camera = CameraManager(profile, cv2_module=cv2)
    dispatcher = ToolDispatcher(
        controller,
        camera,
        skills,
        command_generators={
            "print_test_record_command": lambda: "cmd-test",
            "print_full_record_command": lambda: "cmd-full",
        },
    )
    assistant = RealtimeVoiceAssistant(dispatcher, controller, enable_audio=False)
    connection = FakeConnection(fail_on=fail_on)
    assistant._connection = connection
    return assistant, connection


def test_successful_turn_sends_one_output_per_call_then_response() -> None:
    assistant, connection = make_assistant()
    assistant.process_tool_calls(
        [
            {"call_id": "call_a", "name": "robot_status", "arguments": "{}", "item_id": "item_a"},
            {"call_id": "call_b", "name": "camera_status", "arguments": "{}", "item_id": "item_b"},
        ]
    )
    outputs = [e for e in connection.sent if e["type"] == "conversation.item.create"]
    assert len(outputs) == 2
    assert {o["item"]["call_id"] for o in outputs} == {"call_a", "call_b"}
    assert all(o["item"]["type"] == "function_call_output" for o in outputs)
    # Exactly one response.create closes the turn.
    assert [e["type"] for e in connection.sent].count("response.create") == 1
    assert assistant.ledger.committed_call_ids == ["call_a", "call_b"]


def test_tool_exception_still_produces_one_output() -> None:
    """A tool that raises still yields exactly one (error) output; turn commits."""
    assistant, connection = make_assistant()
    assistant.process_tool_calls(
        [
            {
                "call_id": "call_x",
                "name": "run_saved_motion",
                "arguments": json.dumps({"name": "unknown_skill"}),
                "item_id": "item_x",
            },
        ]
    )
    outputs = [e for e in connection.sent if e["type"] == "conversation.item.create"]
    assert len(outputs) == 1
    payload = json.loads(outputs[0]["item"]["output"])
    assert payload["ok"] is False
    assert "unknown_skill" in payload["error"]
    assert assistant.ledger.committed_call_ids == ["call_x"]


def test_api_failure_rolls_back_the_turn() -> None:
    """If sending the output fails, the turn is rolled back: the dangling
    function_call item is deleted and nothing is committed."""
    assistant, connection = make_assistant(fail_on="conversation.item.create")
    assistant.process_tool_calls(
        [
            {"call_id": "call_y", "name": "robot_status", "arguments": "{}", "item_id": "item_y"},
        ]
    )
    # Nothing committed, nothing pending.
    assert assistant.ledger.committed_call_ids == []
    assert assistant.ledger.pending_call_ids == []
    # The dangling function_call item was deleted from server history.
    deletes = [e for e in connection.sent if e["type"] == "conversation.item.delete"]
    assert [d["item_id"] for d in deletes] == ["item_y"]
    # No response.create for the failed turn.
    assert all(e["type"] != "response.create" for e in connection.sent)


def test_failed_turn_does_not_poison_next_turn() -> None:
    """After a rollback the next tool turn works normally (turn isolation)."""
    assistant, connection = make_assistant(fail_on="conversation.item.create")
    assistant.process_tool_calls(
        [
            {"call_id": "call_1", "name": "robot_status", "arguments": "{}", "item_id": "item_1"},
        ]
    )
    connection.fail_on = None  # API healthy again
    assistant.process_tool_calls(
        [
            {"call_id": "call_2", "name": "robot_status", "arguments": "{}", "item_id": "item_2"},
        ]
    )
    assert assistant.ledger.committed_call_ids == ["call_2"]
    outputs = [e for e in connection.sent if e["type"] == "conversation.item.create"]
    assert len(outputs) == 1
    assert outputs[0]["item"]["call_id"] == "call_2"


def test_malformed_arguments_still_get_an_output() -> None:
    assistant, connection = make_assistant()
    assistant.process_tool_calls(
        [
            {
                "call_id": "call_m",
                "name": "robot_status",
                "arguments": "{not json",
                "item_id": "item_m",
            },
        ]
    )
    outputs = [e for e in connection.sent if e["type"] == "conversation.item.create"]
    assert len(outputs) == 1
    assert assistant.ledger.committed_call_ids == ["call_m"]


def test_local_emergency_stop_works_without_openai() -> None:
    """The local 'estop' command never touches the network/connection."""
    assistant, _ = make_assistant()
    assistant._connection = None  # simulate no internet / no OpenAI session
    handled = assistant.handle_local_command("estop")
    assert handled is True
    assert assistant.controller.state.value == "DISCONNECTED"
    assert assistant.controller.status()["policy_running"] is False


def test_unknown_tool_name_rejected_with_output() -> None:
    """Raw-servo style tools do not exist; they get a rejecting output."""
    assistant, connection = make_assistant()
    assistant.process_tool_calls(
        [
            {
                "call_id": "call_r",
                "name": "send_raw_joint_targets",
                "arguments": json.dumps({"joint1": 90}),
                "item_id": "item_r",
            },
        ]
    )
    outputs = [e for e in connection.sent if e["type"] == "conversation.item.create"]
    payload = json.loads(outputs[0]["item"]["output"])
    assert payload["ok"] is False
    assert "Raw joint/servo commands are not available" in payload["error"]


# ---------------------------------------------------------------------------
# Realtime API item id length limit (max 32 characters)
# ---------------------------------------------------------------------------
def test_make_item_id_never_exceeds_realtime_limit() -> None:
    """Every client-generated item id fits the API's 32-character maximum."""
    for prefix in ("itm", "fco", "item_fco", "a_very_long_prefix_indeed", ""):
        for _ in range(100):
            item_id = make_item_id(prefix) if prefix else make_item_id()
            assert len(item_id) <= MAX_ITEM_ID_LENGTH, (prefix, item_id)


def test_make_item_id_is_unique_and_prefixed() -> None:
    ids = {make_item_id("fco") for _ in range(1000)}
    assert len(ids) == 1000
    assert all(i.startswith("fco_") for i in ids)


def test_robot_status_output_has_valid_item_id_and_matching_call_id() -> None:
    """robot_status yields exactly one function_call_output whose client id
    respects the 32-character limit (no 'Invalid item.id' API error) and whose
    call_id is the server-provided one, untouched."""
    assistant, connection = make_assistant()
    server_call_id = "call_robot_status_1"
    assistant.process_tool_calls(
        [
            {
                "call_id": server_call_id,
                "name": "robot_status",
                "arguments": "{}",
                "item_id": "item_rs1",
            },
        ]
    )
    # The FakeConnection raises on ids > 32 chars, so reaching here already
    # proves no Realtime API item-id error occurred.  Check invariants too:
    outputs = [e for e in connection.sent if e["type"] == "conversation.item.create"]
    assert len(outputs) == 1
    item = outputs[0]["item"]
    assert item["type"] == "function_call_output"
    assert item["call_id"] == server_call_id  # exact server call_id echoed back
    assert item["id"] is not None
    assert len(item["id"]) <= MAX_ITEM_ID_LENGTH
    payload = json.loads(item["output"])
    assert payload["ok"] is True
    # Turn committed: exactly one output for the call, then one response.create.
    assert assistant.ledger.committed_call_ids == [server_call_id]
    assert assistant.ledger.get(server_call_id).output_item_id == item["id"]
    assert [e["type"] for e in connection.sent].count("response.create") == 1


def test_all_client_generated_item_ids_fit_limit_across_a_multi_call_turn() -> None:
    """Every conversation.item.create sent by the client uses an id of at most
    32 characters (or no id at all, letting the server generate one)."""
    assistant, connection = make_assistant()
    assistant.process_tool_calls(
        [
            {"call_id": "call_a", "name": "robot_status", "arguments": "{}", "item_id": "it_a"},
            {"call_id": "call_b", "name": "camera_status", "arguments": "{}", "item_id": "it_b"},
            {"call_id": "call_c", "name": "list_skills", "arguments": "{}", "item_id": "it_c"},
        ]
    )
    assistant.send_text("hello robot")
    creates = [e for e in connection.sent if e["type"] == "conversation.item.create"]
    assert creates  # sanity: the turn really produced items
    for event in creates:
        item_id = event["item"].get("id")
        assert item_id is None or len(item_id) <= MAX_ITEM_ID_LENGTH, event

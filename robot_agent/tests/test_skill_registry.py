"""Skill registry: unknown skills rejected, numbered references resolve."""

from __future__ import annotations

import pytest

from skill_registry import SkillRegistry, SkillValidationError, UnknownSkillError

REGISTRY = {
    "skills": {
        "pick_place_red_cube": {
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
        },
        "wave": {
            "type": "saved_motion",
            "file": "so101_motions.json",
            "motion_name": "wave",
        },
        "nod": {
            "type": "saved_motion",
            "file": "so101_motions.json",
            "motion_name": "nod",
        },
    }
}


@pytest.fixture()
def registry() -> SkillRegistry:
    return SkillRegistry.from_dict(REGISTRY)


def test_known_skill_lookup(registry: SkillRegistry) -> None:
    assert registry.get("wave")["type"] == "saved_motion"


def test_unknown_skill_rejected(registry: SkillRegistry) -> None:
    with pytest.raises(UnknownSkillError):
        registry.get("backflip")
    with pytest.raises(UnknownSkillError):
        registry.resolve("backflip")


def test_empty_reference_rejected(registry: SkillRegistry) -> None:
    with pytest.raises(UnknownSkillError):
        registry.resolve("   ")


def test_resolve_by_exact_and_case_insensitive_name(registry: SkillRegistry) -> None:
    assert registry.resolve("wave") == "wave"
    assert registry.resolve("WAVE") == "wave"
    assert registry.resolve("Pick_Place_Red_Cube") == "pick_place_red_cube"


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("1", "pick_place_red_cube"),
        ("2", "wave"),
        ("3", "nod"),
        ("skill 3", "nod"),
        ("skill three", "nod"),
        ("run skill three", "nod"),
        ("number two", "wave"),
        ("the third", "nod"),
        ("third", "nod"),
        ("#2", "wave"),
    ],
)
def test_numbered_requests(registry: SkillRegistry, query: str, expected: str) -> None:
    """'Run skill three' style references resolve by list position."""
    assert registry.resolve(query) == expected


def test_out_of_range_number_rejected(registry: SkillRegistry) -> None:
    with pytest.raises(UnknownSkillError):
        registry.resolve("skill 99")
    with pytest.raises(UnknownSkillError):
        registry.resolve("twenty")


def test_list_skills_is_numbered_and_stable(registry: SkillRegistry) -> None:
    listed = registry.list_skills()
    assert [entry["number"] for entry in listed] == [1, 2, 3]
    assert [entry["name"] for entry in listed] == ["pick_place_red_cube", "wave", "nod"]
    assert listed[0]["policy_path"] == "user/act_pick_place_1080p"


def test_policy_skill_requires_full_camera_profile() -> None:
    bad = {
        "skills": {
            "p": {
                "type": "policy",
                "policy_path": "user/x",
                "task": "t",
                "duration_seconds": 10,
                "camera": {
                    "name": "front",
                    "index": 1,
                    "width": 1920,
                    "height": 1080,
                },  # missing fps + fourcc
            }
        }
    }
    with pytest.raises(SkillValidationError, match="fps"):
        SkillRegistry.from_dict(bad)


def test_invalid_type_rejected() -> None:
    with pytest.raises(SkillValidationError, match="invalid type"):
        SkillRegistry.from_dict({"skills": {"x": {"type": "raw_servo"}}})


def test_empty_registry_rejected() -> None:
    with pytest.raises(SkillValidationError):
        SkillRegistry.from_dict({"skills": {}})

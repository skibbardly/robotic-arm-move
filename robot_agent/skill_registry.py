"""Loads and validates skills.yaml.

The AI assistant may only execute skills defined in the registry.  Unknown
skill names are rejected, and users may refer to skills by number ("run skill
three") using the stable numbering produced by :meth:`SkillRegistry.list_skills`.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml

VALID_TYPES = {"policy", "saved_motion", "saved_pose"}

_NUMBER_WORDS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
    "first": 1,
    "second": 2,
    "third": 3,
    "fourth": 4,
    "fifth": 5,
    "sixth": 6,
    "seventh": 7,
    "eighth": 8,
    "ninth": 9,
    "tenth": 10,
}


class UnknownSkillError(KeyError):
    """Raised for any skill name/number not present in the registry."""


class SkillValidationError(ValueError):
    """Raised when skills.yaml is malformed."""


class SkillRegistry:
    def __init__(self, skills: dict[str, dict[str, Any]]) -> None:
        self._skills = skills
        # Insertion order defines the stable numbering used by list_skills().
        self._ordered_names = list(skills.keys())

    # ------------------------------------------------------------------
    @classmethod
    def from_file(cls, path: str | Path) -> SkillRegistry:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Skill registry not found: {path}")
        with open(path, encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        return cls.from_dict(raw)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> SkillRegistry:
        skills = raw.get("skills")
        if not isinstance(skills, dict) or not skills:
            raise SkillValidationError("skills.yaml must contain a non-empty 'skills' mapping.")
        for name, skill in skills.items():
            cls._validate_skill(name, skill)
        return cls(skills)

    @staticmethod
    def _validate_skill(name: str, skill: Any) -> None:
        if not isinstance(skill, dict):
            raise SkillValidationError(f"Skill {name!r} must be a mapping.")
        stype = skill.get("type")
        if stype not in VALID_TYPES:
            raise SkillValidationError(
                f"Skill {name!r} has invalid type {stype!r}; expected one of {sorted(VALID_TYPES)}."
            )
        if stype == "policy":
            for key in ("policy_path", "task", "duration_seconds", "camera"):
                if key not in skill:
                    raise SkillValidationError(f"Policy skill {name!r} is missing {key!r}.")
            camera = skill["camera"]
            if not isinstance(camera, dict):
                raise SkillValidationError(f"Policy skill {name!r}: camera must be a mapping.")
            for key in ("name", "index", "width", "height", "fps", "fourcc"):
                if key not in camera:
                    raise SkillValidationError(
                        f"Policy skill {name!r}: camera profile is missing {key!r}. "
                        "Rollout must pin the exact recording profile."
                    )
        elif stype == "saved_motion":
            for key in ("file", "motion_name"):
                if key not in skill:
                    raise SkillValidationError(f"Saved-motion skill {name!r} is missing {key!r}.")
        elif stype == "saved_pose":
            for key in ("file", "pose_name"):
                if key not in skill:
                    raise SkillValidationError(f"Saved-pose skill {name!r} is missing {key!r}.")

    # ------------------------------------------------------------------
    @property
    def names(self) -> list[str]:
        return list(self._ordered_names)

    def get(self, name: str) -> dict[str, Any]:
        """Strict lookup by exact registered name."""
        if name not in self._skills:
            raise UnknownSkillError(
                f"Unknown skill {name!r}. Registered skills: {self._ordered_names}"
            )
        return self._skills[name]

    def resolve(self, query: str) -> str:
        """Resolve a user reference (name, number, or number word) to a skill name.

        Accepts e.g. "wave", "3", "skill 3", "skill three", "number three",
        "the third one".  Raises :class:`UnknownSkillError` otherwise.
        """
        if not isinstance(query, str) or not query.strip():
            raise UnknownSkillError("Empty skill reference.")
        q = query.strip().lower()

        # Exact name match first (case-insensitive).
        for name in self._ordered_names:
            if q == name.lower():
                return name

        index = self._parse_number(q)
        if index is not None:
            if 1 <= index <= len(self._ordered_names):
                return self._ordered_names[index - 1]
            raise UnknownSkillError(
                f"There is no skill number {index}; only "
                f"{len(self._ordered_names)} skills are registered."
            )

        raise UnknownSkillError(
            f"Unknown skill {query!r}. Registered skills: {self._ordered_names}"
        )

    @staticmethod
    def _parse_number(q: str) -> int | None:
        m = re.fullmatch(r"(?:run\s+)?(?:skill|number|no\.?|#)?\s*(\d+)", q)
        if m:
            return int(m.group(1))
        for word, value in _NUMBER_WORDS.items():
            if re.fullmatch(
                rf"(?:run\s+)?(?:skill\s+|number\s+|the\s+)?{word}(?:\s+(?:one|skill))?", q
            ):
                return value
        return None

    def list_skills(self) -> list[dict[str, Any]]:
        """Numbered summaries for the assistant and the console."""
        out = []
        for i, name in enumerate(self._ordered_names, start=1):
            skill = self._skills[name]
            entry: dict[str, Any] = {
                "number": i,
                "name": name,
                "type": skill["type"],
            }
            if skill["type"] == "policy":
                entry["task"] = skill.get("task")
                entry["duration_seconds"] = skill.get("duration_seconds")
                entry["policy_path"] = skill.get("policy_path")
            else:
                entry["file"] = skill.get("file")
            out.append(entry)
        return out

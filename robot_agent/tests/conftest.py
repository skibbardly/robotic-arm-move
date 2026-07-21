"""Shared fixtures.  All tests run without physical hardware.

The project modules live one directory up; add it to sys.path so the tests
can be run either from the project root (`pytest tests`) or from anywhere.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

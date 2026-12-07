"""Strict, version-aware editorial assessment helpers."""
from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path


def prose_hash(prose: str) -> str:
    return hashlib.sha256(prose.encode("utf-8")).hexdigest()


def validate_axes(parsed, expected: tuple[str, ...], notes_key: str) -> list[dict]:
    """Reject incomplete, duplicate, unknown, or nonnumeric assessments."""
    if not isinstance(parsed, dict) or set(parsed) != {"axes"}:
        raise ValueError("Expected one axes object")
    axes = parsed["axes"]
    if not isinstance(axes, list) or len(axes) != len(expected):
        raise ValueError("Incorrect number of assessment axes")
    by_name = {}
    for item in axes:
        if not isinstance(item, dict) or set(item) != {"name", "score", notes_key, "recommendation"}:
            raise ValueError("Invalid axis fields")
        name, score = item["name"], item["score"]
        if not isinstance(name, str) or name not in expected or name in by_name:
            raise ValueError("Duplicate or unknown assessment axis")
        if type(score) not in (int, float) or not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("Assessment score must be a finite number in [0, 1]")
        notes = item[notes_key]
        if not isinstance(notes, list) or len(notes) > 3 or any(not isinstance(n, str) or not n.strip() for n in notes):
            raise ValueError("Invalid assessment notes")
        if not isinstance(item["recommendation"], str) or not item["recommendation"].strip():
            raise ValueError("Missing assessment recommendation")
        by_name[name] = item
    return [by_name[name] for name in expected]


def save_assessment(path: Path, data: dict) -> None:
    """Atomically publish a report, including explicit failure records."""
    temp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as f:
            temp = Path(f.name)
            json.dump(data, f, indent=4, ensure_ascii=False, allow_nan=False)
            f.write("\n")
        os.replace(temp, path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)

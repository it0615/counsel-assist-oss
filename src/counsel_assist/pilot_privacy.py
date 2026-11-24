from __future__ import annotations

import re
from typing import Any


_DIRECT_IDENTIFIER_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("korean_mobile", re.compile(r"(?<!\d)01[016789][ -]?\d{3,4}[ -]?\d{4}(?!\d)")),
    ("resident_registration", re.compile(r"(?<!\d)\d{6}[ -]?[1-4]\d{6}(?!\d)")),
    ("payment_card", re.compile(r"(?<!\d)(?:\d[ -]?){15,16}(?!\d)")),
)
_ALLOWED_METADATA_KEYS = {"source", "scenario_id", "replay_pack_id"}
_ALLOWED_SOURCES = {"deidentified_manual", "deidentified_replay"}


class DirectIdentifierDetected(ValueError):
    def __init__(self, code: str) -> None:
        super().__init__("direct identifier detected in pilot input")
        self.code = code


def validate_deidentified_text(value: str | None) -> None:
    if value is None:
        return
    for code, pattern in _DIRECT_IDENTIFIER_PATTERNS:
        if pattern.search(value):
            raise DirectIdentifierDetected(code)


def validate_session_metadata(metadata: dict[str, Any]) -> None:
    if set(metadata) - _ALLOWED_METADATA_KEYS:
        raise ValueError("pilot session metadata contains an unsupported field")
    source = metadata.get("source")
    if source not in _ALLOWED_SOURCES:
        raise ValueError("pilot session source must be deidentified manual or replay")
    for value in metadata.values():
        if isinstance(value, str):
            validate_deidentified_text(value)

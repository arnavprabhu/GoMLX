# SPDX-License-Identifier: Apache-2.0
"""Shared per-request model residency (`keep_alive` / `ttl`) parsing."""

import math
import re

ResidencyValue = int | float | str

_PLAIN_NUMBER_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)$")
_DURATION_FULL_RE = re.compile(r"^(?:(?:\d+(?:\.\d*)?|\.\d+)(?:ms|s|m|h|d))+$")
_DURATION_TOKEN_RE = re.compile(r"(?P<num>\d+(?:\.\d*)?|\.\d+)(?P<unit>ms|s|m|h|d)")

_UNIT_SECONDS: dict[str, float] = {
    "ms": 0.001,
    "s": 1.0,
    "m": 60.0,
    "h": 3600.0,
    "d": 86400.0,
}


def _parse_numeric_seconds(value: float, *, field_name: str) -> int:
    if not math.isfinite(value):
        raise ValueError(f"{field_name} must be a finite number or duration string.")
    if value == -1.0:
        return -1
    if value < 0.0:
        raise ValueError(
            f"{field_name} must be -1 (keep loaded), 0 (unload immediately), "
            f"or a positive duration/seconds; got {value!r}."
        )
    if value == 0.0:
        return 0
    return max(1, round(value))


def parse_keep_alive(value: object, *, field_name: str = "keep_alive") -> int:
    """Parse an Ollama-style duration string or numeric seconds into residency seconds.

    Returns:
        -1 to keep the model loaded without idle TTL expiration,
        0 to unload immediately after active leases drain, or
        a positive integer number of seconds.

    Raises:
        ValueError: If the value is malformed, non-finite, boolean, or negative below -1.
    """
    if isinstance(value, bool):
        raise ValueError(
            f"{field_name} must be a duration string or number, not a boolean."
        )
    if isinstance(value, int):
        if value == -1 or value >= 0:
            return value
        raise ValueError(
            f"{field_name} must be -1 (keep loaded), 0 (unload immediately), "
            f"or a positive duration/seconds; got {value!r}."
        )
    if isinstance(value, float):
        return _parse_numeric_seconds(value, field_name=field_name)
    if not isinstance(value, str):
        raise ValueError(
            f"{field_name} must be a duration string (e.g. '5m', '1h30m') "
            f"or number in seconds; got {type(value).__name__}."
        )

    raw = value.strip()
    if not raw:
        raise ValueError(f"{field_name} cannot be empty.")

    if _PLAIN_NUMBER_RE.match(raw):
        return _parse_numeric_seconds(float(raw), field_name=field_name)

    if not _DURATION_FULL_RE.match(raw):
        raise ValueError(
            f"Invalid {field_name} duration {value!r}. Expected -1, 0, seconds, "
            "or an Ollama-style duration such as '30s', '10m', or '1h30m'."
        )

    total_seconds = 0.0
    for match in _DURATION_TOKEN_RE.finditer(raw):
        total_seconds += float(match.group("num")) * _UNIT_SECONDS[match.group("unit")]
    return _parse_numeric_seconds(total_seconds, field_name=field_name)


def resolve_residency_seconds(
    keep_alive: ResidencyValue | None,
    ttl: ResidencyValue | None,
) -> int | None:
    """Resolve and cross-validate optional ``keep_alive`` and ``ttl`` fields."""
    if keep_alive is None and ttl is None:
        return None
    parsed_keep_alive = (
        parse_keep_alive(keep_alive, field_name="keep_alive")
        if keep_alive is not None
        else None
    )
    parsed_ttl = parse_keep_alive(ttl, field_name="ttl") if ttl is not None else None
    if (
        parsed_keep_alive is not None
        and parsed_ttl is not None
        and parsed_keep_alive != parsed_ttl
    ):
        raise ValueError(
            f"Conflicting residency values: keep_alive={keep_alive!r} "
            f"({parsed_keep_alive}s) and ttl={ttl!r} ({parsed_ttl}s)."
        )
    return parsed_keep_alive if parsed_keep_alive is not None else parsed_ttl

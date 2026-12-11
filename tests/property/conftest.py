# SPDX-License-Identifier: Apache-2.0
"""Hypothesis profile configuration for GoMLX property-based tests."""

from __future__ import annotations

import os
from typing import Any

from hypothesis import HealthCheck, settings

_SUPPRESSED = [
    HealthCheck.too_slow,
    HealthCheck.function_scoped_fixture,
    HealthCheck.filter_too_much,
]

_CI_MAX_EXAMPLES = 35
_CI_STATEFUL_STEP_COUNT = 15
_DEEP_MAX_EXAMPLES = 500
_DEEP_STATEFUL_STEP_COUNT = 50

settings.register_profile(
    "ci",
    max_examples=_CI_MAX_EXAMPLES,
    stateful_step_count=_CI_STATEFUL_STEP_COUNT,
    deadline=None,
    derandomize=False,
    suppress_health_check=_SUPPRESSED,
)

settings.register_profile(
    "deep",
    max_examples=_DEEP_MAX_EXAMPLES,
    stateful_step_count=_DEEP_STATEFUL_STEP_COUNT,
    deadline=None,
    derandomize=False,
    suppress_health_check=_SUPPRESSED,
)

_ACTIVE_PROFILE = os.environ.get("HYPOTHESIS_PROFILE", "ci")
settings.load_profile(_ACTIVE_PROFILE)


def profile_settings(
    *,
    ci_max_examples: int | None = None,
    ci_stateful_step_count: int | None = None,
    **kwargs: Any,
) -> settings:
    """Return Hypothesis settings scaled proportionally to the active profile.

    Under ``HYPOTHESIS_PROFILE=ci`` (the default), ``ci_max_examples`` and
    ``ci_stateful_step_count`` apply directly so PR runs stay fast. Under
    deeper profiles such as ``HYPOTHESIS_PROFILE=deep``, both values scale
    proportionally to the active profile's limits.
    """
    active = settings.default
    resolved: dict[str, Any] = dict(kwargs)
    if ci_max_examples is not None:
        scaled_examples = max(
            1,
            round(ci_max_examples * (active.max_examples / _CI_MAX_EXAMPLES)),
        )
        resolved["max_examples"] = min(scaled_examples, active.max_examples)
    if ci_stateful_step_count is not None:
        scaled_steps = max(
            1,
            round(
                ci_stateful_step_count
                * (active.stateful_step_count / _CI_STATEFUL_STEP_COUNT)
            ),
        )
        resolved["stateful_step_count"] = min(scaled_steps, active.stateful_step_count)
    return settings(**resolved)

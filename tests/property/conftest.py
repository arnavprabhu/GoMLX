# SPDX-License-Identifier: Apache-2.0
"""Hypothesis profile configuration for GoMLX property-based tests."""

from __future__ import annotations

import os

from hypothesis import HealthCheck, settings

_SUPPRESSED = [
    HealthCheck.too_slow,
    HealthCheck.function_scoped_fixture,
    HealthCheck.filter_too_much,
]

settings.register_profile(
    "ci",
    max_examples=35,
    stateful_step_count=15,
    deadline=None,
    derandomize=False,
    suppress_health_check=_SUPPRESSED,
)

settings.register_profile(
    "deep",
    max_examples=500,
    deadline=None,
    derandomize=False,
    suppress_health_check=_SUPPRESSED,
)

_ACTIVE_PROFILE = os.environ.get("HYPOTHESIS_PROFILE", "ci")
settings.load_profile(_ACTIVE_PROFILE)

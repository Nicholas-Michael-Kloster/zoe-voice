"""Opaque-box 4-tier E2E test suite for Frontier Zoe full user-level computer access.

Targets the two live HTTP service entry points:
- Voice / Talk Bridge: http://127.0.0.1:8767/
- Zoe Frontier OS Workbench: http://127.0.0.1:8780/

Pure Python 3.14 standard library only.
"""

from __future__ import annotations

FEATURE_AREAS: dict[str, str] = {
    "E1": "Live service health, capabilities, & non-interactive readiness",
    "E2": "Host filesystem R/W/list/delete outside /tmp",
    "E3": "Shell command execution as cowboy without confirmation prompts",
    "E4": "Desktop applications & browser automation",
    "E5": "Configured MCPs & skills execution",
    "E6": "Frontier Zoe agent execution (agy.real & /api/talk)",
}

TIER_MODULES: dict[int, str] = {
    1: "tests_e2e_frontier_access.test_tier1_features",
    2: "tests_e2e_frontier_access.test_tier2_boundaries",
    3: "tests_e2e_frontier_access.test_tier3_combinations",
    4: "tests_e2e_frontier_access.test_tier4_scenarios",
}

EXPECTED_COUNTS: dict[int, int] = {
    1: 36,
    2: 36,
    3: 15,
    4: 6,
}

__all__ = [
    "FEATURE_AREAS",
    "TIER_MODULES",
    "EXPECTED_COUNTS",
]

"""CLI runner for the opaque-box 4-tier Frontier Zoe E2E test suite."""

from __future__ import annotations

import argparse
import importlib
import os
import sys
import unittest
from typing import Iterable

from tests_e2e_frontier_access import TIER_MODULES
from tests_e2e_frontier_access.client import (
    DEFAULT_FRONTIER_URL,
    DEFAULT_SLOW_TIMEOUT,
    DEFAULT_VOICE_URL,
    find_leftover_e2e_artifacts,
)


def _iter_test_cases(suite: unittest.TestSuite) -> Iterable[unittest.TestCase]:
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from _iter_test_cases(item)
        else:
            yield item


def _parse_tiers(tier_arg: str) -> list[int]:
    if tier_arg == "all":
        return [1, 2, 3, 4]
    val = int(tier_arg)
    if val not in TIER_MODULES:
        raise ValueError(f"Unsupported tier: {tier_arg}")
    return [val]


def _load_tier_suites(
    tiers: list[int],
    patterns: list[str] | None = None,
) -> tuple[unittest.TestSuite, list[tuple[int, list[str]]]]:
    loader = unittest.TestLoader()
    if patterns:
        loader.testNamePatterns = [
            p if ("*" in p or "?" in p) else f"*{p}*" for p in patterns
        ]
    master = unittest.TestSuite()
    per_tier_ids: list[tuple[int, list[str]]] = []
    for tier in tiers:
        mod = importlib.import_module(TIER_MODULES[tier])
        tier_suite = loader.loadTestsFromModule(mod)
        ids = [case.id() for case in _iter_test_cases(tier_suite)]
        per_tier_ids.append((tier, ids))
        master.addTests(tier_suite)
    return master, per_tier_ids


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m tests_e2e_frontier_access",
        description="Opaque-box 4-tier E2E test runner for Frontier Zoe (:8767 & :8780).",
    )
    parser.add_argument(
        "--tier",
        choices=["1", "2", "3", "4", "all"],
        default="all",
        help="Select test tier to list or run (default: all).",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="Discover and print tests without making HTTP calls, then exit 0.",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run against in-process contract-faithful HTTP mock servers.",
    )
    parser.add_argument(
        "--voice-url",
        default=None,
        help=f"Override Voice Bridge base URL (default env ZOE_VOICE_URL or {DEFAULT_VOICE_URL}).",
    )
    parser.add_argument(
        "--frontier-url",
        default=None,
        help=f"Override Frontier OS base URL (default env ZOE_FRONTIER_URL or {DEFAULT_FRONTIER_URL}).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=None,
        help=f"Override slow agent/talk timeout in seconds (default {DEFAULT_SLOW_TIMEOUT}).",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Verbose unittest output.",
    )
    parser.add_argument(
        "-f",
        "--failfast",
        action="store_true",
        help="Stop on first test failure or error.",
    )
    parser.add_argument(
        "-k",
        dest="patterns",
        action="append",
        default=None,
        metavar="PATTERN",
        help="Filter test methods matching substring/glob PATTERN.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    tiers = _parse_tiers(args.tier)

    suite, per_tier_ids = _load_tier_suites(tiers, patterns=args.patterns)
    if args.list:
        total = 0
        for tier, ids in per_tier_ids:
            for tid in ids:
                print(f"T{tier} {tid}")
            total += len(ids)
        counts_str = ", ".join(f"Tier {tier}={len(ids)}" for tier, ids in per_tier_ids)
        print(f"Summary: {counts_str} (Total={total})")
        return 0

    prev_env = {
        "ZOE_VOICE_URL": os.environ.get("ZOE_VOICE_URL"),
        "ZOE_FRONTIER_URL": os.environ.get("ZOE_FRONTIER_URL"),
        "ZOE_E2E_TIMEOUT": os.environ.get("ZOE_E2E_TIMEOUT"),
    }

    cluster = None
    try:
        if args.self_test:
            from tests_e2e_frontier_access.mock_servers import MockFrontierCluster

            cluster = MockFrontierCluster()
            voice_url, frontier_url = cluster.start()
            os.environ["ZOE_VOICE_URL"] = voice_url
            os.environ["ZOE_FRONTIER_URL"] = frontier_url
        else:
            if args.voice_url:
                os.environ["ZOE_VOICE_URL"] = args.voice_url
            if args.frontier_url:
                os.environ["ZOE_FRONTIER_URL"] = args.frontier_url

        if args.timeout is not None:
            os.environ["ZOE_E2E_TIMEOUT"] = str(args.timeout)

        verbosity = 2 if args.verbose else 1
        runner = unittest.TextTestRunner(
            stream=sys.stdout,
            verbosity=verbosity,
            failfast=args.failfast,
        )
        result = runner.run(suite)
    finally:
        if cluster is not None:
            cluster.stop()
        for key, old_val in prev_env.items():
            if old_val is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old_val

    leftovers = find_leftover_e2e_artifacts()
    if leftovers:
        print(
            "ERROR: Leftover E2E scratch/mock artifacts detected in /home/cowboy/: "
            + ", ".join(str(p) for p in leftovers),
            file=sys.stderr,
        )
        return 1

    if result.testsRun == 0:
        print("ERROR: 0 tests executed.", file=sys.stderr)
        return 1

    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())

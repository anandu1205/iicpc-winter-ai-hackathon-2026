"""Validate raw public-replay evidence and calculate practice metrics."""

from __future__ import annotations

from collections.abc import Sequence
from math import ceil, isclose, isfinite
from statistics import median
from typing import TypedDict

from benchmarks.replay import PracticeRequest, ReplayEvidence


class TrialEvidence(ReplayEvidence):
    peak_allocated_mib: float


MEDIAN_METRICS = (
    "exact_request_fraction",
    "p95_ttft_ms",
    "max_steady_stream_gap_ms",
    "p95_steady_max_gap_ms",
    "makespan_ms",
    "throughput_tokens_per_s",
    "peak_allocated_mib",
)


def p95(values: Sequence[float]) -> float:
    """Nearest-rank p95, with the first sorted element at rank one."""
    if not values:
        raise ValueError("p95 needs at least one observation.")
    return sorted(values)[ceil(0.95 * len(values)) - 1]


def trial_metrics(
    requests: Sequence[PracticeRequest],
    raw: TrialEvidence,
    expected: dict[str, list[int]],
    *,
    pressure: bool,
) -> dict:
    specs = {request["request_id"]: request for request in requests}
    tokens = raw["token_ids"]
    arrivals = raw["scheduled_arrival_ms"]
    commits = raw["commit_ms"]
    if not specs or len(specs) != len(requests) or any(
        table.keys() != specs.keys() for table in (tokens, arrivals, commits, expected)
    ):
        raise ValueError("The fixture, oracle and trial must cover the same unique requests.")

    first_token_delays = []
    steady_gaps = {}
    mismatches = []
    for request_id, spec in specs.items():
        arrival = arrivals[request_id]
        timestamps = commits[request_id]
        actual = tokens[request_id]
        reference = expected[request_id]
        budget = spec["output_tokens"]
        if budget < 1 or len(actual) != budget or len(timestamps) != budget:
            raise ValueError(f"Incomplete or over-budget evidence for {request_id}.")
        if len(reference) != budget or any(type(value) is not int for value in reference):
            raise ValueError(f"Invalid oracle sequence for {request_id}.")
        if any(type(value) is not int for value in actual):
            raise ValueError(f"Non-integer token evidence for {request_id}.")
        if (
            not isfinite(arrival) or arrival < 0
            or any(not isfinite(value) for value in timestamps)
            or timestamps[0] < arrival
            or any(a > b for a, b in zip(timestamps, timestamps[1:]))
        ):
            raise ValueError(f"Invalid commit chronology for {request_id}.")

        first_token_delays.append(timestamps[0] - arrival)
        if pressure and spec.get("steady"):
            if len(timestamps) < 2:
                raise ValueError(f"Steady stream {request_id} has no token gap.")
            steady_gaps[request_id] = max(b - a for a, b in zip(timestamps, timestamps[1:]))
        if actual != reference:
            index = next(i for i, (a, b) in enumerate(zip(actual, reference)) if a != b)
            mismatches.append({
                "request_id": request_id,
                "token_index": index,
                "actual": actual[index],
                "expected": reference[index],
            })

    trigger = 0.0
    if pressure:
        if len(steady_gaps) != 4 or any(len(commits[key]) < 4 for key in steady_gaps):
            raise ValueError("Pressure requires four steady streams with a fourth commit.")
        trigger = min(commits[key][3] for key in steady_gaps)
    for request_id, spec in specs.items():
        offset = trigger if pressure and not spec.get("steady") else 0.0
        if not isclose(arrivals[request_id], spec["arrival_ms"] + offset, rel_tol=0, abs_tol=1e-6):
            raise ValueError(f"Recorded release time contradicts the fixture for {request_id}.")

    if not isfinite(raw["peak_allocated_mib"]) or raw["peak_allocated_mib"] < 0:
        raise ValueError("Invalid peak GPU allocation.")

    makespan = max(times[-1] for times in commits.values()) - min(arrivals.values())
    output_count = sum(map(len, tokens.values()))
    exact = len(specs) - len(mismatches)
    return {
        "request_count": len(specs),
        "exact_requests": exact,
        "exact_request_fraction": exact / len(specs),
        "first_mismatch_per_request": mismatches,
        "p95_ttft_ms": p95(first_token_delays),
        "steady_stream_max_gaps_ms": steady_gaps,
        "max_steady_stream_gap_ms": max(steady_gaps.values()) if pressure else None,
        "p95_steady_max_gap_ms": p95(list(steady_gaps.values())) if pressure else None,
        "makespan_ms": makespan,
        "emitted_tokens": output_count,
        "throughput_tokens_per_s": output_count * 1000 / makespan if makespan else None,
        "peak_allocated_mib": raw["peak_allocated_mib"],
    }


def summarize_trials(trials: Sequence[dict]) -> dict:
    if len(trials) != 3:
        raise ValueError("The public protocol requires exactly three trials.")
    medians = {}
    for name in MEDIAN_METRICS:
        values = [trial[name] for trial in trials]
        medians[name] = None if any(value is None for value in values) else median(values)
    return {
        "medians": medians,
        "worst_exact_request_fraction": min(trial["exact_request_fraction"] for trial in trials),
        "all_trials_exact": all(trial["exact_request_fraction"] == 1.0 for trial in trials),
    }

"""Replay released requests and collect raw evidence outside the engine."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from heapq import heappop, heappush
from time import monotonic_ns, sleep
from typing import Literal, NotRequired, Protocol, TypedDict

from src.baseline_engine import Emit, Request


NS_PER_MS = 1_000_000
NS_PER_SECOND = 1_000_000_000
MAX_COMMITS_PER_STEP = 8


class PracticeRequest(Request):
    steady: NotRequired[bool]


class ReplayEvidence(TypedDict):
    token_ids: dict[str, list[int]]
    scheduled_arrival_ms: dict[str, float]
    commit_ms: dict[str, list[float]]


class Engine(Protocol):
    def step(self, arrivals: list[Request], emit: Emit) -> None: ...


def replay(
    engine: Engine,
    workload: Literal["burst", "pressure"],
    requests: Sequence[PracticeRequest],
    *,
    clock_ns: Callable[[], int] = monotonic_ns,
    wait: Callable[[float], None] = sleep,
    deadline_seconds: float = 90.0,
) -> ReplayEvidence:
    """Run one fresh replay. The caller owns model setup, warmup and provenance."""
    budgets = {request["request_id"]: request["output_tokens"] for request in requests}
    if len(budgets) != len(requests):
        raise ValueError("Replay request IDs must be unique.")

    pressure = workload == "pressure"
    steady_ids = {request["request_id"] for request in requests if request.get("steady")}
    pending: list[tuple[int, int, PracticeRequest]] = []
    after_trigger: list[tuple[int, int, PracticeRequest]] = []
    for index, request in enumerate(requests):
        entry = (round(request["arrival_ms"] * NS_PER_MS), index, request)
        if pressure and request["request_id"] not in steady_ids:
            after_trigger.append(entry)
        else:
            heappush(pending, entry)

    tokens: dict[str, list[int]] = {request_id: [] for request_id in budgets}
    commits: dict[str, list[float]] = {request_id: [] for request_id in budgets}
    scheduled: dict[str, float] = {}
    unfinished = len(requests)
    in_flight = 0
    trigger_ns: int | None = None
    in_step = False
    step_counts: dict[str, int] = {}
    deadline_ns = round(deadline_seconds * NS_PER_SECOND)
    start_ns = clock_ns()

    def emit(request_id: str, token_id: int) -> None:
        nonlocal in_flight, unfinished, trigger_ns
        elapsed_ns = clock_ns() - start_ns
        if not in_step:
            raise RuntimeError("Commit occurred outside step().")
        if elapsed_ns > deadline_ns:
            raise TimeoutError("Replay exceeded its deadline.")
        if request_id not in scheduled:
            raise RuntimeError(f"Commit for an unreleased request: {request_id}")
        if type(token_id) is not int:
            raise TypeError("A committed token must be a Python int.")

        emitted = tokens[request_id]
        if len(emitted) >= budgets[request_id]:
            raise RuntimeError(f"Output budget exceeded for {request_id}")
        step_counts[request_id] = step_counts.get(request_id, 0) + 1
        if step_counts[request_id] > MAX_COMMITS_PER_STEP:
            raise RuntimeError(f"Per-step commit limit exceeded for {request_id}")
        emitted.append(token_id)
        commits[request_id].append(elapsed_ns / NS_PER_MS)

        if pressure and trigger_ns is None and request_id in steady_ids and len(emitted) == 4:
            trigger_ns = elapsed_ns
        if len(emitted) == budgets[request_id]:
            in_flight -= 1
            unfinished -= 1

    while unfinished:
        elapsed_ns = clock_ns() - start_ns
        if elapsed_ns >= deadline_ns:
            raise TimeoutError("Replay exceeded its deadline.")

        due: list[Request] = []
        while pending and pending[0][0] <= elapsed_ns:
            release_ns, _, request = heappop(pending)
            request_id = request["request_id"]
            release_ms = release_ns / NS_PER_MS
            scheduled[request_id] = release_ms
            # Only judge fields cross the engine boundary.
            due.append(
                {
                    "request_id": request_id,
                    "arrival_ms": release_ms,
                    "prompt_ids": request["prompt_ids"],
                    "output_tokens": request["output_tokens"],
                }
            )

        if not due and not in_flight:
            if not pending:
                raise RuntimeError("No active work or future releases remain.")
            wait((min(pending[0][0], deadline_ns) - elapsed_ns) / NS_PER_SECOND)
            continue

        in_flight += len(due)
        step_counts.clear()
        in_step = True
        try:
            engine.step(due, emit)
        finally:
            in_step = False
        if clock_ns() - start_ns > deadline_ns:
            raise TimeoutError("Replay exceeded its deadline.")

        # A callback captures the trigger time. Even offset-zero arrivals
        # are released by the next driver step.
        if trigger_ns is not None and after_trigger:
            for offset_ns, index, request in after_trigger:
                heappush(pending, (trigger_ns + offset_ns, index, request))
            after_trigger.clear()

    return {"token_ids": tokens, "scheduled_arrival_ms": scheduled, "commit_ms": commits}

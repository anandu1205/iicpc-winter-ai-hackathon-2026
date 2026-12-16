"""Deterministic, legal mixed-length traces for decode batching correctness."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from random import Random

from benchmarks.replay import PracticeRequest
from benchmarks.run_baseline import Workload
from src.decode_batching import BatchingEngine, decode_groups


@dataclass(frozen=True, slots=True)
class StressCase:
    name: str
    workload: Workload
    requests: list[PracticeRequest]


def _request(index, length, budget, release, *, prefix=0, different_last=False, steady=False):
    rng = Random(6200 + prefix)
    tokens = [rng.randrange(32, 8000) for _ in range(length)]
    if different_last:
        tokens[-1] = 9000 + index
    return {
        "request_id": str(index), "arrival_ms": release, "prompt_ids": tokens,
        "output_tokens": budget, "steady": steady,
    }


def stress_cases() -> tuple[StressCase, ...]:
    peak_burst_lengths = (
        128, 127, 129, 1, 128, 256, 767, 768, 128, 384, 768, 511,
        65, 128, 128, 192, 257, 129, 512, 17, 384, 640, 768, 3,
    )
    burst = [
        _request(i, size, (18, 5, 17, 2, 18, 6, 4, 64)[i % 8],
                 0 if i < 11 else (23, 23, 139, 777, 5000)[(i - 11) % 5],
                 prefix=i % 3, different_last=i in (13, 14, 20))
        for i, size in enumerate(peak_burst_lengths)
    ]
    # Keep an exact repeated prompt and a pair with the same prefix but different tails.
    burst[4]["prompt_ids"] = burst[0]["prompt_ids"].copy()
    burst[14]["prompt_ids"] = burst[13]["prompt_ids"][:-1] + [9014]

    steady = [
        _request(i, length, budget, 0, prefix=2, different_last=i == 2, steady=True)
        for i, (length, budget) in enumerate(((127, 12), (128, 29), (129, 35), (128, 64)))
    ]
    pressure = steady + [
        _request(i + 4, size, (1, 2, 7, 9, 5)[i % 5],
                 (0, 0, 0, 31, 31, 202, 4999, 5000)[i % 8],
                 prefix=i % 4, different_last=i % 3 == 0)
        for i, size in enumerate(
            (768, 767, 257, 128, 129, 1, 384, 768, 512, 64,
             128, 127, 257, 65, 192, 400, 768, 512, 33, 256)
        )
    ]
    return (
        StressCase("padding-rejection", "burst", [
            _request(0, 1, 32, 0), _request(1, 768, 8, 0, prefix=1),
        ]),
        StressCase("burst-queue-24", "burst", burst),
        StressCase("pressure-queue-24", "pressure", pressure),
        StressCase("pressure-minimum-5", "pressure", [
            *[_request(i, 20 + i * 7, 12, 0, steady=True) for i in range(4)],
            _request(4, 768, 1, 0),
        ]),
        StressCase("singleton-max-cache", "burst", [_request(0, 768, 64, 5000)]),
    )


class ObservedStressEngine(BatchingEngine):
    """Observe the real batch plan in stress only. Public runs use the normal adapter."""

    def __init__(self, forward, batch_forward, max_active):
        super().__init__(forward, batch_forward, max_active)
        self.group_sizes = Counter()
        self.padding_rejections = 0

    def _admit_at_step_entry(self):
        super()._admit_at_step_entry()
        ready = list(self._groups)
        for index, request in enumerate(ready):
            group = self._groups[request]
            if group:
                self.group_sizes[len(group)] += 1
            if len(group) == 1 and index + 1 < len(ready):
                next_request = ready[index + 1]
                lengths = [request.cache_length, next_request.cache_length]
                if list(decode_groups(lengths, allow_padding=True)) == [range(1), range(1, 2)]:
                    self.padding_rejections += 1

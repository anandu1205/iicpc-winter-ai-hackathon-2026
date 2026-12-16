"""Bounded decode batching using the frozen scheduler and serial prefill."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass

from src.baseline_engine import BaselineEngine, Emit, Forward, MAX_ACTIVE_REQUESTS, _RequestState


MAX_DECODE_BATCH = 4


def decode_groups(lengths: Sequence[int], *, allow_padding: bool) -> Iterator[range]:
    """Take the largest eligible prefix without skipping a ready decoder."""
    start = 0
    while start < len(lengths):
        for count in range(min(MAX_DECODE_BATCH, len(lengths) - start), 0, -1):
            group = lengths[start:start + count]
            if allow_padding:
                # Each row attends to its existing cache and the one appended token.
                fits = 2 * count * (max(group) + 1) <= 3 * (sum(group) + count)
            else:
                fits = min(group) == max(group)
            if fits:
                break
        yield range(start, start + count)
        start += count


@dataclass(frozen=True, slots=True)
class DecodeRow:
    last_token: int
    length: int
    cache: object


@dataclass(frozen=True, slots=True)
class DecodedBatch:
    token_ids: tuple[int, ...]
    cache_for_row: Callable[[int], object]


@dataclass(frozen=True, slots=True)
class _HostToken:
    """Reuse the frozen commit path for an already selected Python token ID."""

    token_id: int

    def argmax(self) -> _HostToken:
        return self

    def item(self) -> int:
        return self.token_id


class BatchingEngine(BaselineEngine):
    def __init__(
        self,
        forward: Forward,
        batch_forward: Callable[[Sequence[DecodeRow]], DecodedBatch],
        max_active: int = MAX_ACTIVE_REQUESTS,
        *,
        allow_padding: bool = True,
    ):
        super().__init__(forward, max_active)
        self._batch_forward = batch_forward
        self._allow_padding = allow_padding
        self._groups: dict[_RequestState, tuple[_RequestState, ...]] = {}

    def step(self, arrivals, emit: Emit) -> None:
        try:
            super().step(arrivals, emit)
        finally:
            self._groups.clear()

    def _admit_at_step_entry(self) -> None:
        super()._admit_at_step_entry()
        # This is the same decode snapshot the frozen step walks immediately after admission.
        ready = [state for state in self._active if state.prefill_cursor == len(state.prompt_ids)]
        for indices in decode_groups([r.cache_length for r in ready], allow_padding=self._allow_padding):
            group = tuple(ready[index] for index in indices)
            self._groups[group[0]] = group
            for state in group[1:]:
                # Its leader will emit this row during the current decode round.
                self._groups[state] = ()

    def _decode(self, request: _RequestState, emit: Emit) -> None:
        group = self._groups[request]
        if not group:
            return
        if len(group) == 1:
            super()._decode(request, emit)
            return

        rows = []
        for state in group:
            position = len(state.prompt_ids) + state.committed - 1
            if state.cache_length != position or state.last_token is None or state.cache is None:
                raise RuntimeError(f"Inconsistent batch decode state for {state.request_id}")
            rows.append(DecodeRow(state.last_token, position, state.cache))
        decoded = self._batch_forward(rows)
        if len(decoded.token_ids) != len(group) or any(type(token) is not int for token in decoded.token_ids):
            raise RuntimeError("Batched decode must return one Python integer per request.")

        # The IDs are host-ready together. Emit all of them before compacting caches or
        # launching another forward. The original request caches are still untouched.
        for state, token in zip(group, decoded.token_ids, strict=True):
            self._commit(state, _HostToken(token), emit)
        for index, state in enumerate(group):
            if state.committed < state.output_tokens:
                state.cache = decoded.cache_for_row(index)
                state.cache_length = rows[index].length + 1

"""CPU-testable scheduler for the documented target-only reference policy."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol, TypedDict


PREFILL_CHUNK_SIZE = 128
MAX_ACTIVE_REQUESTS = 8


class Request(TypedDict):
    request_id: str
    arrival_ms: float
    prompt_ids: list[int]
    output_tokens: int


Emit = Callable[[str, int], None]


class ScalarIndex(Protocol):
    def item(self) -> int | float | bool: ...


class TensorLogits(Protocol):
    def argmax(self) -> ScalarIndex: ...


Logits = Sequence[float] | TensorLogits


@dataclass(frozen=True, slots=True)
class ForwardResult:
    """The request cache, its new length, and optional last-position logits."""

    cache: object
    cache_length: int
    logits: Logits | None


class Forward(Protocol):
    def __call__(
        self,
        input_ids: tuple[int, ...],
        *,
        cache: object | None,
        position: int,
        needs_logits: bool,
    ) -> ForwardResult: ...


@dataclass(eq=False, slots=True)
class _RequestState:
    request_id: str
    prompt_ids: tuple[int, ...]
    output_tokens: int
    prefill_cursor: int = 0
    cache: object | None = None
    cache_length: int = 0
    committed: int = 0
    last_token: int | None = None


def _greedy_token(logits: Logits) -> int:
    # Python max and tensor argmax choose the first maximum in token-ID order.
    if isinstance(logits, Sequence):
        return max(range(len(logits)), key=logits.__getitem__)
    # Materialize only the selected ID at the host boundary.
    return int(logits.argmax().item())


class BaselineEngine:
    """Own request state and execute one synchronous reference step."""

    def __init__(self, forward: Forward, max_active: int = MAX_ACTIVE_REQUESTS):
        if not 1 <= max_active <= MAX_ACTIVE_REQUESTS:
            raise ValueError("max_active must be between 1 and 8")
        self._forward = forward
        self._max_active = max_active
        self._waiting: deque[_RequestState] = deque()
        self._active: list[_RequestState] = []

    def step(self, arrivals: list[Request], emit: Emit) -> None:
        for arrival in arrivals:
            self._waiting.append(
                _RequestState(
                    arrival["request_id"],
                    tuple(arrival["prompt_ids"]),
                    arrival["output_tokens"],
                )
            )
        self._admit_at_step_entry()

        # Only requests that were decoding before this step's prefill get a
        # decode turn. Snapshot them because a commit may complete a request.
        decoders = [
            request for request in self._active
            if request.prefill_cursor == len(request.prompt_ids)
        ]
        for request in decoders:
            self._decode(request, emit)

        oldest_prefill = next(
            (
                request for request in self._active
                if request.prefill_cursor < len(request.prompt_ids)
            ),
            None,
        )
        if oldest_prefill is not None:
            self._prefill(oldest_prefill, emit)

    def _admit_at_step_entry(self) -> None:
        # Provisional interpretation of the handout. Slots freed by this
        # step's callbacks are filled at the next step, before decoding.
        slots = self._max_active - len(self._active)
        for _ in range(min(slots, len(self._waiting))):
            self._active.append(self._waiting.popleft())

    def _prefill(self, request: _RequestState, emit: Emit) -> None:
        start = request.prefill_cursor
        end = min(start + PREFILL_CHUNK_SIZE, len(request.prompt_ids))
        final_chunk = end == len(request.prompt_ids)
        logits = self._forward_request(
            request, request.prompt_ids[start:end], start, needs_logits=final_chunk
        )
        request.prefill_cursor = end
        if final_chunk:
            self._commit(request, logits, emit)

    def _decode(self, request: _RequestState, emit: Emit) -> None:
        if request.last_token is None:
            raise RuntimeError(f"Decode began before the first commit: {request.request_id}")
        position = len(request.prompt_ids) + request.committed - 1
        logits = self._forward_request(
            request, (request.last_token,), position, needs_logits=True
        )
        self._commit(request, logits, emit)

    def _forward_request(
        self,
        request: _RequestState,
        input_ids: tuple[int, ...],
        position: int,
        *,
        needs_logits: bool,
    ) -> Logits | None:
        if request.cache_length != position:
            raise RuntimeError(
                f"{request.request_id}: cache length {request.cache_length} "
                f"does not match input position {position}"
            )
        result = self._forward(
            input_ids, cache=request.cache, position=position, needs_logits=needs_logits
        )
        expected_length = position + len(input_ids)
        if result.cache_length != expected_length:
            raise RuntimeError(
                f"{request.request_id}: forward returned cache length "
                f"{result.cache_length}, expected {expected_length}"
            )
        request.cache = result.cache
        request.cache_length = result.cache_length
        return result.logits

    def _commit(self, request: _RequestState, logits: Logits | None, emit: Emit) -> None:
        if logits is None:
            raise RuntimeError(f"No last-position logits for {request.request_id}")
        token_id = _greedy_token(logits)
        emit(request.request_id, token_id)

        # EOS is an ordinary token. Only the output budget completes a request.
        request.committed += 1
        if request.committed == request.output_tokens:
            self._active.remove(request)
            request.cache = None
        else:
            request.last_token = token_id

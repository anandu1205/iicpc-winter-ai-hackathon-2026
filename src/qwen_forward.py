"""One unpadded, batch-of-one Qwen2 forward for the baseline scheduler."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from src.baseline_engine import ForwardResult

if TYPE_CHECKING:
    from transformers import Qwen2ForCausalLM
    from transformers.cache_utils import Cache


class QwenForward:
    def __init__(self, target: Qwen2ForCausalLM, device: str):
        import torch

        self._torch = torch
        self._target = target
        self._device = device

    def __call__(
        self,
        input_ids: tuple[int, ...],
        *,
        cache: object | None,
        position: int,
        needs_logits: bool,
    ) -> ForwardResult:
        past = cast("Cache | None", cache)
        actual_position = 0 if past is None else past.get_seq_length()
        if actual_position != position:
            raise RuntimeError(
                f"Qwen cache length {actual_position} does not match input position {position}"
            )

        torch = self._torch
        tokens = torch.tensor([input_ids], dtype=torch.long, device=self._device)
        # Pinned Qwen2 derives causal positions from the cache length.
        with torch.inference_mode():
            output = self._target(input_ids=tokens, past_key_values=past, use_cache=True)
            logits = output.logits[0, -1, :] if needs_logits else None

        updated = output.past_key_values
        if updated is None:
            raise RuntimeError("Qwen2 returned no KV cache with use_cache=True.")
        return ForwardResult(updated, updated.get_seq_length(), logits)

"""Independent isolated-request oracle for untimed correctness checks."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from transformers import Qwen2ForCausalLM
    from transformers.cache_utils import Cache


def greedy_tokens(
    target: Qwen2ForCausalLM, device: str, prompt_ids: Sequence[int], output_tokens: int
) -> list[int]:
    """Call Qwen directly with explicit positions and no scheduler or callbacks."""
    import torch

    if not prompt_ids or output_tokens < 1:
        raise ValueError("The oracle needs a nonempty prompt and a positive token budget.")

    def forward(ids: Sequence[int], start: int, past: Cache | None):
        positions = torch.arange(
            start, start + len(ids), dtype=torch.long, device=device
        ).unsqueeze(0)
        output = target(
            input_ids=torch.tensor([ids], dtype=torch.long, device=device),
            position_ids=positions,
            past_key_values=past,
            use_cache=True,
        )
        if output.past_key_values is None:
            raise RuntimeError("Qwen2 returned no KV cache to the oracle.")
        return output

    # Keep the official chunk size and the decode loop independent of the engine.
    with torch.inference_mode():
        cache = None
        for start in range(0, len(prompt_ids), 128):
            output = forward(prompt_ids[start:start + 128], start, cache)
            cache = output.past_key_values

        result = [int(output.logits[0, -1, :].argmax(dim=0).item())]
        for position in range(len(prompt_ids), len(prompt_ids) + output_tokens - 1):
            output = forward([result[-1]], position, cache)
            cache = output.past_key_values
            # The fixed token budget applies even if the selected token is EOS.
            result.append(int(output.logits[0, -1, :].argmax(dim=0).item()))

    return result

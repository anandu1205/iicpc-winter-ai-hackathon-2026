"""Judge adapter for bounded decode batching and its frozen serial ablation."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, Protocol

from src.baseline_engine import BaselineEngine
from src.decode_batching import BatchingEngine
from src.qwen_batch_forward import QwenBatchForward
from src.qwen_forward import QwenForward

if TYPE_CHECKING:
    from transformers import Qwen2ForCausalLM


class Context(Protocol):
    target: Qwen2ForCausalLM
    device: str
    eos_id: int
    max_active: int


def make_engine(context: Context, variant: Literal["optimized", "ablation"]) -> BaselineEngine:
    """Keep serial prefill and disable only decode batching for the ablation."""
    if variant not in ("optimized", "ablation"):
        raise ValueError(f"Unsupported adapter variant: {variant!r}")
    serial = QwenForward(context.target, context.device)
    if variant == "ablation":
        return BaselineEngine(serial, context.max_active)
    return BatchingEngine(
        serial, QwenBatchForward(context.target, context.device), context.max_active,
    )

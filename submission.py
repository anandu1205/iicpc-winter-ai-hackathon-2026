"""Judge entry point for reference-only integration testing."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, Protocol

from src.baseline_engine import BaselineEngine
from src.qwen_forward import QwenForward

if TYPE_CHECKING:
    from transformers import Qwen2ForCausalLM


class Context(Protocol):
    target: Qwen2ForCausalLM
    device: str
    eos_id: int
    max_active: int


def make_engine(context: Context, variant: Literal["optimized", "ablation"]) -> BaselineEngine:
    """Both variant names run the reference until a mechanism is approved."""
    if variant not in ("optimized", "ablation"):
        raise ValueError(f"Unsupported adapter variant: {variant!r}")
    return BaselineEngine(QwenForward(context.target, context.device), context.max_active)

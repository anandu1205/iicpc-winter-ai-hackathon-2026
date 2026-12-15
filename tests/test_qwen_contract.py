"""CPU tests for the wrapper and oracle using a scripted Qwen-shaped target."""

from contextlib import nullcontext
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from benchmarks.oracle import greedy_tokens
from src.qwen_forward import QwenForward
from submission import make_engine


class ScriptedQwen:
    def __init__(self, rows):
        self.rows = iter(rows)
        self.calls = []

    def __call__(self, *, input_ids, past_key_values, use_cache, position_ids=None):
        ids = list(input_ids[0])
        start = 0 if past_key_values is None else past_key_values.get_seq_length()
        self.calls.append((ids, start, use_cache, position_ids))
        row = next(self.rows)

        class Logits:
            def __getitem__(self, index):
                if index != (0, -1, slice(None)):
                    raise AssertionError("Expected last-position vocabulary logits")
                return self

            def argmax(self, dim=None):
                return SimpleNamespace(item=lambda: max(range(len(row)), key=row.__getitem__))

        return SimpleNamespace(
            past_key_values=SimpleNamespace(get_seq_length=lambda: start + len(ids)),
            logits=Logits(),
        )


def fake_torch():
    return SimpleNamespace(
        long="long",
        inference_mode=nullcontext,
        tensor=lambda batch, *, dtype, device: batch,
        arange=lambda start, end, *, dtype, device: SimpleNamespace(
            unsqueeze=lambda axis: [list(range(start, end))]
        ),
    )


class QwenContractTests(unittest.TestCase):
    def test_judge_entry_point_forwards_tie_and_eos_in_both_variants(self):
        rows = [(0, 4, 4), (6, 0, 0), (0, 0, 2)]
        prompt = {
            "request_id": "synthetic", "arrival_ms": 0.0,
            "prompt_ids": [10], "output_tokens": 3,
        }
        for variant in ("optimized", "ablation"):
            with self.subTest(variant=variant), patch.dict(sys.modules, torch=fake_torch()):
                target = ScriptedQwen(rows)
                engine = make_engine(
                    SimpleNamespace(target=target, device="cpu", eos_id=0, max_active=8),
                    variant,
                )
                emitted = []

                def emit(request_id, token_id):
                    emitted.append((request_id, token_id))

                engine.step([prompt], emit)
                engine.step([], emit)
                engine.step([], emit)
                engine.step([], emit)
                self.assertEqual(emitted, [("synthetic", i) for i in [1, 0, 2]])
                self.assertEqual(
                    target.calls,
                    [([10], 0, True, None), ([1], 1, True, None), ([0], 2, True, None)],
                )

    def test_qwen_wrapper_rejects_mismatched_model_cache_before_forward(self):
        with patch.dict(sys.modules, torch=fake_torch()):
            target = ScriptedQwen([])
            forward = QwenForward(target, "cpu")
            with self.assertRaisesRegex(RuntimeError, "cache length 4.*position 5"):
                forward(
                    (10,), cache=SimpleNamespace(get_seq_length=lambda: 4),
                    position=5, needs_logits=True,
                )
            self.assertEqual(target.calls, [])

    def test_oracle_runs_its_own_chunked_loop_with_explicit_positions(self):
        prompt = list(range(100, 229))
        rows = [(0, 0, 4), (6, 1, 0), (0, 5, 5), (0, 0, 3)]
        with patch.dict(sys.modules, torch=fake_torch()):
            target = ScriptedQwen(rows)
            self.assertEqual(greedy_tokens(target, "cpu", prompt, 3), [0, 1, 2])
            self.assertEqual(
                target.calls,
                [
                    (prompt[:128], 0, True, [list(range(128))]),
                    (prompt[128:], 128, True, [[128]]),
                    ([0], 129, True, [[129]]),
                    ([1], 130, True, [[130]]),
                ],
            )

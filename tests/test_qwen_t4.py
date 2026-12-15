"""Opt-in short, untimed integration checks with the official Colab target."""

from __future__ import annotations

from dataclasses import replace
import json
from types import SimpleNamespace
import sys
import unittest

from benchmarks.oracle import greedy_tokens
from src.baseline_engine import BaselineEngine, Request
from src.qwen_forward import QwenForward
from submission import make_engine


TARGET_REVISION = "8faed761d45a263340a0528343f099c05c9a4323"


def _request(request_id: str, prompt_ids: list[int], output_tokens: int) -> Request:
    return {
        "request_id": request_id,
        "arrival_ms": 0.0,
        "prompt_ids": prompt_ids,
        "output_tokens": output_tokens,
    }


def _complete(engine, requests: list[Request]) -> dict[str, list[int]]:
    captured: dict[str, list[int]] = {request["request_id"]: [] for request in requests}
    remaining = sum(request["output_tokens"] for request in requests)

    def emit(request_id, token_id):
        nonlocal remaining
        if type(token_id) is not int:
            raise AssertionError("Adapter failed to emit a Python int.")
        captured[request_id].append(token_id)
        remaining -= 1

    engine.step(requests, emit)
    step_bound = sum(len(r["prompt_ids"]) + r["output_tokens"] for r in requests)
    for _ in range(step_bound):
        if remaining <= 0:
            engine.step([], emit)
            return captured
        engine.step([], emit)
    raise AssertionError("The adapter did not emit the requested token budgets.")


class QwenT4Tests(unittest.TestCase):
    target = None

    @classmethod
    def setUpClass(cls):
        if cls.target is None:
            raise unittest.SkipTest("Run run_t4_checks(model) in the pinned Colab T4 session.")

        import torch
        import torchvision
        import transformers

        model = cls.target
        actual = (torch.__version__, torchvision.__version__, transformers.__version__)
        expected = ("2.12.0+cu126", "0.27.0+cu126", "5.15.1")
        if actual != expected or torch.version.cuda != "12.6":
            raise AssertionError(f"Unexpected pinned versions: {actual}, CUDA {torch.version.cuda}")
        if (
            torch.cuda.device_count() != 1
            or torch.cuda.get_device_name(0).split()[-1] != "T4"
            or torch.cuda.get_device_capability(0) != (7, 5)
        ):
            raise AssertionError("Expected one CUDA T4 with compute capability 7.5.")
        if not isinstance(model, transformers.Qwen2ForCausalLM):
            raise AssertionError("Expected the pinned Qwen2 causal language model.")
        revision = getattr(model.config, "_commit_hash", None)
        if revision != TARGET_REVISION or model.config._attn_implementation != "sdpa":
            raise AssertionError(
                f"Expected pinned SDPA model, observed revision {revision!r} "
                f"and backend {model.config._attn_implementation!r}."
            )
        if any(
            parameter.device != torch.device("cuda:0") or parameter.dtype != torch.float16
            for parameter in model.parameters()
        ) or any(module.training for module in model.modules()):
            raise AssertionError("Expected every parameter in FP16 on cuda:0 and eval mode.")
        cls.torch = torch
        cls.context = SimpleNamespace(
            target=model, device="cuda:0", eos_id=model.config.eos_token_id, max_active=8
        )
        print(json.dumps({
            "gpu": torch.cuda.get_device_name(0),
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "transformers": transformers.__version__,
            "cuda_build": torch.version.cuda,
            "target_revision": revision,
            "attention": model.config._attn_implementation,
        }, sort_keys=True))

    def test_actual_positions_and_cache_across_prefill_and_decode(self):
        target = self.context.target
        observed_positions = []
        forwarded = []
        forward = QwenForward(target, self.context.device)

        def record_positions(_module, args):
            observed_positions.append(args[1][0].detach().cpu().tolist())

        def record_forward(input_ids, *, cache, position, needs_logits):
            prior_length = 0 if cache is None else cache.get_seq_length()
            result = forward(input_ids, cache=cache, position=position, needs_logits=needs_logits)
            forwarded.append((input_ids, prior_length, result.cache_length, needs_logits))
            if result.logits is not None:
                self.assertTrue(self.torch.isfinite(result.logits).all().item())
            return result

        prompt = list(range(100, 229))
        handle = target.model.rotary_emb.register_forward_pre_hook(record_positions)
        try:
            got = _complete(BaselineEngine(record_forward), [_request("boundary", prompt, 3)])
        finally:
            handle.remove()

        self.assertEqual(
            observed_positions, [list(range(128)), [128], [129], [130]]
        )
        self.assertEqual(
            [(before, after, needs) for _, before, after, needs in forwarded],
            [(0, 128, False), (128, 129, True), (129, 130, True), (130, 131, True)],
        )
        self.assertEqual(forwarded[0][0], tuple(prompt[:128]))
        self.assertEqual(forwarded[1][0], (prompt[128],))
        self.assertEqual([item[0] for item in forwarded[2:]], [(i,) for i in got["boundary"][:2]])
        print("Observed cache lengths: 0 -> 128 -> 129 -> 130 -> 131")

    def test_interleaved_and_fresh_engines_match_the_isolated_oracle(self):
        prefix = list(range(100, 228))
        requests = [
            _request("longer-a", prefix + [911], 3),
            _request("longer-b", prefix + [912, 913], 3),
            _request("length-127", prefix[:127], 1),
            _request("length-128", prefix, 2),
        ]
        expected = {
            req["request_id"]: greedy_tokens(
                self.context.target, self.context.device, req["prompt_ids"], req["output_tokens"]
            )
            for req in requests
        }

        # Keep a partially-prefilled engine alive while creating fresh ones.
        abandoned = make_engine(self.context, "optimized")
        abandoned.step([requests[0]], lambda *_: self.fail("Partial prefill emitted a token"))

        def record_cache(_module, _args, kwargs, output):
            observed.append((kwargs["past_key_values"], output.past_key_values))

        for variant, order in (("optimized", requests), ("ablation", list(reversed(requests)))):
            with self.subTest(variant=variant):
                observed = []
                handle = self.context.target.register_forward_hook(record_cache, with_kwargs=True)
                try:
                    engine = make_engine(self.context, variant)
                    engine.step([], lambda *_: self.fail("Fresh engine inherited request state"))
                    self.assertEqual(_complete(engine, order), expected)
                finally:
                    handle.remove()

                fresh = [after for before, after in observed if before is None]
                self.assertEqual(len(fresh), len(requests))
                self.assertEqual(len({id(cache) for cache in fresh}), len(requests))
                for before, after in observed:
                    if before is not None:
                        self.assertTrue(any(before is cache for cache in fresh))
                        self.assertIs(after, before)

        print("Both fresh adapters matched the isolated oracle:", expected)

    def test_forced_eos_is_fed_into_a_real_qwen_decode(self):
        forward = QwenForward(self.context.target, self.context.device)
        eos_id = self.context.eos_id
        self.assertIs(type(eos_id), int)
        calls = []

        def force_first_eos(input_ids, *, cache, position, needs_logits):
            result = forward(input_ids, cache=cache, position=position, needs_logits=needs_logits)
            calls.append((input_ids, position, result.cache_length))
            if len(calls) == 1:
                # Test-only replacement after a real model forward. No model mutation.
                logits = self.torch.zeros_like(result.logits)
                logits[eos_id] = 1
                return replace(result, logits=logits)
            return result

        prompt = [100, 101]
        got = _complete(BaselineEngine(force_first_eos), [_request("eos", prompt, 3)])["eos"]
        self.assertEqual(len(got), 3)
        self.assertEqual(got[0], eos_id)
        self.assertEqual(calls, [((100, 101), 0, 2), ((eos_id,), 2, 3), ((got[1],), 3, 4)])
        print(f"Controlled EOS test: fed token {eos_id} back into Qwen and completed 3 commits.")


def run_t4_checks(model) -> unittest.result.TestResult:
    """Run the opt-in checks from a notebook with one already-loaded target."""
    class LoadedQwenTests(QwenT4Tests):
        target = model

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(LoadedQwenTests)
    return unittest.TextTestRunner(stream=sys.stdout, verbosity=2).run(suite)

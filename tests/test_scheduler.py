from __future__ import annotations

import json
import os
import unittest
from dataclasses import dataclass
from pathlib import Path

from src.baseline_engine import BaselineEngine, ForwardResult, Request


def request(request_id: str, prompt: list[int], budget: int = 1) -> Request:
    return {
        "request_id": request_id,
        "arrival_ms": 0.0,
        "prompt_ids": prompt,
        "output_tokens": budget,
    }


@dataclass(eq=False)
class FakeCache:
    length: int = 0


class ScriptedForward:
    def __init__(self, logits=None, events=None):
        self.logits = None if logits is None else iter(logits)
        self.events = [] if events is None else events
        self.calls = []

    def __call__(self, input_ids, *, cache, position, needs_logits):
        self.events.append(("forward", input_ids, position, needs_logits))
        result_cache = FakeCache() if cache is None else cache
        if result_cache.length != position:
            raise AssertionError("The scheduler supplied stale or shared cache state")
        result_cache.length += len(input_ids)
        self.calls.append((input_ids, position, cache, result_cache))
        logits = None
        if needs_logits:
            logits = (0.0, 1.0) if self.logits is None else next(self.logits)
        return ForwardResult(result_cache, result_cache.length, logits)


class SchedulerTests(unittest.TestCase):
    def test_official_canary_through_callbacks(self):
        kit = os.environ.get("IICPC_DRAFTS_KIT")
        if kit:
            path = Path(kit) / "adapter-canary.json"
        else:
            resources = Path(__file__).resolve().parents[2] / "resources"
            matches = list(resources.glob("Algorithmic*/**/adapter-canary.json"))
            self.assertEqual(
                len(matches), 1, "Set IICPC_DRAFTS_KIT to the extracted official kit."
            )
            path = matches[0]

        fixture = json.loads(path.read_text(encoding="utf-8"))
        forward = ScriptedForward(fixture["next_token_logits"])
        engine = BaselineEngine(forward)
        emitted = []
        canary = fixture["request"]

        def emit(request_id, token_id):
            self.assertIs(type(token_id), int)
            emitted.append((request_id, token_id))

        self.assertIsNone(engine.step([canary], emit))
        for _ in range(canary["output_tokens"] - 1):
            engine.step([], emit)
        engine.step([], emit)

        self.assertEqual(fixture["expected_token_ids"], [5, 2, 0, 7])
        self.assertEqual(emitted, [(canary["request_id"], i) for i in [5, 2, 0, 7]])
        self.assertEqual([ids for ids, *_ in forward.calls], [(1, 4), (5,), (2,), (0,)])
        self.assertEqual([pos for _, pos, *_ in forward.calls], [0, 2, 3, 4])

    def test_lowest_id_wins_a_tie(self):
        emitted = []
        engine = BaselineEngine(ScriptedForward([(-3.0, -1.0, -1.0)]))
        engine.step([request("tie", [42])], lambda _, token: emitted.append(token))
        self.assertEqual(emitted, [1])

    def test_output_budget_one_finishes_on_final_prefill(self):
        forward = ScriptedForward([(-1.0, -2.0)])
        engine = BaselineEngine(forward)
        emitted = []
        engine.step([request("one", [42])], lambda _, token: emitted.append(token))
        engine.step([], lambda *_: self.fail("Completed request emitted again"))
        self.assertEqual(emitted, [0])
        self.assertEqual(len(forward.calls), 1)

    def test_empty_arrivals_progress_prefill_and_decode(self):
        forward = ScriptedForward()
        engine = BaselineEngine(forward)
        emitted = []
        capture = lambda _, token: emitted.append(token)
        engine.step([request("multi", [42] * 256, 2)], capture)
        self.assertEqual(emitted, [])
        engine.step([], capture)
        self.assertEqual(emitted, [1])
        engine.step([], capture)
        self.assertEqual(emitted, [1, 1])

    def test_simultaneous_arrivals_keep_supplied_order(self):
        engine = BaselineEngine(ScriptedForward())
        emitted = []
        capture = lambda request_id, _: emitted.append(request_id)
        engine.step([request("z", [10]), request("a", [11]), request("m", [12])], capture)
        engine.step([], capture)
        engine.step([], capture)
        self.assertEqual(emitted, ["z", "a", "m"])

    def test_ninth_request_waits_until_step_after_a_slot_is_freed(self):
        forward = ScriptedForward()
        engine = BaselineEngine(forward)
        emitted = []
        capture = lambda request_id, _: emitted.append(request_id)
        arrivals = [request(str(i), [100 + i], 9) for i in range(9)]
        engine.step(arrivals, capture)
        for _ in range(8):
            engine.step([], capture)

        prefill_calls = [ids for ids, position, *_ in forward.calls if position == 0]
        self.assertEqual(prefill_calls, [(100 + i,) for i in range(8)])
        self.assertEqual(emitted.count("0"), 9)
        self.assertNotIn("8", emitted)

        engine.step([], capture)
        self.assertIn("8", emitted)
        self.assertEqual(forward.calls[-1][0], (108,))

    def test_prefill_lengths_127_128_and_129(self):
        for length, expected in (
            (127, [(127, 0, True)]),
            (128, [(128, 0, True)]),
            (129, [(128, 0, False), (1, 128, True)]),
        ):
            with self.subTest(length=length):
                forward = ScriptedForward()
                engine = BaselineEngine(forward)
                emitted = []
                capture = lambda _, token: emitted.append(token)
                prompt = list(range(100, 100 + length))
                engine.step([request("boundary", prompt)], capture)
                self.assertEqual(len(emitted), 0 if length == 129 else 1)
                engine.step([], capture)
                self.assertEqual(emitted, [1])
                actual = [(len(ids), pos, needs) for _, ids, pos, needs in forward.events]
                self.assertEqual(actual, expected)
                self.assertEqual([i for ids, *_ in forward.calls for i in ids], prompt)

    def test_decode_order_precedes_one_prefill(self):
        forward = ScriptedForward()
        engine = BaselineEngine(forward)

        def capture(request_id, token_id):
            forward.events.append(("emit", request_id, token_id))

        engine.step(
            [request("first", [50], 3), request("second", [51], 2), request("third", [52])],
            capture,
        )
        engine.step([], capture)
        forward.events.clear()
        engine.step([], capture)
        self.assertEqual(
            forward.events,
            [
                ("forward", (1,), 2, True), ("emit", "first", 1),
                ("forward", (1,), 1, True), ("emit", "second", 1),
                ("forward", (52,), 0, True), ("emit", "third", 1),
            ],
        )

    def test_cache_ownership_and_new_engine_state(self):
        forward = ScriptedForward()
        first_engine = BaselineEngine(forward)
        capture = lambda *_: None
        first_engine.step([request("a", [50], 3), request("b", [51], 2)], capture)
        first_engine.step([], capture)
        first_engine.step([], capture)
        _, _, initial_a, cache_a = forward.calls[0]
        _, _, decode_a, _ = forward.calls[1]
        _, _, initial_b, cache_b = forward.calls[2]
        _, _, decode_b, _ = forward.calls[4]
        self.assertIsNone(initial_a)
        self.assertIsNone(initial_b)
        self.assertIs(decode_a, cache_a)
        self.assertIs(decode_b, cache_b)
        self.assertIsNot(cache_a, cache_b)

        new_engine = BaselineEngine(forward)
        new_engine.step([], lambda *_: self.fail("Fresh engine contained queued state"))
        new_engine.step([request("a", [50])], capture)
        _, pos, initial_new, cache_new = forward.calls[-1]
        self.assertEqual(pos, 0)
        self.assertIsNone(initial_new)
        self.assertIsNot(cache_new, cache_a)

    def test_host_ready_callback_precedes_next_forward(self):
        events = []

        class Scalar:
            def item(self):
                events.append("host-ready")
                return 3

        class FakeTensorLogits:
            def argmax(self):
                events.append("argmax")
                return Scalar()

        ready_logits = FakeTensorLogits()
        engine = BaselineEngine(ScriptedForward([ready_logits] * 3, events))
        engine.step([request("a", [50], 2)], lambda *_: None)
        events.clear()
        engine.step([request("b", [51])], lambda key, token: events.append((key, token)))
        self.assertEqual(
            events,
            [
                ("forward", (3,), 1, True), "argmax", "host-ready", ("a", 3),
                ("forward", (51,), 0, True), "argmax", "host-ready", ("b", 3),
            ],
        )

    def test_invalid_cache_length_aborts_before_callback(self):
        def bad_forward(input_ids, *, cache, position, needs_logits):
            return ForwardResult(object(), 0, (0.0, 1.0))

        engine = BaselineEngine(bad_forward)
        with self.assertRaisesRegex(RuntimeError, "cache length 0, expected 1"):
            engine.step([request("bad-cache", [9])], lambda *_: self.fail("Unexpected emit"))

"""CPU checks with a fake model and tensor operations specific to one-token decode."""

from contextlib import nullcontext
from copy import deepcopy
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

from benchmarks.check_decode_batching import stress_workloads
from benchmarks.replay import replay
from src.baseline_engine import BaselineEngine, ForwardResult
from src.decode_batching import BatchingEngine, DecodeRow, DecodedBatch, decode_groups
from src.qwen_batch_forward import QwenBatchForward


class KV:
    """A small [B, 1, L, 1] tensor double that supports views into batch rows."""

    dtype = "fp16"
    device = "cpu"
    ndim = 4

    def __init__(self, rows, indices=None, start=0):
        self.storage = rows
        self.indices = list(range(len(rows))) if indices is None else indices
        self.start = start

    @property
    def shape(self):
        return len(self.indices), 1, len(self.storage[self.indices[0]]) - self.start, 1

    @property
    def data(self):
        return [self.storage[i][self.start:] for i in self.indices]

    def new_zeros(self, shape):
        return KV([[0] * shape[2] for _ in range(shape[0])])

    def __getitem__(self, selectors):
        batch, _, column, _ = selectors
        return KV(self.storage, self.indices[batch], self.start + (column.start or 0))

    def copy_(self, source):
        for i, row in zip(self.indices, source.data, strict=True):
            self.storage[i][self.start:] = row

    def clone(self):
        return KV(self.data)


class FakeCache:
    def __init__(self, *, ddp_cache_data, config):
        self.layers = tuple((key, value, None) for key, value in ddp_cache_data)
        self.is_sliding = [False] * len(self.layers)

    def __iter__(self):
        return iter(self.layers)

    def get_seq_length(self):
        return self.layers[0][0].shape[-2]


class Matrix:
    def __init__(self, rows):
        self.rows = rows
        self.shape = len(rows), len(rows[0])

    def __rsub__(self, width):
        return Matrix([[width - row[0]] for row in self.rows])


class Mask:
    def __init__(self, rows):
        self.rows = rows

    def __getitem__(self, item):
        if item != (slice(None), None, None, slice(None)):
            raise AssertionError("Malformed mask axes")
        return [[[row]] for row in self.rows]


class Columns:
    def __init__(self, columns):
        self.columns = columns

    def __getitem__(self, key):
        if key != (None, slice(None)):
            raise AssertionError("Expected a broadcast row")
        return self

    def __ge__(self, starts):
        return Mask([[v >= row[0] for v in self.columns] for row in starts.rows])


class FakeLogits:
    ndim = 3

    def __init__(self, rows):
        self.rows = rows
        self.shape = len(rows), 1, len(rows[0])

    def __getitem__(self, item):
        if item != (slice(None), -1, slice(None)):
            raise AssertionError("Expected one row per decoder")
        return self

    def argmax(self, dim):
        if dim != -1:
            raise AssertionError("Wrong vocabulary axis")
        ids = [max(range(len(row)), key=row.__getitem__) for row in self.rows]
        return SimpleNamespace(tolist=lambda: ids)


def fake_modules():
    cache = ModuleType("transformers.cache_utils")
    cache.DynamicCache = FakeCache
    return {
        "transformers": ModuleType("transformers"), "transformers.cache_utils": cache,
        "torch": SimpleNamespace(
            long="long", float16="fp16", inference_mode=nullcontext,
            tensor=lambda rows, **_: Matrix(rows),
            arange=lambda start, end, **_: Columns(range(start, end)),
            cat=lambda tensors, dim: KV([row for tensor in tensors for row in tensor.data]),
        ),
    }


class FakeTarget:
    config = SimpleNamespace(num_hidden_layers=2)

    def __init__(self):
        self.calls = []

    def __call__(self, *, input_ids, position_ids, attention_mask, past_key_values, use_cache):
        self.calls.append((input_ids.rows, position_ids.rows, attention_mask,
                           [(k.data, v.data) for k, v, _ in past_key_values]))
        layers = []
        for key, value, _ in past_key_values:
            tokens = [row[0] for row in input_ids.rows]
            layers.append((
                KV([row + [token] for row, token in zip(key.data, tokens, strict=True)]),
                KV([row + [-token] for row, token in zip(value.data, tokens, strict=True)]),
                None,
            ))
        past_key_values.layers = tuple(layers)
        return SimpleNamespace(past_key_values=past_key_values, logits=FakeLogits([(7, 7, 1), (1, 9, 9)]))


def cache(seed):
    return FakeCache(
        ddp_cache_data=[(KV([seed]), KV([[-k for k in seed]])) for _ in range(2)],
        config=FakeTarget.config,
    )


class GroupTests(unittest.TestCase):
    def test_cap_order_and_padding_bound(self):
        def groups(lengths, pad):
            return [list(g) for g in decode_groups(lengths, allow_padding=pad)]

        self.assertEqual(groups([7] * 6, False), [[0, 1, 2, 3], [4, 5]])
        self.assertEqual(groups([1, 2, 1, 1], False), [[0], [1], [2, 3]])
        self.assertEqual(groups([2, 8], True), [[0, 1]])  # Exactly 1.5x.
        self.assertEqual(groups([1, 8], True), [[0], [1]])
        self.assertEqual(groups([1, 8, 8], True), [[0, 1, 2]])  # Largest eligible prefix.
        self.assertEqual(groups([], True), [])


class QwenBatchTests(unittest.TestCase):
    def test_equal_length_keeps_unpadded_attention_and_tie_rule(self):
        target = FakeTarget()
        with patch.dict(sys.modules, fake_modules()):
            result = QwenBatchForward(target, "cpu")([
                DecodeRow(7, 2, cache([1, 2])), DecodeRow(8, 2, cache([3, 4])),
            ])
        self.assertEqual(result.token_ids, (0, 1))
        self.assertEqual(target.calls[0][:3], ([[7], [8]], [[2], [2]], None))
        self.assertEqual(target.calls[0][3][0][0], [[1, 2], [3, 4]])

    def test_heterogeneous_positions_mask_append_and_independent_compaction(self):
        target = FakeTarget()
        a, b = cache([11]), cache([21, 22, 23])
        with patch.dict(sys.modules, fake_modules()):
            result = QwenBatchForward(target, "cpu")([DecodeRow(7, 1, a), DecodeRow(8, 3, b)])
            first, second = result.cache_for_row(0), result.cache_for_row(1)
        self.assertEqual(result.token_ids, (0, 1))
        call = target.calls[0]
        self.assertEqual(call[:3], (
            [[7], [8]], [[1], [3]], [[[[False, False, True, True]]], [[[True, True, True, True]]]],
        ))
        self.assertEqual(call[3][0], ([[0, 0, 11], [21, 22, 23]], [[0, 0, -11], [-21, -22, -23]]))
        self.assertEqual([k.data for k, _, _ in first], [[[11, 7]], [[11, 7]]])
        self.assertEqual([v.data for _, v, _ in second], [[[-21, -22, -23, -8]]] * 2)
        self.assertEqual((first.get_seq_length(), second.get_seq_length()), (2, 4))
        self.assertEqual(a.layers[0][0].data, [[11]])
        self.assertEqual(b.layers[0][0].data, [[21, 22, 23]])
        first.layers[0][0].storage[0][0] = -1
        self.assertEqual(first.layers[1][0].data, [[11, 7]])
        self.assertEqual(second.layers[0][0].data, [[21, 22, 23, 8]])

    def test_rejects_bad_cache_before_model_call(self):
        target = FakeTarget()
        with patch.dict(sys.modules, fake_modules()):
            wrapper = QwenBatchForward(target, "cpu")
            with self.assertRaisesRegex(ValueError, "DynamicCache"):
                wrapper([DecodeRow(1, 2, cache([10])), DecodeRow(1, 1, cache([11]))])
        self.assertEqual(target.calls, [])


def request(key, size, budget):
    return {"request_id": key, "arrival_ms": 0.0, "prompt_ids": [17] * size,
            "output_tokens": budget}


class SchedulerBatchTests(unittest.TestCase):
    def test_callbacks_before_compaction_or_prefill_eos_and_completion(self):
        history = []

        def serial(ids, *, cache, position, needs_logits):
            history.append(("serial", ids, position))
            logits = ((0, 4, 5) if ids == (0,) else (5, 1, 0) if ids == (1,) else (0, 6, 6))
            return ForwardResult((cache or ()) + ids, position + len(ids), logits)

        def batch(rows):
            history.append(("batch", tuple((r.last_token, r.length) for r in rows)))

            def compact(index):
                history.append(("compact", index))
                return rows[index].cache + (rows[index].last_token,)

            return DecodedBatch((2, 0), compact)

        def emit(key, token_id):
            history.append(("emit", key, token_id))

        engine = BatchingEngine(serial, batch)
        engine.step([request("a", 1, 3), request("b", 3, 3), request("c", 129, 1)], emit)
        engine.step([], emit)
        self.assertEqual([item for item in history if item[0] == "emit"], [
            ("emit", "a", 1), ("emit", "a", 0), ("emit", "b", 1),
        ])
        history.clear()
        engine.step([], emit)
        self.assertEqual(history, [
            ("batch", ((0, 2), (1, 3))), ("emit", "a", 2), ("emit", "b", 0),
            ("compact", 1), ("serial", (17,) * 128, 0),
        ])
        self.assertEqual([r.request_id for r in engine._active], ["b", "c"])
        self.assertEqual(engine._active[0].cache, (17, 17, 17, 1))
        history.clear()
        engine.step([], emit)
        self.assertEqual(history, [
            ("serial", (0,), 4), ("emit", "b", 2), ("serial", (17,), 128), ("emit", "c", 1),
        ])
        self.assertEqual(engine._active, [])
        self.assertEqual(engine._groups, {})

    def test_fifo_eight_cap_and_fresh_engine_state(self):
        serial = lambda ids, **kw: ForwardResult(object(), len(ids) + kw["position"], (0, 1))

        def unexpected_batch(_):
            self.fail("One-token requests never enter a decode group")

        engine = BatchingEngine(serial, unexpected_batch)
        seen = []
        arrivals = [request(str(i), 1, 1) for i in range(9)]
        engine.step(arrivals, lambda key, token_id: seen.append((key, token_id)))
        self.assertEqual(len(engine._active), 7)
        self.assertEqual([state.request_id for state in engine._waiting], ["8"])
        for _ in range(8):
            engine.step([], lambda key, token_id: seen.append((key, token_id)))
        self.assertEqual(seen, [(str(i), 1) for i in range(9)])
        fresh = BatchingEngine(serial, unexpected_batch)
        self.assertEqual(list(fresh._waiting), [])
        self.assertEqual(fresh._active, [])

    def test_invalid_batch_result_emits_nothing_and_never_serially_retries(self):
        def serial(ids, *, cache, position, needs_logits):
            return ForwardResult(deepcopy((cache or []) + list(ids)), position + len(ids), (0, 1))

        def wrong(_):
            return DecodedBatch((0,), lambda i: self.fail("invalid output compacted"))

        engine = BatchingEngine(serial, wrong)
        emissions = []
        emit = lambda key, token_id: emissions.append((key, token_id))
        engine.step([request("a", 1, 4), request("b", 2, 4)], emit)
        engine.step([], emit)
        emissions.clear()
        with self.assertRaisesRegex(RuntimeError, "one Python integer"):
            engine.step([], emit)
        self.assertEqual(emissions, [])
        self.assertEqual(engine._groups, {})


class FeasibilityFixtureTests(unittest.TestCase):
    def test_stress_traces_exercise_batches_at_three_fake_step_costs(self):
        class Trial:
            def __init__(self, forward_ns):
                self.now = 0
                self.batches = 0
                self.forward_ns = forward_ns

            def clock(self):
                return self.now

            def wait(self, seconds):
                self.now += round(seconds * 1e9)

            def forward(self, ids, *, cache, position, needs_logits):
                self.now += self.forward_ns
                return ForwardResult((cache or ()) + ids, position + len(ids), (0, 1))

            def batch(self, rows):
                self.now += self.forward_ns * 2
                self.batches += 1
                return DecodedBatch((1,) * len(rows), lambda i: rows[i].cache + (rows[i].last_token,))

        for workload, requests in stress_workloads().items():
            for forward_ns in (5_000_000, 35_000_000, 85_000_000):
                with self.subTest(workload=workload, forward_ns=forward_ns):
                    serial, batch = Trial(forward_ns), Trial(forward_ns)
                    reference = replay(BaselineEngine(serial.forward), workload, requests,
                                       clock_ns=serial.clock, wait=serial.wait)
                    candidate = replay(BatchingEngine(batch.forward, batch.batch), workload, requests,
                                       clock_ns=batch.clock, wait=batch.wait)
                    self.assertGreater(batch.batches, 0)
                    self.assertEqual(candidate["token_ids"], reference["token_ids"])


if __name__ == "__main__":
    unittest.main()

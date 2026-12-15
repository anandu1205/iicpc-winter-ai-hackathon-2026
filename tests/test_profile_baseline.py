import copy
import unittest

from benchmarks.profile_baseline import _latency_comparison
from benchmarks.profile_trace import ProfileEngine, ReplayTrace, diagnostic_replay, summarize_trace
from benchmarks.replay import replay
from src.baseline_engine import BaselineEngine, ForwardResult


class FakeClock:
    def __init__(self):
        self.ns = 0

    def now(self):
        return self.ns

    def advance(self, ns):
        self.ns += ns

    def wait(self, seconds):
        self.advance(round(seconds * 1_000_000_000))


class FakeLogits:
    def __init__(self, clock):
        self.clock = clock

    def argmax(self):
        self.clock.advance(1)
        return self

    def item(self):
        self.clock.advance(3)
        return 0  # Exercise continuation after EOS with a real scalar boundary.


def model(clock):
    clock.advance(5)


def scripted_forward(clock, trace=None):
    def forward(ids, *, cache, position, needs_logits):
        clock.advance(2)
        if trace is None:
            model(clock)
        else:
            trace.call_model(model, clock)
        clock.advance(3)
        return ForwardResult(object() if cache is None else cache,
                             position + len(ids), FakeLogits(clock) if needs_logits else None)
    return forward


def request(request_id, length, budget, arrival_ns=0, steady=False):
    return {
        "request_id": request_id, "prompt_ids": [17] * length,
        "output_tokens": budget, "arrival_ms": arrival_ns / 1_000_000, "steady": steady,
    }


def run_profile(requests, *, workload="burst", event_factory=None):
    clock = FakeClock()
    trace = ReplayTrace(clock_ns=clock.now, event_factory=event_factory)
    engine = ProfileEngine(scripted_forward(clock, trace), trace, max_active=2 if workload == "burst" else 8)
    evidence = diagnostic_replay(engine, workload, requests, wait=clock.wait, deadline_seconds=90)
    return trace, evidence


class DiagnosticTests(unittest.TestCase):
    def setUp(self):
        self.requests = [request("a", 1, 4), request("b", 129, 2), request("c", 1, 1, arrival_ns=1)]

    def test_exact_delivery_slot_prefill_chunk_forward_and_readback_accounting(self):
        trace, evidence = run_profile(self.requests)
        self.assertEqual(evidence["token_ids"], {"a": [0] * 4, "b": [0] * 2, "c": [0]})
        self.assertEqual([op["input_tokens"] for op in trace.operations if op["request_id"] == "b"],
                         [128, 1, 1])
        self.assertEqual([op["position"] for op in trace.operations if op["request_id"] == "b"],
                         [0, 128, 129])
        result = summarize_trace(trace, evidence, {"a", "b"})
        b = result["requests"]["b"]
        self.assertEqual(b["ttft_ns"], 66)
        self.assertEqual(b["components"], {
            "release_delivery_ns": 0, "admission_delay_ns": 0, "first_prefill_wait_ns": 28,
            "interchunk_wait_ns": 14, "prefill_forward_host_ns": 20, "first_argmax_host_ns": 1,
            "first_readback_host_ns": 3, "final_prefill_other_host_ns": 0,
        })
        self.assertEqual(b["prefill_wait_intervals"][1]["work"]["other_decode_forward_ns"], 10)
        c = result["requests"]["c"]
        self.assertEqual(c["ttft_ns"], 107)
        self.assertEqual(c["components"]["release_delivery_ns"], 13)
        self.assertEqual(c["components"]["admission_delay_ns"], 80)
        self.assertEqual(trace.requests["c"]["admission_step"], 4)
        longest = result["steady_worst_gaps"]["b"]
        self.assertEqual(longest["gap_ns"], 28)
        self.assertEqual(longest["work"], {
            "prefill_forward_ns": 0, "own_decode_forward_ns": 10,
            "other_decode_forward_ns": 10, "argmax_ns": 2, "readback_ns": 6,
            "other_host_or_wait_ns": 0,
        })
        self.assertEqual(result["serial_decode_steps"][-1], {
            "step": 3, "decode_order": ["a", "b"], "decode_forward_host_ns": 20,
            "decode_model_host_ns": 10, "decode_argmax_host_ns": 2,
            "decode_readback_host_ns": 6, "inter_decode_host_ns": 0, "decode_span_ns": 28,
        })
        first = trace.operations[0]
        self.assertEqual((first["model_start_ns"], first["model_end_ns"]), (2, 7))

    def test_profile_and_uninstrumented_replay_have_identical_schedules_with_fake_clock(self):
        pressure = [
            *(request(f"s{i}", 1, 5, steady=True) for i in range(4)),
            request("triggered", 129, 1, arrival_ns=2),
        ]
        for name, requests, cap in (("burst", self.requests, 2), ("pressure", pressure, 8)):
            with self.subTest(workload=name):
                clock = FakeClock()
                control = replay(BaselineEngine(scripted_forward(clock), max_active=cap), name, requests,
                                 clock_ns=clock.now, wait=clock.wait)
                trace, diagnostic = run_profile(requests, workload=name)
                self.assertEqual(control, diagnostic)
                steady_ids = {req["request_id"] for req in requests if req["steady"]}
                self.assertEqual(set(summarize_trace(trace, diagnostic, steady_ids)["steady_worst_gaps"]),
                                 steady_ids)
                if name == "pressure":
                    trigger = min(diagnostic["commit_ms"][req][3] for req in steady_ids)
                    self.assertAlmostEqual(diagnostic["scheduled_arrival_ms"]["triggered"], trigger + .000002)

    def test_cuda_event_wait_is_deferred_until_after_replay(self):
        actions = []

        class FakeEvent:
            def record(self):
                actions.append("record")

            def synchronize(self):
                actions.append("synchronize")

            def elapsed_time(self, other):
                self.assert_order(other)
                return 0.5

            @staticmethod
            def assert_order(other):
                if actions[-1] != "synchronize" or not isinstance(other, FakeEvent):
                    raise AssertionError("Events were read before completion.")

        trace, _ = run_profile(self.requests, event_factory=FakeEvent)
        self.assertEqual(actions, ["record"] * (2 * len(trace.operations)))
        trace.resolve_device_times()
        self.assertEqual(actions.count("synchronize"), 1)
        self.assertEqual([op["model_device_ms"] for op in trace.operations], [0.5] * len(trace.operations))

    def test_rejects_callback_time_outside_its_operation(self):
        trace, evidence = run_profile(self.requests)
        malformed = copy.deepcopy(evidence)
        malformed["commit_ms"]["a"][0] += 1
        with self.assertRaisesRegex(ValueError, "Invalid callback"):
            summarize_trace(trace, malformed, set())

    def test_comparison_reports_trials_and_median_shift_not_a_score(self):
        values = [dict(p95_ttft_ms=t, makespan_ms=t + 10, p95_steady_max_gap_ms=t/2)
                  for t in (10, 7, 8)]
        shift = [dict(p95_ttft_ms=t, makespan_ms=t + 10, p95_steady_max_gap_ms=t/2)
                 for t in (7, 9, 12)]
        report = _latency_comparison(values, shift, workload="pressure")
        self.assertEqual(report["p95_ttft_ms"], {
            "control_trials": [10, 7, 8], "diagnostic_trials": [7, 9, 12],
            "control_median": 8, "diagnostic_median": 9, "diagnostic_minus_control_median": 1,
        })
        self.assertEqual(report["p95_steady_max_gap_ms"]["diagnostic_minus_control_median"], .5)


if __name__ == "__main__":
    unittest.main()

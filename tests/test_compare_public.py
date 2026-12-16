"""CPU regressions for the three-variant comparison and durable replay evidence."""

from contextlib import contextmanager, nullcontext
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from benchmarks.compare_public import (
    TrialJournal, VARIANTS, compare_guards, compare_public, validate_stress,
)
from benchmarks.replay import replay
from benchmarks.run_baseline import warmup_requests
from benchmarks.stress_decode import ObservedStressEngine, stress_cases
from src.baseline_engine import BaselineEngine, ForwardResult
from src.decode_batching import DecodedBatch


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def request(key, *, steady=False):
    return {"request_id": key, "arrival_ms": 0, "prompt_ids": [17],
            "output_tokens": 4 if steady else 1, "steady": steady}


class ProtocolTests(unittest.TestCase):
    def test_public_warmup_trials_outputs_and_timing_boundaries(self):
        fixture = {"burst": [request("single")],
                   "pressure": [request(f"s{i}", steady=True) for i in range(4)] + [request("late")]}
        events = []
        engines = []
        inside = False

        def factory(variant):
            self.assertFalse(inside)
            engine = object()
            engines.append(engine)
            events.append(("fresh", variant))
            return engine

        def oracle(req):
            self.assertFalse(inside)
            events.append(("oracle", req["request_id"]))
            return [7] * req["output_tokens"]

        @contextmanager
        def guard():
            nonlocal inside
            self.assertFalse(inside)
            inside = True
            try:
                yield
            finally:
                inside = False

        def reset():
            self.assertFalse(inside)
            events.append("reset")

        def peak():
            self.assertFalse(inside)
            events.append("peak")
            return 42.0

        def fake_replay(engine, workload, requests, *, deadline_seconds):
            self.assertTrue(inside)
            self.assertEqual(deadline_seconds, 90)
            self.assertIs(engine, engines[-1])
            if requests == warmup_requests():
                self.assertEqual(workload, "burst")
                events.append("warmup")
                return {}
            self.assertIs(requests, fixture[workload])
            events.append("replay")
            starts = {r["request_id"]: 4.0 if workload == "pressure" and not r["steady"] else 0.0
                      for r in requests}
            return {
                "scheduled_arrival_ms": starts,
                "commit_ms": {r["request_id"]: [starts[r["request_id"]] + i + 1
                                              for i in range(r["output_tokens"])] for r in requests},
                "token_ids": {r["request_id"]: [7] * r["output_tokens"] for r in requests},
            }

        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            journal = TrialJournal(out, reset_peak=reset, read_peak=peak, guard=guard, replay_fn=fake_replay)
            self.assertTrue(compare_public(fixture, factory, oracle, journal, out, {"gpu": "mock"}))
            raw = read(out / "practice.json")
            self.assertEqual(raw["environment"], {"gpu": "mock"})
            for variants in raw["workloads"].values():
                self.assertEqual(list(variants), list(VARIANTS))
                for value in variants.values():
                    self.assertEqual(len(value["trials"]), 3)
                    self.assertEqual(set(value["trials"][0]),
                                     {"scheduled_arrival_ms", "commit_ms", "token_ids", "peak_allocated_mib"})
            self.assertEqual(len(list(out.glob("*.raw.json"))), 18)
            self.assertEqual(len(list(out.glob("*warmup.done.json"))), 6)
        expected = []
        for requests in fixture.values():
            expected.extend(("oracle", r["request_id"]) for r in requests)
            for variant in VARIANTS:
                expected.extend([("fresh", variant), "warmup"])
                expected.extend([("fresh", variant), "reset", "replay", "peak"] * 3)
        self.assertEqual(events, expected)
        self.assertEqual(len({id(e) for e in engines}), 24)

    def test_guard_boundaries_and_inexactness(self):
        def metrics(span, ttft, gap=7.5, exact=True):
            return {"medians": {"makespan_ms": span, "p95_ttft_ms": ttft, "p95_steady_max_gap_ms": gap},
                    "all_trials_exact": exact}

        baseline = metrics(100, 40, gap=15.0)
        self.assertTrue(compare_guards("pressure", baseline, metrics(125, 50))["eligible_public_comparison"])
        self.assertTrue(compare_guards("burst", baseline, metrics(125, 51))["eligible_public_comparison"])
        self.assertFalse(compare_guards("pressure", baseline, metrics(125, 50.001))["eligible_public_comparison"])
        self.assertFalse(compare_guards("burst", baseline, metrics(125.001, 40))["eligible_public_comparison"])
        self.assertFalse(compare_guards("burst", baseline, metrics(100, 40, exact=False))["eligible_public_comparison"])
        self.assertEqual(compare_guards("pressure", baseline, metrics(100, 40))["primary"]["speedup"], 2)

    def test_cold_termination_does_not_lose_completed_trial(self):
        # Simulate the process exit caused by a hard alarm on Linux without a GPU or POSIX timer.
        code = """
import os, sys
from contextlib import nullcontext
from pathlib import Path
from benchmarks.compare_public import TrialJournal

def produce(*args, **kwargs):
    return {"token_ids":{"r":[7]},"scheduled_arrival_ms":{"r":0}, "commit_ms":{"r":[1]}}

out = Path(sys.argv[1])
journal = TrialJournal(out, reset_peak=lambda:None, read_peak=lambda:2,
                       guard=nullcontext, replay_fn=produce)
request = [{"request_id":"r","prompt_ids":[17],"arrival_ms":0,"output_tokens":1}]
journal.trial("first", object, "burst", request, {"r":[7]})
journal.replay_fn = lambda *a, **k: os._exit(142)
journal.trial("second", object, "burst", request, {"r":[7]})
"""
        with tempfile.TemporaryDirectory() as directory:
            run = subprocess.run([sys.executable, "-B", "-c", code, directory], capture_output=True)
            self.assertEqual(run.returncode, 142, run.stderr)
            out = Path(directory)
            self.assertEqual(read(out / "first.raw.json")["token_ids"], {"r": [7]})
            self.assertEqual(read(out / "first.metrics.json")["exact_request_fraction"], 1)
            self.assertTrue((out / "second.started.json").is_file())
            self.assertFalse((out / "second.raw.json").exists())
            self.assertFalse((out / "practice.json").exists())

    def test_token_mismatch_retains_raw_and_first_difference(self):
        def wrong(*args, **kwargs):
            return {"token_ids": {"r": [8]}, "scheduled_arrival_ms": {"r": 0}, "commit_ms": {"r": [1]}}

        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            journal = TrialJournal(out, reset_peak=lambda: None, read_peak=lambda: 0,
                                   guard=nullcontext, replay_fn=wrong)
            with self.assertRaisesRegex(RuntimeError, "oracle mismatch"):
                journal.trial("case", object, "burst", [request("r")], {"r": [7]})
            self.assertEqual(read(out / "case.raw.json")["token_ids"], {"r": [8]})
            self.assertEqual(read(out / "case.metrics.json")["first_mismatch_per_request"], [
                {"request_id": "r", "token_index": 0, "actual": 8, "expected": 7},
            ])


class StressCoverageTests(unittest.TestCase):
    def test_legal_extremes_and_overlap(self):
        cases = stress_cases()
        self.assertEqual({len(case.requests) for case in cases}, {1, 2, 5, 24})
        for case in cases:
            requests = case.requests
            self.assertEqual(len({r["request_id"] for r in requests}), len(requests))
            self.assertTrue(all(0 <= r["arrival_ms"] <= 5000 and type(r["arrival_ms"]) is int
                                and 1 <= len(r["prompt_ids"]) <= 768
                                and 1 <= r["output_tokens"] <= 64 for r in requests))
            if case.workload == "pressure":
                steady = [r for r in requests if r["steady"]]
                self.assertEqual(len(steady), 4)
                self.assertTrue(all(r["arrival_ms"] == 0 and r["output_tokens"] >= 12 for r in steady))
                self.assertTrue(any(not r["steady"] and r["arrival_ms"] == 0 for r in requests))
        burst = next(c for c in cases if c.name == "burst-queue-24")
        self.assertEqual(burst.requests[0]["prompt_ids"], burst.requests[4]["prompt_ids"])
        self.assertEqual(burst.requests[13]["prompt_ids"][:-1], burst.requests[14]["prompt_ids"][:-1])
        self.assertNotEqual(burst.requests[13]["prompt_ids"][-1], burst.requests[14]["prompt_ids"][-1])

    def test_stress_validation_exercises_real_grouping_and_padding_rejection_with_fake_clock(self):
        class Clock:
            now = 0

            def read(self):
                return self.now

            def wait(self, seconds):
                self.now += round(seconds * 1e9)

        clock = Clock()

        def serial(ids, *, cache, position, needs_logits):
            clock.now += 35_000_000
            return ForwardResult((cache or ()) + ids, position + len(ids), (0, 1))

        def batch(rows):
            clock.now += 55_000_000
            return DecodedBatch((1,) * len(rows), lambda i: rows[i].cache + (rows[i].last_token,))

        def factory(variant):
            if variant == "optimized":
                return ObservedStressEngine(serial, batch, 8)
            return BaselineEngine(serial)

        def fake_replay(engine, workload, requests, *, deadline_seconds):
            return replay(engine, workload, requests, clock_ns=clock.read, wait=clock.wait,
                          deadline_seconds=deadline_seconds)

        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            journal = TrialJournal(out, reset_peak=lambda: None, read_peak=lambda: 0,
                                   guard=nullcontext, replay_fn=fake_replay)
            validate_stress(stress_cases(), factory, lambda r: [1] * r["output_tokens"], journal, out)
            result = read(out / "stress-summary.json")
            self.assertEqual(result["status"], "exact")
            self.assertGreater(result["cases"]["padding-rejection"]["optimized"]["padding_rejections"], 0)
            for name in ("burst-queue-24", "pressure-queue-24"):
                self.assertTrue(any(int(size) > 1 for size in result["cases"][name]["optimized"]["batch_sizes"]))
            self.assertEqual(result["cases"]["singleton-max-cache"]["optimized"]["tokens"], 64)
            self.assertEqual(len(list(out.glob("*.raw.json"))), 10)

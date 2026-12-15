import unittest

from benchmarks.metrics import p95, summarize_trials, trial_metrics


def spec(request_id, release, budget, *, steady=False):
    return {
        "request_id": request_id, "arrival_ms": release, "output_tokens": budget,
        "prompt_ids": [17], "steady": steady,
    }


def burst_case():
    requests = [spec("a", 0, 2), spec("b", 3, 1)]
    return requests, {
        "token_ids": {"a": [5, 0], "b": [2]},
        "scheduled_arrival_ms": {"a": 0.0, "b": 3.0},
        "commit_ms": {"a": [2.0, 10.0], "b": [4.0]},
        "peak_allocated_mib": 3100.5,
    }


class MetricTests(unittest.TestCase):
    def test_nearest_rank_uses_p95_instead_of_the_max_at_twenty(self):
        self.assertEqual(p95(list(reversed(range(1, 21)))), 19)
        self.assertEqual(p95([7, 2, 6, 5]), 7)
        with self.assertRaises(ValueError):
            p95([])

    def test_burst_metrics_hand_calculation(self):
        requests, raw = burst_case()
        result = trial_metrics(requests, raw, {"a": [5, 0], "b": [2]}, pressure=False)
        self.assertEqual(result["exact_request_fraction"], 1.0)
        self.assertEqual(result["p95_ttft_ms"], 2.0)
        self.assertEqual(result["makespan_ms"], 10.0)
        self.assertEqual(result["throughput_tokens_per_s"], 300.0)
        self.assertEqual(result["peak_allocated_mib"], 3100.5)
        self.assertIsNone(result["p95_steady_max_gap_ms"])

    def test_pressure_gap_excludes_the_long_request_but_ttft_includes_it(self):
        specs = [spec(f"s{i}", 0, 4, steady=True) for i in range(1, 5)]
        specs.append(spec("long", 2, 2))
        commits = {f"s{i}": [i, 2 * i, 3 * i, 4 * i] for i in range(1, 5)}
        commits["long"] = [15, 50]
        expected = {name: [3] * len(times) for name, times in commits.items()}
        raw = {
            "token_ids": expected,
            "scheduled_arrival_ms": {"s1": 0, "s2": 0, "s3": 0, "s4": 0, "long": 6},
            "commit_ms": commits,
            "peak_allocated_mib": 100,
        }
        result = trial_metrics(specs, raw, expected, pressure=True)
        self.assertEqual(result["p95_ttft_ms"], 9)
        self.assertEqual(result["steady_stream_max_gaps_ms"], {"s1": 1, "s2": 2, "s3": 3, "s4": 4})
        self.assertEqual(result["max_steady_stream_gap_ms"], 4)
        self.assertEqual(result["p95_steady_max_gap_ms"], 4)
        self.assertEqual(result["makespan_ms"], 50)
        self.assertEqual(result["throughput_tokens_per_s"], 360.0)

        raw["scheduled_arrival_ms"]["long"] = 7
        with self.assertRaisesRegex(ValueError, "contradicts the fixture"):
            trial_metrics(specs, raw, expected, pressure=True)

    def test_exactness_requires_whole_request_and_records_first_difference(self):
        requests, raw = burst_case()
        result = trial_metrics(requests, raw, {"a": [6, 7], "b": [2]}, pressure=False)
        self.assertEqual(result["exact_request_fraction"], 0.5)
        self.assertEqual(
            result["first_mismatch_per_request"],
            [{"request_id": "a", "token_index": 0, "actual": 5, "expected": 6}],
        )

    def test_missing_tokens_invalid_timestamps_and_invalid_peak_are_rejected(self):
        cases = {
            "incomplete token budget": ("token_ids", "a", [5]),
            "out of order": ("commit_ms", "a", [2.0, 1.0]),
            "commit before release": ("commit_ms", "b", [2.0]),
            "non-finite": ("commit_ms", "a", [2.0, float("nan")]),
        }
        expected = {"a": [5, 0], "b": [2]}
        for name, (field, key, invalid) in cases.items():
            with self.subTest(name=name):
                requests, raw = burst_case()
                raw[field][key] = invalid
                with self.assertRaises(ValueError):
                    trial_metrics(requests, raw, expected, pressure=False)
        requests, raw = burst_case()
        raw["peak_allocated_mib"] = -1
        with self.assertRaisesRegex(ValueError, "Invalid peak"):
            trial_metrics(requests, raw, expected, pressure=False)

    def test_three_trial_aggregation_keeps_worst_correctness(self):
        requests, raw = burst_case()
        exact = trial_metrics(requests, raw, {"a": [5, 0], "b": [2]}, pressure=False)
        results = [
            {**exact, "p95_ttft_ms": 9},
            {**exact, "p95_ttft_ms": 2, "exact_request_fraction": 0.5},
            {**exact, "p95_ttft_ms": 5},
        ]
        summary = summarize_trials(results)
        self.assertEqual(summary["medians"]["p95_ttft_ms"], 5)
        self.assertIsNone(summary["medians"]["max_steady_stream_gap_ms"])
        self.assertFalse(summary["all_trials_exact"])
        self.assertEqual(summary["worst_exact_request_fraction"], 0.5)
        with self.assertRaises(ValueError):
            summarize_trials(results[:2])

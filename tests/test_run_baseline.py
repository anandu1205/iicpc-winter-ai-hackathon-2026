import hashlib
import json
import os
import signal
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from benchmarks.replay import replay
from benchmarks.run_baseline import RUNTIME_SOURCES, _check_source_manifest, _hard_trial_deadline, run_workload
from src.baseline_engine import BaselineEngine, ForwardResult


class BenchmarkIntegrityTests(unittest.TestCase):
    def test_oracle_then_warmup_then_three_fresh_trials(self):
        events = []
        engines = []
        requests = [{
            "request_id": "r", "arrival_ms": 0.0, "prompt_ids": [42], "output_tokens": 2,
        }]

        def factory():
            engine = object()
            engines.append(engine)
            events.append("fresh engine")
            return engine

        def oracle(request):
            events.append("oracle")
            self.assertIs(request, requests[0])
            return [0, 7]

        @contextmanager
        def guard():
            events.append("guard enters")
            yield
            events.append("guard leaves")

        def run(engine, workload, released, *, deadline_seconds):
            self.assertIs(engine, engines[-1])
            self.assertEqual(workload, "burst")
            self.assertEqual(deadline_seconds, 90.0)
            if len(engines) == 1:
                events.append("warmup")
                self.assertEqual(
                    [(r["arrival_ms"], r["prompt_ids"], r["output_tokens"]) for r in released],
                    [(0.0, [17] * 32, 3), (0.0, [21] * 160, 3)],
                )
                return {}
            events.append("timed replay")
            self.assertIs(released, requests)
            return {
                "token_ids": {"r": [0, 7]},
                "scheduled_arrival_ms": {"r": 0.0},
                "commit_ms": {"r": [2.0, float(len(engines) + 2)]},
            }

        def peak():
            events.append("read peak")
            return float(3000 + len(engines))

        raw, metrics = run_workload(
            "burst", requests,
            engine_factory=factory, oracle_request=oracle,
            reset_peak=lambda: events.append("reset peak"),
            read_peak_mib=peak, replay_fn=run, timed_guard=guard, progress=lambda _: None,
        )
        self.assertEqual(len({id(item) for item in engines}), 4)
        self.assertEqual(
            events,
            ["oracle", "fresh engine", "warmup"]
            + ["fresh engine", "reset peak", "guard enters", "timed replay",
               "guard leaves", "read peak"] * 3,
        )
        self.assertEqual([t["peak_allocated_mib"] for t in raw], [3002, 3003, 3004])
        self.assertEqual(metrics["medians"]["makespan_ms"], 5.0)
        self.assertTrue(metrics["all_trials_exact"])

    def test_fake_public_workloads_produce_the_official_baseline_trial_shape(self):
        selected = os.environ.get("IICPC_DRAFTS_KIT")
        if selected:
            fixture = Path(selected) / "public-workloads.json"
        else:
            resources = Path(__file__).resolve().parents[2] / "resources"
            matches = list(resources.glob("Algorithmic*/**/public-workloads.json"))
            self.assertEqual(len(matches), 1, "Set IICPC_DRAFTS_KIT to the extracted kit.")
            fixture = matches[0]
        manifest = json.loads(fixture.read_text(encoding="utf-8"))

        for workload, count in (("burst", 288), ("pressure", 320)):
            with self.subTest(workload=workload):
                requests = [
                    {
                        "request_id": item["request_id"], "arrival_ms": item["arrival_ms"],
                        "prompt_ids": [100 + item["topic"]] * item["prompt_tokens"],
                        "output_tokens": item["output_tokens"], "steady": bool(item.get("steady")),
                    }
                    for item in manifest[workload]
                ]
                now_ns = 0

                def advance(amount_ns):
                    nonlocal now_ns
                    now_ns += amount_ns

                def forward(ids, *, cache, position, needs_logits):
                    advance(1_000_000)
                    return ForwardResult(
                        object() if cache is None else cache, position + len(ids),
                        (0.0, 1.0) if needs_logits else None,
                    )

                def fake_replay(engine, name, released, *, deadline_seconds):
                    return replay(
                        engine, name, released, clock_ns=lambda: now_ns,
                        wait=lambda seconds: advance(round(seconds * 1_000_000_000)),
                        deadline_seconds=deadline_seconds,
                    )

                raw, metrics = run_workload(
                    workload, requests, engine_factory=lambda: BaselineEngine(forward),
                    oracle_request=lambda r: [1] * r["output_tokens"],
                    reset_peak=lambda: None, read_peak_mib=lambda: 0.0,
                    replay_fn=fake_replay, progress=lambda _: None,
                )
                self.assertEqual(len(raw), 3)
                self.assertTrue(metrics["all_trials_exact"])
                for trial in raw:
                    self.assertEqual(
                        set(trial), {"token_ids", "scheduled_arrival_ms", "commit_ms", "peak_allocated_mib"}
                    )
                    self.assertEqual(sum(map(len, trial["token_ids"].values())), count)

    def test_source_manifest_rejects_changed_runtime_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            files = {}
            source = b"untimed local unit test fixture\n"
            for name in RUNTIME_SOURCES:
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(source)
                files[name] = hashlib.sha256(source).hexdigest()
            manifest = {"sha256": files}
            (root / "benchmark-source-manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            self.assertEqual(_check_source_manifest(root), manifest)
            (root / RUNTIME_SOURCES[0]).write_bytes(b"modified")
            with self.assertRaisesRegex(ValueError, "Source checksum mismatch"):
                _check_source_manifest(root)

    def test_hard_deadline_arms_and_disarms_even_when_a_replay_fails(self):
        with (
            patch.object(signal, "SIGALRM", 14, create=True),
            patch.object(signal, "ITIMER_REAL", 0, create=True),
            patch.object(signal, "signal", return_value="previous") as handler,
            patch.object(signal, "setitimer", create=True) as timer,
        ):
            with self.assertRaisesRegex(RuntimeError, "test failure"):
                with _hard_trial_deadline():
                    self.assertEqual(timer.call_args.args, (0, 90.0))
                    raise RuntimeError("test failure")
            self.assertEqual(timer.call_args.args, (0, 0))
            self.assertEqual(handler.call_args.args, (14, "previous"))

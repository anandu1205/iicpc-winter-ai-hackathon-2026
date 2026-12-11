import unittest

from benchmarks.replay import replay


class FakeClock:
    def __init__(self):
        self.now_ns = 0
        self.sleeps = []

    def now(self):
        return self.now_ns

    def advance(self, milliseconds):
        self.now_ns += round(milliseconds * 1_000_000)

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now_ns += round(seconds * 1_000_000_000)


class ScriptedEngine:
    """Independent replay double. It does not use the reference scheduler."""

    def __init__(self, clock):
        self.clock = clock
        self.steps = []
        self.active = {}
        self.last_emit = None

    def step(self, arrivals, emit):
        self.last_emit = emit
        self.steps.append(arrivals)
        for request in arrivals:
            self.active[request["request_id"]] = request["output_tokens"]
        for request_id in list(self.active):
            self.clock.advance(0.25)
            emit(request_id, 3)
            self.active[request_id] -= 1
            if not self.active[request_id]:
                del self.active[request_id]
        self.clock.advance(0.5)


def request(request_id, at=0, budget=1, *, steady=False):
    return {
        "request_id": request_id,
        "arrival_ms": at,
        "prompt_ids": [42],
        "output_tokens": budget,
        "steady": steady,
    }


class ReplayTests(unittest.TestCase):
    def test_scheduled_order_idle_wait_and_raw_evidence(self):
        clock = FakeClock()
        engine = ScriptedEngine(clock)
        result = replay(
            engine, "burst", [request("later", 5), request("z"), request("a")],
            clock_ns=clock.now, wait=clock.sleep,
        )
        self.assertEqual(
            [[r["request_id"] for r in step] for step in engine.steps],
            [["z", "a"], ["later"]],
        )
        self.assertEqual(clock.sleeps, [0.004])
        self.assertEqual(
            result,
            {
                "token_ids": {"later": [3], "z": [3], "a": [3]},
                "scheduled_arrival_ms": {"z": 0.0, "a": 0.0, "later": 5.0},
                "commit_ms": {"later": [5.25], "z": [0.25], "a": [0.5]},
            },
        )
        self.assertTrue(all("steady" not in r for step in engine.steps for r in step))

    def test_pressure_uses_first_fourth_commit_and_never_injects_mid_step(self):
        clock = FakeClock()
        engine = ScriptedEngine(clock)
        requests = [request(f"s{i}", budget=12, steady=True) for i in range(4)]
        requests += [request("later", 4), request("offset-zero", 0)]
        result = replay(engine, "pressure", requests, clock_ns=clock.now, wait=clock.sleep)
        steps = [[r["request_id"] for r in step] for step in engine.steps]

        self.assertEqual(steps[0], ["s0", "s1", "s2", "s3"])
        self.assertEqual(steps[1:4], [[], [], []])
        self.assertEqual(steps[4], ["offset-zero"])
        trigger = result["commit_ms"]["s0"][3]
        self.assertEqual(trigger, 4.75)
        self.assertEqual(result["scheduled_arrival_ms"]["offset-zero"], trigger)
        self.assertEqual(result["scheduled_arrival_ms"]["later"], trigger + 4)
        self.assertGreater(result["commit_ms"]["offset-zero"][0], trigger)
        self.assertTrue(all("steady" not in r for step in engine.steps for r in step))

    def test_callback_after_step_is_rejected(self):
        clock = FakeClock()
        engine = ScriptedEngine(clock)
        replay(engine, "burst", [request("a")], clock_ns=clock.now, wait=clock.sleep)
        with self.assertRaisesRegex(RuntimeError, "outside step"):
            engine.last_emit("a", 3)

    def test_per_step_commit_limit_is_checked(self):
        class TooMany:
            def step(self, arrivals, emit):
                for _ in range(9):
                    emit("a", 3)

        clock = FakeClock()
        with self.assertRaisesRegex(RuntimeError, "Per-step commit limit exceeded"):
            replay(TooMany(), "burst", [request("a", budget=10)],
                   clock_ns=clock.now, wait=clock.sleep)

    def test_replay_deadline_includes_the_last_step(self):
        clock = FakeClock()

        class Slow:
            def step(self, arrivals, emit):
                emit("a", 3)
                clock.advance(90_001)

        with self.assertRaises(TimeoutError):
            replay(Slow(), "burst", [request("a")], clock_ns=clock.now, wait=clock.sleep)

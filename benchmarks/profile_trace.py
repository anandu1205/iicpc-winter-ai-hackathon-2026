"""Host and device observations for a diagnostic replay of the frozen baseline."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from time import monotonic_ns

from benchmarks.replay import NS_PER_MS, ReplayEvidence, replay
from src.baseline_engine import BaselineEngine


class ReplayTrace:
    def __init__(self, clock_ns=monotonic_ns, event_factory=None):
        self.clock_ns = clock_ns
        self.event_factory = event_factory
        self.origin_ns = None
        self.steps = []
        self.requests = {}
        self.operations = []
        self.operation = None
        self.events = []

    def replay_clock(self):
        now = self.clock_ns()
        if self.origin_ns is None:
            self.origin_ns = now
        return now

    def now(self):
        return self.clock_ns() - self.origin_ns

    def call_model(self, model, *args, **kwargs):
        """Observe the actual model call inside the unchanged QwenForward."""
        op = self.operation
        if self.event_factory is not None:
            start, end = self.event_factory(), self.event_factory()
            start.record()
        op["model_start_ns"] = self.now()
        result = model(*args, **kwargs)
        op["model_end_ns"] = self.now()
        if self.event_factory is not None:
            end.record()
            self.events.append((op, start, end))
        return result

    def resolve_device_times(self):
        if self.events:
            # The diagnostic worker records all events on its current stream.
            # Wait once, after replay; never introduce a wait between forwards.
            self.events[-1][2].synchronize()
            for op, start, end in self.events:
                op["model_device_ms"] = start.elapsed_time(end)
            self.events.clear()


class _ObservedLogits:
    def __init__(self, logits, trace):
        self.logits = logits
        self.trace = trace

    def argmax(self):
        op = self.trace.operation
        op["argmax_start_ns"] = self.trace.now()
        index = self.logits.argmax()
        op["argmax_end_ns"] = self.trace.now()
        return _ObservedIndex(index, self.trace)


class _ObservedIndex:
    def __init__(self, index, trace):
        self.index = index
        self.trace = trace

    def item(self):
        op = self.trace.operation
        op["readback_start_ns"] = self.trace.now()
        token = self.index.item()
        op["readback_end_ns"] = self.trace.now()
        return token


class ProfileEngine(BaselineEngine):
    """Observe existing scheduler phases without making scheduling decisions."""

    def __init__(self, forward, trace: ReplayTrace, max_active=8):
        super().__init__(forward, max_active)
        self.trace = trace

    def step(self, arrivals, emit):
        delivered_ns = self.trace.now()
        step = {
            "index": len(self.trace.steps),
            "start_ns": delivered_ns,
            "active_at_entry": len(self._active),
            "waiting_at_entry": len(self._waiting),
            "released": [item["request_id"] for item in arrivals],
        }
        self.trace.steps.append(step)
        for item in arrivals:
            self.trace.requests[item["request_id"]] = {"delivered_ns": delivered_ns}
        super().step(arrivals, emit)
        step["end_ns"] = self.trace.now()
        step["active_at_exit"] = len(self._active)

    def _admit_at_step_entry(self):
        before = len(self._active)
        super()._admit_at_step_entry()
        admitted_ns = self.trace.now()
        step = self.trace.steps[-1]
        step["waiting_after_admission"] = len(self._waiting)
        step["admitted"] = [req.request_id for req in self._active[before:]]
        for request_id in step["admitted"]:
            self.trace.requests[request_id].update(
                admitted_ns=admitted_ns, admission_step=step["index"]
            )

    def _prefill(self, request, emit):
        self._observe_operation("prefill", super()._prefill, request, emit)

    def _decode(self, request, emit):
        self._observe_operation("decode", super()._decode, request, emit)

    def _observe_operation(self, phase, run, request, emit):
        op = {
            "request_id": request.request_id,
            "step": self.trace.steps[-1]["index"],
            "phase": phase,
            "start_ns": self.trace.now(),
        }
        self.trace.operations.append(op)
        self.trace.operation = op
        try:
            run(request, emit)
        finally:
            op["end_ns"] = self.trace.now()
            self.trace.operation = None

    def _forward_request(self, request, input_ids, position, *, needs_logits):
        op = self.trace.operation
        op.update(position=position, input_tokens=len(input_ids), forward_start_ns=self.trace.now())
        logits = super()._forward_request(request, input_ids, position, needs_logits=needs_logits)
        op["forward_end_ns"] = self.trace.now()
        return logits

    def _commit(self, request, logits, emit):
        op = self.trace.operation

        def observed_emit(request_id, token_id):
            op["callback_ns"] = self.trace.now()
            emit(request_id, token_id)

        if logits is not None and not isinstance(logits, Sequence):
            logits = _ObservedLogits(logits, self.trace)
        super()._commit(request, logits, observed_emit)


def diagnostic_replay(engine, workload, requests, *, wait, deadline_seconds):
    return replay(
        engine, workload, requests, clock_ns=engine.trace.replay_clock, wait=wait,
        deadline_seconds=deadline_seconds,
    )


def _elapsed(op, name):
    start = op.get(f"{name}_start_ns")
    return 0 if start is None else op[f"{name}_end_ns"] - start


def _overlap(begin, end, start, stop):
    return max(0, min(end, stop) - max(begin, start))


def _interval_work(begin, end, operations, request_id):
    """Partition intersecting host spans; device event times are separate."""
    work = dict.fromkeys(("prefill_forward", "own_decode_forward", "other_decode_forward",
                          "argmax", "readback"), 0)
    for op in operations:
        kind = "prefill_forward"
        if op["phase"] == "decode":
            kind = "own_decode_forward" if op["request_id"] == request_id else "other_decode_forward"
        work[kind] += _overlap(begin, end, op["forward_start_ns"], op["forward_end_ns"])
        for name in ("argmax", "readback"):
            if f"{name}_start_ns" in op:
                work[name] += _overlap(begin, end, op[f"{name}_start_ns"], op[f"{name}_end_ns"])
    work["other_host_or_wait"] = end - begin - sum(work.values())
    if work["other_host_or_wait"] < 0:
        raise ValueError("Host work spans overlap.")
    return {f"{kind}_ns": value for kind, value in work.items()}


def summarize_trace(trace: ReplayTrace, evidence: ReplayEvidence, steady_ids):
    if set(evidence["commit_ms"]) != set(trace.requests):
        raise ValueError("Trace and replay must contain the same requests.")
    by_request, by_step = defaultdict(list), defaultdict(list)
    previous_end = 0
    for op in trace.operations:
        step = trace.steps[op["step"]]
        ordered = [previous_end, op["start_ns"], op["forward_start_ns"]]
        if "model_start_ns" in op:
            ordered += [op["model_start_ns"], op["model_end_ns"]]
        ordered += [op["forward_end_ns"]]
        for name in ("argmax", "readback"):
            if f"{name}_start_ns" in op:
                ordered += [op[f"{name}_start_ns"], op[f"{name}_end_ns"]]
        ordered += [op["callback_ns"]] if "callback_ns" in op else []
        ordered += [op["end_ns"]]
        if (
            ordered != sorted(ordered) or op["start_ns"] < step["start_ns"]
            or op["end_ns"] > step["end_ns"]
        ):
            raise ValueError("Invalid diagnostic operation chronology.")
        previous_end = op["end_ns"]
        by_request[op["request_id"]].append(op)
        by_step[op["step"]].append(op)

    summaries, steady_gaps = {}, {}
    for request_id, req in trace.requests.items():
        ops = by_request[request_id]
        prefill = [op for op in ops if op["phase"] == "prefill"]
        if not prefill:
            raise ValueError(f"Missing prefill operations for {request_id}.")
        released = round(evidence["scheduled_arrival_ms"][request_id] * NS_PER_MS)
        commits = [round(t * NS_PER_MS) for t in evidence["commit_ms"][request_id]]
        callbacks = [op for op in ops if "callback_ns" in op]
        if not commits or len(callbacks) != len(commits) or any(
            not op["callback_ns"] <= commit <= op["end_ns"]
            for op, commit in zip(callbacks, commits, strict=True)
        ) or prefill[-1] is not callbacks[0]:
            raise ValueError(f"Invalid callback evidence for {request_id}.")

        delivery = req["delivered_ns"]
        admitted = req["admitted_ns"]
        spans = [(admitted, prefill[0]["forward_start_ns"])]
        spans.extend(
            (a["forward_end_ns"], b["forward_start_ns"]) for a, b in zip(prefill, prefill[1:])
        )
        if not released <= delivery <= admitted or any(a > b for a, b in spans):
            raise ValueError(f"Invalid admission or prefill chronology for {request_id}.")
        forward_ns = sum(_elapsed(op, "forward") for op in prefill)
        selection_ns = _elapsed(prefill[-1], "argmax")
        readback_ns = _elapsed(prefill[-1], "readback")
        final_host_ns = commits[0] - prefill[-1]["forward_end_ns"] - selection_ns - readback_ns
        if final_host_ns < 0:
            raise ValueError(f"Invalid final prefill timing for {request_id}.")
        components = {
            "release_delivery_ns": delivery - released,
            "admission_delay_ns": admitted - delivery,
            "first_prefill_wait_ns": spans[0][1] - spans[0][0],
            "interchunk_wait_ns": sum(b - a for a, b in spans[1:]),
            "prefill_forward_host_ns": forward_ns,
            "first_argmax_host_ns": selection_ns,
            "first_readback_host_ns": readback_ns,
            "final_prefill_other_host_ns": final_host_ns,
        }
        ttft_ns = commits[0] - released
        if sum(components.values()) != ttft_ns:
            raise ValueError(f"TTFT components do not reconcile for {request_id}.")
        summaries[request_id] = {
            "ttft_ns": ttft_ns,
            "components": components,
            "prefill_wait_intervals": [
                {"start_ns": a, "end_ns": b, "work": _interval_work(a, b, trace.operations, request_id)}
                for a, b in spans
            ],
        }
        if request_id in steady_ids:
            begin, end = max(zip(commits, commits[1:]), key=lambda pair: pair[1] - pair[0])
            steady_gaps[request_id] = {
                "start_ns": begin, "end_ns": end, "gap_ns": end - begin,
                "work": _interval_work(begin, end, trace.operations, request_id),
            }

    serial = []
    for step, operations in by_step.items():
        decodes = [op for op in operations if op["phase"] == "decode"]
        if decodes:
            serial.append({
                "step": step,
                "decode_order": [op["request_id"] for op in decodes],
                "decode_forward_host_ns": sum(_elapsed(op, "forward") for op in decodes),
                "decode_model_host_ns": sum(_elapsed(op, "model") for op in decodes),
                "decode_argmax_host_ns": sum(_elapsed(op, "argmax") for op in decodes),
                "decode_readback_host_ns": sum(_elapsed(op, "readback") for op in decodes),
                "inter_decode_host_ns": sum(
                    b["start_ns"] - a["end_ns"] for a, b in zip(decodes, decodes[1:])
                ),
                "decode_span_ns": decodes[-1]["end_ns"] - decodes[0]["start_ns"],
            })
    return {"requests": summaries, "steady_worst_gaps": steady_gaps, "serial_decode_steps": serial}

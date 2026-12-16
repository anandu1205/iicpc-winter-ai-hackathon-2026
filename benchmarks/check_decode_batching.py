"""Targeted pinned-T4 exactness and decode-stage diagnostics, outside official timing."""

from __future__ import annotations

import argparse
import os
import platform
import subprocess
from pathlib import Path
from random import Random
from statistics import median
from time import monotonic_ns
from types import SimpleNamespace

from benchmarks.oracle import greedy_tokens
from benchmarks.replay import replay
from benchmarks.run_baseline import MODEL, REVISION, _hard_trial_deadline, _sha256, _write_json, warmup_requests
from src.baseline_engine import BaselineEngine, _greedy_token
from src.decode_batching import BatchingEngine, DecodeRow, decode_groups
from src.qwen_batch_forward import QwenBatchForward
from src.qwen_forward import QwenForward
from submission import make_engine


class ObservedBatchForward(QwenBatchForward):
    """Instrument only the probe, with one final device wait after replay."""

    def __init__(self, target, torch):
        super().__init__(target, "cuda:0")
        self.torch = torch
        self.records = []
        self.events = []
        self.pending = ()

    def __call__(self, rows):
        if self.pending:
            raise RuntimeError("A new batch started before all previous callbacks.")
        self.records.append({
            "cache_lengths": [row.length for row in rows], "stages": [], "callbacks": [],
            "start_ns": monotonic_ns(),
        })
        result = super().__call__(rows)
        self.pending = result.token_ids
        return result

    def _measure(self, name, device, run, *args):
        row = {"stage": name}
        if device:
            start, end = (self.torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
        now = monotonic_ns()
        result = run(*args)
        row["wall_ms"] = (monotonic_ns() - now) / 1e6
        if device:
            end.record()
            self.events.append((row, start, end))
        self.records[-1]["stages"].append(row)
        return result

    def _pack(self, *args):
        return self._measure("pack", True, super()._pack, *args)

    def _run_model(self, *args):
        return self._measure("forward", True, super()._run_model, *args)

    def _read_tokens(self, logits):
        indices = self._measure("argmax", True, lambda: logits[:, -1, :].argmax(dim=-1))
        ids = self._measure("readback", False, lambda: tuple(indices.tolist()))
        self.records[-1]["host_ready_ns"] = monotonic_ns()
        return ids

    def _compact(self, *args):
        return self._measure("compact", True, super()._compact, *args)

    def callback(self, request_id, token_id):
        if self.pending:
            now = monotonic_ns()
            if token_id != self.pending[0]:
                raise RuntimeError("Callback does not match the selected batch token.")
            self.pending = self.pending[1:]
            record = self.records[-1]
            record["callbacks"].append({
                "request_id": request_id, "token_id": token_id,
                "batch_start_to_callback_ms": (now - record["start_ns"]) / 1e6,
                "host_ready_to_callback_ms": (now - record["host_ready_ns"]) / 1e6,
            })

    def finish(self):
        if self.pending:
            raise RuntimeError("Missing callbacks for the final observed batch.")
        if self.events:
            self.events[-1][2].synchronize()
            for row, start, end in self.events:
                row["device_span_ms"] = start.elapsed_time(end)
            self.events.clear()
        summary = {}
        for name in ("pack", "forward", "argmax", "readback", "compact"):
            spans = [s for r in self.records for s in r["stages"] if s["stage"] == name]
            if spans:
                summary[name] = {"count": len(spans), "median_wall_ms": median(s["wall_ms"] for s in spans)}
                if "device_span_ms" in spans[0]:
                    summary[name]["median_device_span_ms"] = median(s["device_span_ms"] for s in spans)
        return summary


class ObservedEngine(BatchingEngine):
    def __init__(self, serial, observed):
        super().__init__(serial, observed)
        self.observed = observed

    def step(self, arrivals, emit):
        def observed_emit(request_id, token_id):
            self.observed.callback(request_id, token_id)
            emit(request_id, token_id)

        super().step(arrivals, observed_emit)


def prompt(size, seed):
    rng = Random(seed)
    return [rng.randrange(32, 8000) for _ in range(size)]


def make_history(serial, input_ids, additional):
    cache = None
    for start in range(0, len(input_ids), 128):
        result = serial(tuple(input_ids[start:start + 128]), cache=cache, position=start, needs_logits=True)
        cache = result.cache
    token = _greedy_token(result.logits)
    length = len(input_ids)
    for _ in range(additional):
        result = serial((token,), cache=cache, position=length, needs_logits=True)
        cache, token, length = result.cache, _greedy_token(result.logits), length + 1
    return DecodeRow(token, length, cache)


class CheckedForward(QwenBatchForward):
    """Check actual packed model inputs and keep first-divergence evidence."""

    def _pack(self, torch, cache_type, rows, lengths):
        tokens, positions, mask, packed = super()._pack(torch, cache_type, rows, lengths)
        width = max(lengths)
        self.inputs = {
            "input_ids": tokens.tolist(), "position_ids": positions.tolist(),
            "mask_rows": None if mask is None else mask[:, 0, 0, :].tolist(),
            "packed_history_length": packed.get_seq_length(),
        }
        expected_mask = None if min(lengths) == width else [
            [column >= width - length for column in range(width + 1)] for length in lengths
        ]
        if self.inputs != {
            "input_ids": [[row.last_token] for row in rows],
            "position_ids": [[length] for length in lengths],
            "mask_rows": expected_mask, "packed_history_length": width,
        }:
            raise AssertionError(f"Unexpected packed decode inputs: {self.inputs}")
        return tokens, positions, mask, packed

    def _read_tokens(self, logits):
        self.last_logits = logits
        return super()._read_tokens(logits)


def check_batch_rows(target, torch, geometry, rounds, failure_path):
    serial = QwenForward(target, "cuda:0")
    batch = CheckedForward(target, "cuda:0")
    rows = tuple(make_history(serial, prompt(size, i + 100), additional)
                 for i, (size, additional) in enumerate(geometry))
    isolated = rows
    sequences = [[] for _ in rows]
    checked_inputs = []
    for round_index in range(rounds):
        lengths = [r.length for r in rows]
        if list(decode_groups(lengths, allow_padding=True)) != [range(len(rows))]:
            raise AssertionError(f"Probe geometry does not fit the production grouping bound: {lengths}")
        result = batch(rows)
        checked_inputs.append(batch.inputs)
        packed_next = [result.cache_for_row(index) for index in range(len(rows))]
        isolated_next = []
        for index, (row, reference, compact) in enumerate(zip(rows, isolated, packed_next, strict=True)):
            if compact.get_seq_length() != row.length + 1:
                raise AssertionError("Logical cache length did not grow by one.")
            for (keys, values, _), (old_keys, old_values, _) in zip(compact, row.cache, strict=True):
                if (
                    not torch.equal(keys[..., :-1, :], old_keys)
                    or not torch.equal(values[..., :-1, :], old_values)
                ):
                    raise AssertionError("Packing or compaction changed an existing cache position.")
            expected = serial((reference.last_token,), cache=reference.cache, position=reference.length,
                              needs_logits=True)
            actual_token, expected_token = result.token_ids[index], _greedy_token(expected.logits)
            if actual_token != expected_token:
                mismatch = {
                    "round": round_index, "row": index, "lengths": lengths,
                    "input_token": row.last_token, "actual": actual_token, "expected": expected_token,
                    "batch_top2_ids": batch.last_logits[index, -1].topk(2).indices.tolist(),
                    "serial_top2_ids": expected.logits.topk(2).indices.tolist(),
                }
                _write_json(failure_path, {
                    "status": "mismatch", "first_difference": mismatch,
                    "prompt_and_additional_history": geometry,
                    "prompt_ids": [prompt(size, i + 100) for i, (size, _) in enumerate(geometry)],
                    "completed_token_prefixes": sequences, "checked_batch_inputs": checked_inputs,
                    "failed_batch_token_ids": result.token_ids,
                    "logit_encoding": "float32 bit patterns as signed int32",
                    "batched_logits": batch.last_logits[index, -1].float().contiguous().view(torch.int32).tolist(),
                    "serial_logits": expected.logits.float().contiguous().view(torch.int32).tolist(),
                })
                raise AssertionError(f"Greedy token mismatch. Evidence saved to {failure_path}: {mismatch}")
            sequences[index].append(actual_token)
            isolated_next.append(DecodeRow(expected_token, reference.length + 1, expected.cache))

        # All returned rows must own separate storage, including every K and V.
        pointers = [tensor.untyped_storage().data_ptr() for cache in packed_next
                    for keys, values, _ in cache for tensor in (keys, values)]
        if len(pointers) != len(set(pointers)):
            raise AssertionError("Compacted request caches share backing storage.")
        rows = tuple(DecodeRow(token, row.length + 1, cache) for token, row, cache
                     in zip(result.token_ids, rows, packed_next, strict=True))
        isolated = tuple(isolated_next)
    return {"status": "exact", "prompt_and_additional_history": geometry, "rounds": rounds,
            "token_ids": sequences, "checked_batch_inputs": checked_inputs}


def request(key, size, budget, arrival, *, steady=False):
    return {
        "request_id": str(key), "prompt_ids": prompt(size, key % 5),
        "output_tokens": budget, "arrival_ms": arrival, "steady": steady,
    }


def stress_workloads():
    burst = [request(i, length, 12 + 2 * i if i < 4 else 1 + i % 5, (i // 4) * 25)
             for i, length in enumerate((127, 128, 129, 160, 1, 256, 96, 384, 768, 127, 132, 160))]
    pressure = [request(i, 122 + 8 * i, 12 + 2 * i, 0, steady=True) for i in range(4)]
    pressure.extend(request(i + 4, length, 3 + i % 4, (i // 2) * 45)
                    for i, length in enumerate((768, 257, 384, 130, 128, 257)))
    return {"burst": burst, "pressure": pressure}


def check_replay(model, torch, workload, requests, failure_path):
    expected = {r["request_id"]: greedy_tokens(model, "cuda:0", r["prompt_ids"], r["output_tokens"])
                for r in requests}
    context = SimpleNamespace(target=model, device="cuda:0", eos_id=model.config.eos_token_id, max_active=8)
    replay(make_engine(context, "ablation"), "burst", warmup_requests())
    results = {}
    latest = {}

    def remember_forward(_module, _args, kwargs, output):
        latest.update(
            input_ids=kwargs["input_ids"], positions=kwargs.get("position_ids"),
            mask=kwargs.get("attention_mask"), logits=output.logits[:, -1, :],
        )

    def validated_replay(variant, engine, observed=None):
        seen = {key: [] for key in expected}
        callbacks, delivered = [], []
        origin = monotonic_ns()
        latest.clear()

        def run_step(arrivals, emit):
            delivered.extend({"request_id": item["request_id"], "arrival_ms": item["arrival_ms"],
                              "delivery_ms": (monotonic_ns() - origin) / 1e6} for item in arrivals)

            def check_commit(key, token):
                position = len(seen[key])
                callbacks.append({
                    "request_id": key, "token_index": position, "actual": token,
                    "observed_ms": (monotonic_ns() - origin) / 1e6,
                })
                if position >= len(expected[key]) or token != expected[key][position]:
                    _write_json(failure_path, {
                        "status": "mismatch", "workload": workload, "variant": variant,
                        "requests": requests, "oracle": expected, "accepted_token_prefixes": seen,
                        "arrivals_delivered": delivered, "callbacks_through_mismatch": callbacks,
                        "last_forward": {name: None if value is None else value.tolist()
                                         for name, value in latest.items() if name != "logits"},
                        "logit_encoding": "float32 bit patterns as signed int32",
                        "last_forward_logits": latest["logits"].float().contiguous().view(torch.int32).tolist()
                        if "logits" in latest else None,
                        "previous_exact_replays": results,
                        "observed_batches": [] if observed is None else observed.records,
                    })
                    raise AssertionError(f"{workload} {variant}: first token mismatch; see {failure_path}.")
                seen[key].append(token)
                emit(key, token)

            engine.step(arrivals, check_commit)

        handle = model.register_forward_hook(remember_forward, with_kwargs=True)
        try:
            with _hard_trial_deadline():
                return replay(SimpleNamespace(step=run_step), workload, requests)
        finally:
            handle.remove()

    for variant in ("ablation", "optimized"):
        results[variant] = validated_replay(variant, make_engine(context, variant))

    observed = ObservedBatchForward(model, torch)
    results["observed"] = validated_replay(
        "observed", ObservedEngine(QwenForward(model, "cuda:0"), observed), observed,
    )
    summary = observed.finish()
    if not observed.records:
        raise AssertionError(f"{workload} did not exercise a decoded batch.")
    return {"replays": results, "batches": observed.records,
            "stage_summary": summary, "mismatches": {}, "status": "exact"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="A new local evidence directory")
    args = parser.parse_args()

    import torch
    import torchvision
    import transformers
    from transformers import Qwen2ForCausalLM

    versions = (torch.__version__, torchvision.__version__, transformers.__version__, torch.version.cuda)
    if (
        versions != ("2.12.0+cu126", "0.27.0+cu126", "5.15.1", "12.6")
        or torch.cuda.device_count() != 1 or torch.cuda.get_device_name(0).split()[-1] != "T4"
        or torch.cuda.get_device_capability(0) != (7, 5)
    ):
        raise SystemExit(f"Expected the official pinned environment on one T4, got {versions}.")
    args.out.mkdir()
    model = Qwen2ForCausalLM.from_pretrained(
        MODEL, revision=REVISION, dtype=torch.float16, attn_implementation="sdpa",
    ).to("cuda:0").eval()
    if (
        model.config._commit_hash != REVISION or model.config._attn_implementation != "sdpa"
        or any(p.dtype != torch.float16 or p.device != torch.device("cuda:0") for p in model.parameters())
        or any(module.training for module in model.modules())
    ):
        raise RuntimeError("Expected the pinned FP16 SDPA target in evaluation mode.")
    cases = (
        ("equal-two", [(127, 0)] * 2, 5),
        ("equal-four", [(129, 0)] * 4, 5),
        ("mixed-four", [(127, 0), (128, 0), (129, 0), (192, 0)], 8),
        ("near-limit", [(768, 0), (768, 1), (768, 62), (768, 62)], 1),
    )
    passed = False
    try:
        for name, geometry, rounds in cases:
            result = check_batch_rows(model, torch, geometry, rounds, args.out / f"{name}-mismatch.json")
            _write_json(args.out / f"{name}.json", result)
            print(f"{name}: greedy IDs, retained KV and cache isolation passed", flush=True)
        for workload, requests in stress_workloads().items():
            result = check_replay(model, torch, workload, requests, args.out / f"{workload}-mismatch.json")
            _write_json(args.out / f"{workload}.json", result)
            print(f"{workload}: exact replay; {len(result['batches'])} observed batches", flush=True)
        passed = True
    finally:
        _write_json(args.out / "provenance.json", {
            "diagnostic_only": True, "status": "exact" if passed else "failed", "gpu": torch.cuda.get_device_name(0), "versions": versions,
            "python": platform.python_version(), "platform": platform.platform(),
            "colab_release_tag": os.environ.get("COLAB_RELEASE_TAG"),
            "driver": subprocess.check_output(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
            ).strip(),
            "source_sha256": {
                name: _sha256(Path(__file__).resolve().parents[1] / name) for name in (
                    "src/baseline_engine.py", "src/qwen_forward.py", "src/decode_batching.py",
                    "src/qwen_batch_forward.py", "submission.py", "benchmarks/check_decode_batching.py",
                )
            },
            "target_revision": REVISION, "dtype": "float16", "attention": "sdpa",
            "artifact_sha256": {path.name: _sha256(path) for path in sorted(args.out.glob("*.json"))},
        })
    print("DECODE BATCHING T4 FEASIBILITY PASSED", flush=True)


if __name__ == "__main__":
    main()

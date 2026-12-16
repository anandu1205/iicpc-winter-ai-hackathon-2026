"""Run the uninstrumented public comparison or separate decode stress validation."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from contextlib import AbstractContextManager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
from tempfile import NamedTemporaryFile
from types import SimpleNamespace
from zipfile import ZipFile

from benchmarks.metrics import summarize_trials, trial_metrics
from benchmarks.oracle import greedy_tokens
from benchmarks.replay import Engine, replay
from benchmarks.run_baseline import (
    DEADLINE_SECONDS, KIT_SHA256, MODEL, REVISION, ROOT, TRIAL_COUNT, WORKLOADS,
    _check_source_manifest, _hard_trial_deadline, _package_versions, _prepare_inputs, _sha256,
    warmup_requests,
)
from benchmarks.stress_decode import ObservedStressEngine, stress_cases
from src.baseline_engine import BaselineEngine, MAX_ACTIVE_REQUESTS, PREFILL_CHUNK_SIZE
from src.decode_batching import MAX_DECODE_BATCH
from src.qwen_batch_forward import QwenBatchForward
from src.qwen_forward import QwenForward
from submission import make_engine


VARIANTS = ("baseline", "optimized", "ablation")
MAX_BASELINE_RATIO = 1.25
MANIFEST = "benchmark-source-manifest.json"
REQUIRED_CANDIDATE = {
    "submission.py", "src/decode_batching.py", "src/qwen_batch_forward.py",
    "benchmarks/compare_public.py", "benchmarks/stress_decode.py",
}


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def save_json(path: Path, value) -> None:
    """Publish a complete checkpoint after flushing it to disk."""
    with NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=path.parent,
                            prefix=path.name + ".", suffix=".partial", delete=False) as handle:
        temp = Path(handle.name)
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    temp.replace(path)


class TrialJournal:
    def __init__(self, directory: Path, *, reset_peak: Callable, read_peak: Callable,
                 guard: Callable[[], AbstractContextManager] = _hard_trial_deadline, replay_fn=replay):
        self.directory = directory
        self.reset_peak = reset_peak
        self.read_peak = read_peak
        self.guard = guard
        self.replay_fn = replay_fn

    def warmup(self, prefix, engine_factory):
        key = f"{prefix}-warmup"
        save_json(self.directory / f"{key}.started.json", {"id": key, "started_utc": utc_now()})
        engine = engine_factory()
        with self.guard():
            self.replay_fn(engine, "burst", warmup_requests(), deadline_seconds=DEADLINE_SECONDS)
        save_json(self.directory / f"{key}.done.json", {"id": key, "finished_utc": utc_now()})

    def trial(self, key, engine_factory, workload, requests, expected):
        save_json(self.directory / f"{key}.started.json", {
            "id": key, "workload": workload, "started_utc": utc_now(), "deadline_seconds": DEADLINE_SECONDS,
        })
        engine = engine_factory()
        self.reset_peak()
        with self.guard():
            replayed = self.replay_fn(engine, workload, requests, deadline_seconds=DEADLINE_SECONDS)
        raw = {**replayed, "peak_allocated_mib": self.read_peak()}
        # Save a finished replay before any metric or exactness validation can fail.
        save_json(self.directory / f"{key}.raw.json", raw)
        metrics = trial_metrics(requests, raw, expected, pressure=workload == "pressure")
        save_json(self.directory / f"{key}.metrics.json", metrics)
        if metrics["exact_request_fraction"] != 1.0:
            raise RuntimeError(f"{key}: oracle mismatch. Raw and first-divergence records were retained.")
        return raw, metrics, engine


def compare_guards(workload, baseline, optimized):
    metrics = ("makespan_ms", "p95_ttft_ms") if workload == "pressure" else ("makespan_ms",)
    checks = {}
    for metric in metrics:
        reference, measured = (x["medians"][metric] for x in (baseline, optimized))
        limit = reference * MAX_BASELINE_RATIO
        checks[metric] = {
            "baseline": reference, "optimized": measured, "limit": limit,
            "ratio": measured / reference if reference else None, "pass": measured <= limit,
        }
    primary = "p95_ttft_ms" if workload == "burst" else "p95_steady_max_gap_ms"
    reference, measured = (x["medians"][primary] for x in (baseline, optimized))
    return {
        "eligible_public_comparison": baseline["all_trials_exact"] and optimized["all_trials_exact"]
        and all(check["pass"] for check in checks.values()),
        "checks": checks,
        "primary": {"metric": primary, "baseline": reference, "optimized": measured,
                    "speedup": reference / measured if measured else None},
    }


def compare_public(workloads, factory, oracle, journal, directory, environment):
    raw_workloads, summaries = {}, {}
    for workload in WORKLOADS:
        requests = workloads[workload]
        expected = {r["request_id"]: oracle(r) for r in requests}
        save_json(directory / f"{workload}-oracle.json", expected)
        raw_variants, variants = {}, {}
        for variant in VARIANTS:
            prefix = f"{workload}-{variant}"
            make = lambda: factory(variant)
            journal.warmup(prefix, make)
            raw_trials, measurements = [], []
            for index in range(1, TRIAL_COUNT + 1):
                key = f"{prefix}-{index}"
                print(f"{key}: starting uninstrumented replay", flush=True)
                raw, metrics, _ = journal.trial(key, make, workload, requests, expected)
                raw_trials.append(raw)
                measurements.append(metrics)
            raw_variants[variant] = {"trials": raw_trials}
            variants[variant] = summarize_trials(measurements)
        raw_workloads[workload] = raw_variants
        summaries[workload] = {
            "variants": variants,
            "guards": compare_guards(workload, variants["baseline"], variants["optimized"]),
        }
    save_json(directory / "comparison.json", {"public_practice_only": True, "workloads": summaries})
    save_json(directory / "practice.json", {"environment": environment, "workloads": raw_workloads})
    return all(summary["guards"]["eligible_public_comparison"] for summary in summaries.values())


def validate_stress(cases, factory, oracle, journal, directory):
    summaries = {}
    for case in cases:
        expected = {r["request_id"]: oracle(r) for r in case.requests}
        save_json(directory / f"{case.name}-oracle.json", expected)
        variants = {}
        for variant in ("ablation", "optimized"):
            key = f"{case.name}-{variant}"
            print(f"{key}: starting stress validation", flush=True)
            _, metrics, engine = journal.trial(
                key, lambda: factory(variant), case.workload, case.requests, expected,
            )
            variants[variant] = {"requests": metrics["exact_requests"], "tokens": metrics["emitted_tokens"]}
            if variant == "optimized":
                variants[variant].update(
                    batch_sizes=dict(engine.group_sizes), padding_rejections=engine.padding_rejections,
                )
                if case.name == "padding-rejection" and not engine.padding_rejections:
                    save_json(directory / f"{case.name}-coverage.json", variants)
                    raise RuntimeError("Stress case did not exercise padding rejection.")
                if case.name in ("burst-queue-24", "pressure-queue-24") and not any(
                    size > 1 for size in engine.group_sizes
                ):
                    save_json(directory / f"{case.name}-coverage.json", variants)
                    raise RuntimeError(f"{case.name} did not exercise an optimized batch.")
        summaries[case.name] = variants
        save_json(directory / f"{case.name}-coverage.json", variants)
    save_json(directory / "stress-summary.json", {"status": "exact", "cases": summaries})


def verify_source(snapshot: Path):
    manifest = _check_source_manifest(ROOT)
    hashes = manifest["sha256"]
    if not REQUIRED_CANDIDATE <= hashes.keys():
        raise ValueError("Source manifest is missing comparison or candidate runtime code.")
    with ZipFile(snapshot) as archive:
        if json.loads(archive.read(MANIFEST)) != manifest:
            raise ValueError("Extracted source manifest differs from the snapshot.")
        for name, expected in hashes.items():
            if hashlib.sha256(archive.read(name)).hexdigest() != expected:
                raise ValueError(f"Source snapshot checksum mismatch: {name}")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("public", "stress"), required=True)
    parser.add_argument("--kit", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="New results directory outside the checkout")
    args = parser.parse_args()
    if platform.system() != "Linux" or args.out.resolve().is_relative_to(ROOT):
        raise SystemExit("Use a separate Linux process on hosted Colab and write outside the source checkout.")
    manifest = verify_source(args.snapshot)
    if _sha256(args.kit) != KIT_SHA256:
        raise SystemExit("Official participant kit checksum mismatch.")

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
        raise SystemExit("Expected official pinned packages on one hosted T4.")

    args.out.mkdir()
    environment = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
                   "transformers": transformers.__version__, "target_revision": REVISION}
    save_json(args.out / "provenance.json", {
        "mode": args.mode, "started_utc": utc_now(), "environment": environment,
        "python": platform.python_version(), "platform": platform.platform(),
        "colab_release_tag": os.environ.get("COLAB_RELEASE_TAG"), "packages": _package_versions(),
        "cuda_build": torch.version.cuda, "compute_capability": [7, 5],
        "gpu_total_memory_mib": torch.cuda.get_device_properties(0).total_memory / 2**20,
        "driver": subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
        ).strip(),
        "model": MODEL, "attention": "sdpa", "dtype": "float16", "tokenizer_revision": REVISION,
        "source_zip_sha256": _sha256(args.snapshot), "source_manifest": manifest,
        "participant_kit_sha256": KIT_SHA256, "public_workload_order": WORKLOADS,
        "public_variant_order": VARIANTS, "public_trials_per_variant": TRIAL_COUNT,
        "public_warmup": warmup_requests(), "deadline_seconds": DEADLINE_SECONDS,
        "max_active": MAX_ACTIVE_REQUESTS, "prefill_chunk": PREFILL_CHUNK_SIZE,
        "admission": "FIFO at step entry", "max_decode_batch": MAX_DECODE_BATCH,
        "max_padded_attention_ratio": 1.5, "clock": "host monotonic_ns at callback entry",
    })

    def reset_peak():
        torch.cuda.synchronize(0)
        torch.cuda.reset_peak_memory_stats(0)

    journal = TrialJournal(args.out, reset_peak=reset_peak,
                           read_peak=lambda: torch.cuda.max_memory_allocated(0) / 2**20)
    try:
        if args.mode == "public":
            prepared = _prepare_inputs(args.kit, args.out)
            workloads = json.loads(prepared.read_text(encoding="utf-8"))
            save_json(args.out / "input-integrity.json", {"prepared-inputs.json": _sha256(prepared)})
        else:
            cases = stress_cases()
            save_json(args.out / "stress-inputs.json", {
                case.name: {"workload": case.workload, "requests": case.requests} for case in cases
            })

        target = Qwen2ForCausalLM.from_pretrained(
            MODEL, revision=REVISION, dtype=torch.float16, attn_implementation="sdpa",
        ).to("cuda:0").eval()
        if (
            target.config._commit_hash != REVISION or target.config._attn_implementation != "sdpa"
            or any(p.dtype != torch.float16 or p.device != torch.device("cuda:0")
                   for p in target.parameters())
            or any(module.training for module in target.modules())
        ):
            raise RuntimeError("Loaded model differs from the pinned FP16 SDPA target.")
        context = SimpleNamespace(target=target, device="cuda:0", eos_id=target.config.eos_token_id,
                                  max_active=MAX_ACTIVE_REQUESTS)

        def factory(variant) -> Engine:
            if variant == "baseline":
                return BaselineEngine(QwenForward(target, context.device))
            if args.mode == "stress" and variant == "optimized":
                return ObservedStressEngine(QwenForward(target, context.device),
                                            QwenBatchForward(target, context.device), context.max_active)
            return make_engine(context, variant)

        def oracle(request):
            return greedy_tokens(target, context.device, request["prompt_ids"], request["output_tokens"])

        if args.mode == "public":
            eligible = compare_public(workloads, factory, oracle, journal, args.out, environment)
            status = "all_public_guards_passed" if eligible else "public_guard_failed"
        else:
            validate_stress(cases, factory, oracle, journal, args.out)
            status = "stress_exact"
    except Exception as error:
        save_json(args.out / "failure.json", {"type": type(error).__name__, "message": str(error),
                                             "failed_utc": utc_now()})
        raise
    save_json(args.out / "completion.json", {
        "status": status, "completed_utc": utc_now(),
        "artifact_sha256": {path.name: _sha256(path) for path in sorted(args.out.glob("*.json"))},
    })
    print(status.upper(), flush=True)


if __name__ == "__main__":
    main()

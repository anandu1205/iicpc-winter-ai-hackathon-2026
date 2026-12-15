"""Run diagnostic-only replays alongside a separately measured baseline."""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
from pathlib import Path
from statistics import median
from time import sleep

from benchmarks.metrics import summarize_trials, trial_metrics
from benchmarks.oracle import greedy_tokens
from benchmarks.profile_trace import ProfileEngine, ReplayTrace, diagnostic_replay, summarize_trace
from benchmarks.replay import replay
from benchmarks.run_baseline import (
    DEADLINE_SECONDS, KIT_SHA256, MODEL, REVISION, ROOT, TRIAL_COUNT, WORKLOADS,
    _check_source_manifest, _hard_trial_deadline, _prepare_inputs, _sha256, _write_json,
    warmup_requests,
)
from src.baseline_engine import BaselineEngine
from src.qwen_forward import QwenForward


FROZEN_SOURCE_ZIP = "5d1ed09daa491f6e5dbcbc9b8fa6fb9c88f984ec93a2a442895cdc39675a526a"
PROFILE_SOURCES = ("benchmarks/profile_baseline.py", "benchmarks/profile_trace.py")


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _read_control(path):
    provenance = _read_json(path / "baseline-provenance.json")
    if (
        provenance["status"] != "exact" or provenance["source_zip_sha256"] != FROZEN_SOURCE_ZIP
        or provenance["participant_kit_sha256"] != KIT_SHA256
        or provenance["trials_per_workload"] != TRIAL_COUNT
        or provenance["deadline_seconds"] != DEADLINE_SECONDS
        or provenance["warmup"] != warmup_requests()
    ):
        raise ValueError("Run the frozen baseline control with the archived source and official kit.")
    for name in ("baseline-raw.json", "baseline-metrics.json", "prepared-inputs.json"):
        if _sha256(path / name) != provenance["artifact_sha256"][name]:
            raise ValueError(f"Control evidence checksum mismatch: {name}")
    manifest = _check_source_manifest(ROOT)
    if manifest != provenance["source_manifest"]:
        raise ValueError("Local frozen source manifest differs from the control.")
    return provenance, _read_json(path / "baseline-raw.json")


def _run_diagnostic_trial(target, requests, workload, event_factory):
    trace = ReplayTrace(event_factory=event_factory)

    def observed_target(*args, **kwargs):
        return trace.call_model(target, *args, **kwargs)

    engine = ProfileEngine(QwenForward(observed_target, "cuda:0"), trace)
    with _hard_trial_deadline():
        raw = diagnostic_replay(engine, workload, requests, wait=sleep,
                                deadline_seconds=DEADLINE_SECONDS)
    trace.resolve_device_times()
    commits = [op for op in trace.operations if "callback_ns" in op]
    if (
        any("model_end_ns" not in op for op in trace.operations)
        or any("readback_end_ns" not in op for op in commits)
        or (event_factory is not None and any("model_device_ms" not in op for op in trace.operations))
    ):
        raise RuntimeError("Missing diagnostic spans.")
    steady_ids = {req["request_id"] for req in requests if req.get("steady")}
    summary = summarize_trace(trace, raw, steady_ids)
    return raw, summary, {
        "steps": trace.steps, "requests": trace.requests, "operations": trace.operations,
    }


def _latency_comparison(control_trials, diagnostic_trials, *, workload):
    """Describe profiler perturbation without computing scores or guards."""
    metrics = ("p95_ttft_ms", "makespan_ms")
    if workload == "pressure":
        metrics += ("p95_steady_max_gap_ms",)
    comparison = {}
    for key in metrics:
        a = [t[key] for t in control_trials]
        b = [t[key] for t in diagnostic_trials]
        comparison[key] = {
            "control_trials": a, "diagnostic_trials": b,
            "control_median": median(a), "diagnostic_median": median(b),
            "diagnostic_minus_control_median": median(b) - median(a),
        }
    return comparison


def _tail_ids(raw):
    return {
        "worst_ttft": max(raw["commit_ms"], key=lambda req: (
            raw["commit_ms"][req][0] - raw["scheduled_arrival_ms"][req]
        )),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kit", required=True, type=Path)
    parser.add_argument("--control", required=True, type=Path, help="Fresh uninstrumented control results")
    parser.add_argument("--out", required=True, type=Path, help="A new diagnostic results directory")
    parser.add_argument("--mode", required=True, choices=("host", "cuda"))
    args = parser.parse_args()

    if platform.system() != "Linux":
        raise SystemExit("Run in a dedicated process on hosted Colab.")
    if _sha256(args.kit) != KIT_SHA256:
        raise SystemExit("Official kit checksum mismatch.")
    control, control_raw = _read_control(args.control)
    import torch
    import torchvision
    import transformers
    from transformers import Qwen2ForCausalLM

    versions = (torch.__version__, torchvision.__version__, transformers.__version__, torch.version.cuda)
    if versions != ("2.12.0+cu126", "0.27.0+cu126", "5.15.1", "12.6") or platform.python_version() != control["python"]:
        raise SystemExit("Use the same pinned Colab runtime as the uninstrumented control.")
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name(0).split()[-1] != "T4":
        raise SystemExit("Expected one NVIDIA T4.")
    if list(torch.cuda.get_device_capability(0)) != control["gpu_compute_capability"]:
        raise SystemExit("Compute capability differs from control.")
    environment = {
        "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
        "transformers": transformers.__version__, "target_revision": REVISION,
    }
    driver = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
    ).strip()
    release = os.environ.get("COLAB_RELEASE_TAG")
    if (
        environment != control["environment"] or environment != control_raw["environment"]
        or driver != control["nvidia_driver"] or release != control["colab_release_tag"]
    ):
        raise ValueError("Control and diagnostic environments differ.")

    args.out.mkdir()
    inputs = _prepare_inputs(args.kit, args.out)
    if _sha256(inputs) != control["artifact_sha256"]["prepared-inputs.json"]:
        raise ValueError("Prepared workload differs from the control.")
    workloads = _read_json(inputs)
    target = Qwen2ForCausalLM.from_pretrained(
        MODEL, revision=REVISION, dtype=torch.float16, attn_implementation="sdpa",
    ).to("cuda:0").eval()
    if (
        target.config._commit_hash != REVISION or target.config._attn_implementation != "sdpa"
        or any(p.device != torch.device("cuda:0") or p.dtype != torch.float16 for p in target.parameters())
        or any(module.training for module in target.modules())
    ):
        raise RuntimeError("Loaded model differs from the pinned FP16 SDPA target.")

    def event_factory():
        return torch.cuda.Event(enable_timing=True)

    device_events = event_factory if args.mode == "cuda" else None
    summaries = {}
    all_exact = True
    for workload in WORKLOADS:
        requests = workloads[workload]
        oracle = {
            req["request_id"]: greedy_tokens(target, "cuda:0", req["prompt_ids"], req["output_tokens"])
            for req in requests
        }
        replay(BaselineEngine(QwenForward(target, "cuda:0")), "burst", warmup_requests())
        control_trials = control_raw["workloads"][workload]["baseline"]["trials"]
        if len(control_trials) != TRIAL_COUNT:
            raise ValueError("Need three control trials per workload.")
        comparison_trials, diagnostic_trials, tails = [], [], []
        for index, reference in enumerate(control_trials, start=1):
            print(f"{workload} {args.mode} diagnostic {index}/{TRIAL_COUNT}", flush=True)
            comparison = trial_metrics(requests, reference, oracle, pressure=workload == "pressure")
            if comparison["exact_request_fraction"] != 1.0:
                raise ValueError("Control tokens disagree with the independent oracle.")
            torch.cuda.synchronize(0)  # Match control setup, outside the replay.
            torch.cuda.reset_peak_memory_stats(0)
            raw, summary, trace = _run_diagnostic_trial(target, requests, workload, device_events)
            raw["peak_allocated_mib"] = torch.cuda.max_memory_allocated(0) / 2**20
            metrics = trial_metrics(requests, raw, oracle, pressure=workload == "pressure")
            exact = raw["token_ids"] == reference["token_ids"] and metrics["exact_request_fraction"] == 1.0
            all_exact &= exact
            comparison_trials.append(comparison)
            diagnostic_trials.append(metrics)
            tail = {"control": _tail_ids(reference), "diagnostic": _tail_ids(raw)}
            if workload == "pressure":
                for label, entry in (("control", comparison), ("diagnostic", metrics)):
                    steady = entry["steady_stream_max_gaps_ms"]
                    tail[label]["worst_steady_gap"] = max(steady, key=steady.__getitem__)
            tails.append(tail)
            _write_json(args.out / f"{workload}-{index}-trace.json", {
                "diagnostic_only": True, "mode": args.mode, "time_unit": "ns",
                "trace": trace, "intervals": summary, "replay": raw, "exact": exact,
            })
        summaries[workload] = {
            "diagnostic_metrics": summarize_trials(diagnostic_trials),
            "control_metrics": summarize_trials(comparison_trials),
            "perturbation": _latency_comparison(comparison_trials, diagnostic_trials, workload=workload),
            "tails_by_trial": tails,
        }

    _write_json(args.out / "profile-summary.json", {
        "diagnostic_only": True, "mode": args.mode, "all_trials_exact": all_exact, "workloads": summaries,
    })
    _write_json(args.out / "profile-provenance.json", {
        "diagnostic_only": True, "mode": args.mode,
        "environment": environment, "python": platform.python_version(), "cuda_build": torch.version.cuda,
        "nvidia_driver": driver, "colab_release_tag": release,
        "torchvision": torchvision.__version__, "participant_kit_sha256": KIT_SHA256,
        "control_provenance_sha256": _sha256(args.control / "baseline-provenance.json"),
        "control_raw_sha256": _sha256(args.control / "baseline-raw.json"),
        "frozen_source_zip_sha256": FROZEN_SOURCE_ZIP,
        "frozen_source": control["source_manifest"],
        "profiler_source_sha256": {name: _sha256(ROOT / name) for name in PROFILE_SOURCES},
        "deadline_seconds": DEADLINE_SECONDS, "trials_per_workload": TRIAL_COUNT,
        "artifact_sha256": {p.name: _sha256(p) for p in sorted(args.out.glob("*.json"))},
    })
    if not all_exact:
        raise SystemExit("Diagnostic exactness failed. Evidence was retained.")
    print("DIAGNOSTIC REPLAY PASSED — inspect perturbation before interpreting timings", flush=True)


if __name__ == "__main__":
    main()

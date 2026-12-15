"""Run the reproducible public baseline in a separate pinned Colab T4 process."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext
from datetime import datetime, timezone
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import re
import signal
import subprocess
import sys
import tempfile
from typing import Literal
from zipfile import ZipFile

from benchmarks.metrics import TrialEvidence, summarize_trials, trial_metrics
from benchmarks.oracle import greedy_tokens
from benchmarks.replay import Engine, PracticeRequest, replay
from src.baseline_engine import BaselineEngine, MAX_ACTIVE_REQUESTS, PREFILL_CHUNK_SIZE
from src.qwen_forward import QwenForward


Workload = Literal["burst", "pressure"]
WORKLOADS: tuple[Workload, ...] = ("burst", "pressure")
TRIAL_COUNT = 3
DEADLINE_SECONDS = 90.0
MODEL = "Qwen/Qwen2.5-1.5B"
REVISION = "8faed761d45a263340a0528343f099c05c9a4323"
KIT_SHA256 = "261bab7ce968ddb607a2e10bc9872bcbf781c4d7aec0d8b688c313e087ac7c93"
ROOT = Path(__file__).resolve().parents[1]
RUNTIME_SOURCES = (
    "benchmarks/metrics.py", "benchmarks/oracle.py", "benchmarks/replay.py",
    "benchmarks/run_baseline.py", "src/baseline_engine.py", "src/qwen_forward.py",
)


def warmup_requests() -> list[PracticeRequest]:
    return [
        {
            "request_id": f"warmup-{token}", "arrival_ms": 0.0,
            "prompt_ids": [token] * length, "output_tokens": 3,
        }
        for token, length in ((17, 32), (21, 160))
    ]


def run_workload(
    workload: Workload,
    requests: Sequence[PracticeRequest],
    *,
    engine_factory: Callable[[], Engine],
    oracle_request: Callable[[PracticeRequest], list[int]],
    reset_peak: Callable[[], None],
    read_peak_mib: Callable[[], float],
    replay_fn: Callable = replay,
    timed_guard: Callable[[], AbstractContextManager] = nullcontext,
    progress: Callable[[str], None] = print,
) -> tuple[list[TrialEvidence], dict]:
    progress(f"{workload}: preparing isolated oracle")
    expected = {request["request_id"]: oracle_request(request) for request in requests}

    progress(f"{workload}: running official two-request warmup")
    # The warmup has two simultaneous releases, with no Pressure trigger.
    replay_fn(engine_factory(), "burst", warmup_requests(), deadline_seconds=DEADLINE_SECONDS)
    raw_trials: list[TrialEvidence] = []
    calculated = []

    for trial in range(1, TRIAL_COUNT + 1):
        progress(f"{workload}: measured trial {trial}/{TRIAL_COUNT}")
        engine = engine_factory()
        reset_peak()
        with timed_guard():
            evidence = replay_fn(engine, workload, requests, deadline_seconds=DEADLINE_SECONDS)
        raw: TrialEvidence = {**evidence, "peak_allocated_mib": read_peak_mib()}
        metrics = trial_metrics(requests, raw, expected, pressure=workload == "pressure")
        raw_trials.append(raw)
        calculated.append(metrics)
        if metrics["exact_request_fraction"] != 1.0:
            progress(f"{workload} trial {trial}: token mismatch; timings are diagnostic only")

    return raw_trials, {
        **summarize_trials(calculated),
        "trials": calculated,
        "oracle_token_ids": expected,
    }


@contextmanager
def _hard_trial_deadline():
    # Linux worker process only. SIGALRM's default action also covers a
    # forward that never returns to the replay's cooperative timeout checks.
    previous = signal.signal(signal.SIGALRM, signal.SIG_DFL)
    try:
        signal.setitimer(signal.ITIMER_REAL, DEADLINE_SECONDS)
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _check_source_manifest(root: Path) -> dict:
    path = root / "benchmark-source-manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    files = manifest["sha256"]
    if not set(RUNTIME_SOURCES) <= files.keys():
        raise ValueError("Source manifest is missing benchmark runtime files.")
    for name, digest in files.items():
        source = (root / name).resolve()
        if not source.is_relative_to(root) or _sha256(source) != digest:
            raise ValueError(f"Source checksum mismatch: {name}")
    return manifest


def _prepare_inputs(kit_zip: Path, directory: Path) -> Path:
    output = directory / "prepared-inputs.json"
    # The caller has already verified the ZIP against the pinned local kit.
    with tempfile.TemporaryDirectory(prefix="drafts-kit-") as scratch:
        with ZipFile(kit_zip) as archive:
            archive.extractall(scratch)
        converter = Path(scratch) / "drafts-on-two-clocks/benchmark/prepare_inputs.py"
        subprocess.run([sys.executable, "-B", str(converter), "--out", str(output)], check=True)
    return output


def _write_json(path: Path, payload: dict) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as output:
        json.dump(payload, output, indent=2, allow_nan=False)
        output.write("\n")


def _package_versions() -> dict[str, str]:
    # Record distribution names and versions without local paths or index URLs.
    return dict(sorted(
        (dist.metadata["Name"], dist.version)
        for dist in metadata.distributions()
        if dist.metadata["Name"]
    ))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kit", type=Path, required=True, help="Original official participant ZIP")
    parser.add_argument("--out", type=Path, required=True, help="A new results directory")
    parser.add_argument("--source-zip-sha256", required=True, help="Checksum verified before extracting")
    args = parser.parse_args()

    if platform.system() != "Linux":
        raise SystemExit("Run the benchmark in a separate Linux process on hosted Colab.")
    if not re.fullmatch(r"[a-f0-9]{64}", args.source_zip_sha256):
        raise SystemExit("Provide the verified lowercase source ZIP SHA-256.")
    source_manifest = _check_source_manifest(ROOT)
    if _sha256(args.kit) != KIT_SHA256:
        raise SystemExit("The participant ZIP does not match the verified official kit.")

    import torch
    import torchvision
    import transformers
    from transformers import Qwen2ForCausalLM

    if (
        (torch.__version__, torchvision.__version__, transformers.__version__, torch.version.cuda)
        != ("2.12.0+cu126", "0.27.0+cu126", "5.15.1", "12.6")
    ):
        raise SystemExit("Run the official dependency setup, then restart the Colab Python session.")
    if (
        torch.cuda.device_count() != 1
        or torch.cuda.get_device_name(0).split()[-1] != "T4"
        or torch.cuda.get_device_capability(0) != (7, 5)
    ):
        raise SystemExit("Expected exactly one NVIDIA T4.")

    args.out.mkdir()
    started = datetime.now(timezone.utc).isoformat()
    prepared = _prepare_inputs(args.kit, args.out)
    workloads = json.loads(prepared.read_text(encoding="utf-8"))
    target = Qwen2ForCausalLM.from_pretrained(
        MODEL, revision=REVISION, dtype=torch.float16, attn_implementation="sdpa"
    ).to("cuda:0").eval()
    if (
        target.config._commit_hash != REVISION or target.config._attn_implementation != "sdpa"
        or any(p.device != torch.device("cuda:0") or p.dtype != torch.float16 for p in target.parameters())
        or any(module.training for module in target.modules())
    ):
        raise RuntimeError("The loaded target does not match the pinned FP16 SDPA configuration.")

    environment = {
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "target_revision": REVISION,
    }
    raw_workloads = {}
    metrics_workloads = {}
    forward = QwenForward(target, "cuda:0")

    def reset_peak() -> None:
        torch.cuda.synchronize(0)
        torch.cuda.reset_peak_memory_stats(0)

    for workload in WORKLOADS:
        raw, metrics = run_workload(
            workload, workloads[workload],
            engine_factory=lambda: BaselineEngine(forward),
            oracle_request=lambda request: greedy_tokens(
                target, "cuda:0", request["prompt_ids"], request["output_tokens"]
            ),
            reset_peak=reset_peak,
            read_peak_mib=lambda: torch.cuda.max_memory_allocated(0) / 2**20,
            timed_guard=_hard_trial_deadline,
            progress=lambda message: print(message, flush=True),
        )
        raw_workloads[workload] = {"baseline": {"trials": raw}}
        metrics_workloads[workload] = {"baseline": metrics}

    raw_path = args.out / "baseline-raw.json"
    metrics_path = args.out / "baseline-metrics.json"
    _write_json(raw_path, {"environment": environment, "workloads": raw_workloads})
    _write_json(metrics_path, {"workloads": metrics_workloads})
    all_exact = all(metrics_workloads[name]["baseline"]["all_trials_exact"] for name in WORKLOADS)
    provenance = {
        "schema_version": 1,
        "status": "exact" if all_exact else "oracle_mismatch",
        "started_utc": started,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "environment": environment,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "colab_release_tag": os.environ.get("COLAB_RELEASE_TAG"),
        "packages": _package_versions(),
        "cuda_build": torch.version.cuda,
        "gpu_compute_capability": list(torch.cuda.get_device_capability(0)),
        "gpu_total_memory_mib": torch.cuda.get_device_properties(0).total_memory / 2**20,
        "nvidia_driver": subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
        ).strip(),
        "model_id": MODEL,
        "model_dtype": "float16",
        "attention": "sdpa",
        "tokenizer_revision": REVISION,
        "workload_order": list(WORKLOADS),
        "trials_per_workload": TRIAL_COUNT,
        "deadline_seconds": DEADLINE_SECONDS,
        "warmup": warmup_requests(),
        "prefill_chunk_tokens": PREFILL_CHUNK_SIZE,
        "max_active_requests": MAX_ACTIVE_REQUESTS,
        "admission_boundary": "step entry",
        "clock": "host monotonic_ns at callback entry",
        "source_zip_sha256": args.source_zip_sha256,
        "source_manifest": source_manifest,
        "participant_kit_sha256": KIT_SHA256,
        "artifact_sha256": {path.name: _sha256(path) for path in (prepared, raw_path, metrics_path)},
    }
    _write_json(args.out / "baseline-provenance.json", provenance)
    if not all_exact:
        raise SystemExit("Oracle mismatch. Raw evidence was retained. Treat latency as diagnostic only.")
    print("PUBLIC BASELINE PASSED", flush=True)


if __name__ == "__main__":
    main()

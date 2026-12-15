# Diagnostic profiling on Colab T4

Milestone 4B is a diagnostic experiment. Use one hosted T4 VM for the uninstrumented control and both profiling passes. Run the cells only after approval. Keep all run artifacts outside Git.

## Prepare the two-file overlay locally

From the repository root in PowerShell, run the following after the profiling diff has been reviewed. It packages the two new modules and prints the digest needed in cell 1. The output ZIP must be new. The existing frozen M3 source archive already contains the 13 verified baseline files and the manifest.

```powershell
@'
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

bundle = Path("../artifacts/runs/iicpc-4b-profiler.zip")
with ZipFile(bundle, "x") as archive:
    for name in ("benchmarks/profile_baseline.py", "benchmarks/profile_trace.py"):
        archive.write(name, name)
print(sha256(bundle.read_bytes()).hexdigest(), bundle)
'@ | python -B -
```

## Cell 1 · Verify uploads and pin the runtime

Select **Runtime → Change runtime type → T4 GPU** before uploading. Replace the overlay digest with the value from the preceding command. Select the original participant kit ZIP, `iicpc-m3-public-baseline.zip`, and `iicpc-4b-profiler.zip` when prompted. The cell identifies inputs by digest, so a download filename suffix is harmless.

```python
import hashlib
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile
from google.colab import files

overlay_sha = "PASTE_LOCAL_OVERLAY_SHA256"
assert len(overlay_sha) == 64 and all(c in "0123456789abcdef" for c in overlay_sha)
gpu = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True
).splitlines()
assert len(gpu) == 1 and gpu[0].strip().split()[-1] == "T4", gpu
expected = {
    "kit.zip": "261bab7ce968ddb607a2e10bc9872bcbf781c4d7aec0d8b688c313e087ac7c93",
    "baseline.zip": "5d1ed09daa491f6e5dbcbc9b8fa6fb9c88f984ec93a2a442895cdc39675a526a",
    "profile.zip": overlay_sha,
}
uploads = {
    hashlib.sha256(contents).hexdigest(): contents
    for contents in files.upload().values()
}
assert set(uploads) == set(expected.values()), "Upload exactly the three verified ZIPs."
root = Path("/content/iicpc-4b")
root.mkdir()
for name, digest in expected.items():
    (root / name).write_bytes(uploads[digest])
with ZipFile(root / "kit.zip") as archive:
    archive.extractall(root / "setup")
subprocess.run(
    [sys.executable, str(root / "setup/drafts-on-two-clocks/benchmark/setup_t4.py")],
    check=True,
)
print("OFFICIAL SETUP PASSED — restart the Python session without deleting the VM")
```

Restart the Python session. If Colab releases the VM, repeat cell 1 and start a new comparison. Keep comparisons within a single VM.

## Cell 2 · Verify the restarted runtime and unpack the two sources

```python
from pathlib import Path
from zipfile import ZipFile
import torch
import torchvision
import transformers

root = Path("/content/iicpc-4b")
versions = (torch.__version__, torchvision.__version__, transformers.__version__, torch.version.cuda)
assert versions == ("2.12.0+cu126", "0.27.0+cu126", "5.15.1", "12.6"), versions
assert torch.cuda.device_count() == 1 and torch.cuda.get_device_name(0).split()[-1] == "T4"
for target in ("control-src", "profile-src"):
    source = root / target
    source.mkdir()
    with ZipFile(root / "baseline.zip") as archive:
        archive.extractall(source)
with ZipFile(root / "profile.zip") as archive:
    assert sorted(archive.namelist()) == [
        "benchmarks/profile_baseline.py", "benchmarks/profile_trace.py"
    ]
    archive.extractall(root / "profile-src")
print("PINNED T4 AND SEPARATE SOURCE TREES VERIFIED")
```

## Cell 3 · Run the uninstrumented control

```bash
%%bash
set -euo pipefail
cd /content/iicpc-4b/control-src
python -B -m benchmarks.run_baseline \
  --kit ../kit.zip --out ../control \
  --source-zip-sha256 5d1ed09daa491f6e5dbcbc9b8fa6fb9c88f984ec93a2a442895cdc39675a526a \
  2>&1 | tee ../control.log
```

Expected `PUBLIC BASELINE PASSED`, with three fresh trials for Burst and three for Pressure. This process imports only the frozen benchmark source. Stop if runtime setup, exactness, or the 90-second replay limit fails.

## Cell 4 · Run the two diagnostic passes

```bash
%%bash
set -euo pipefail
cd /content/iicpc-4b/profile-src
for mode in host cuda; do
  python -B -m benchmarks.profile_baseline \
    --kit ../kit.zip --control ../control --mode "$mode" --out "../profile-$mode" \
    2>&1 | tee "../profile-$mode.log"
done
```

Each mode uses its own process, warms up each workload with the official pair, then runs three fresh replays per workload. The host pass records driver, scheduler, model dispatch, argmax, readback and callback timestamps. The CUDA pass adds model stream events and resolves them after replay. Expected `DIAGNOSTIC REPLAY PASSED` for each pass. The control and diagnostic processes use distinct source trees and output directories. Control timestamps and outputs remain the comparison baseline.

## Cell 5 · Verify and retrieve evidence

```python
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile
from google.colab import files

root = Path("/content/iicpc-4b")
for mode in ("host", "cuda"):
    directory = root / f"profile-{mode}"
    summary = json.loads((directory / "profile-summary.json").read_text())
    assert summary["mode"] == mode and summary["diagnostic_only"] and summary["all_trials_exact"]
    provenance = json.loads((directory / "profile-provenance.json").read_text())
    assert all(hashlib.sha256((directory / name).read_bytes()).hexdigest() == digest
               for name, digest in provenance["artifact_sha256"].items())
    assert len(list(directory.glob("*-trace.json"))) == 6
    for workload, report in summary["workloads"].items():
        print(mode, workload, report["perturbation"], report["tails_by_trial"])

bundle = root / "iicpc-4b-diagnostic-evidence.zip"
with ZipFile(bundle, "x", compression=ZIP_DEFLATED) as archive:
    for name in ("control", "profile-host", "profile-cuda"):
        for path in sorted((root / name).glob("*.json")):
            if path.name != "prepared-inputs.json":
                archive.write(path, path.relative_to(root))
    for path in sorted(root.glob("*.log")):
        archive.write(path, path.relative_to(root))
print("Evidence ZIP SHA-256", hashlib.sha256(bundle.read_bytes()).hexdigest())
files.download(str(bundle))
```

The download contains control raw data, metrics and provenance, six per-trial traces for each diagnostic mode, two profiling summaries, two profiling provenance files, and process logs. Prepared inputs, including their verified digests, remain on the VM. The evidence bundle omits prepared inputs, the participant kit, and weights. Retain the archive under `../artifacts/runs/`.

Each trace ties request release and admission to step and forward spans, model and readback timing, and callback evidence. Trace intervals use elapsed nanoseconds. Replay fields ending in `_ms` and CUDA model-event durations use milliseconds. CUDA event spans overlay host time and can include gaps between device submissions inside the model call. They do not measure summed kernel occupancy.

## Acceptance criteria

- The same pinned model, precision, SDPA path, official kit and prepared input digest are used in all three modes. Record six completed trials per mode on the same T4 VM, with fresh state and the 90-second limit enforced.
- Every diagnostic token sequence matches both the independent oracle and the uninstrumented control. Callback order and budgets are enforced by the frozen replay. Every operation has host model timing, every commit has the existing readback timed, and all CUDA-pass forwards have a device event duration.
- TTFT intervals reconcile with raw callback time for every request. Inspect the operation timeline and work breakdown for the slowest first token and widest steady-stream gap in each trial. Report admission, first prefill and inter-chunk waits, and quantify how much other requests' decode, prefill, argmax and readback contribute to the selected intervals.
- Compare host and CUDA traces with the uninstrumented control's trial spread and tail identities. If diagnostic medians move beyond the control's three-trial range or the affected tail requests change materially, flag perturbation. Use the least intrusive repeatable pass for attribution and treat changed rankings as unresolved. Archive a conclusion about the dominant intervals before selecting a mechanism.
- Keep diagnostic evidence out of performance guard calculations, comparative speedup claims and `results/practice.json`. A rejected or inconclusive diagnostic still retains evidence for completed trials.

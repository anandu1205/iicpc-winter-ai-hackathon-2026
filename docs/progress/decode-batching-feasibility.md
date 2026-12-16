# Decode batching feasibility on hosted Colab T4

Milestone 5B review checkpoint. Run only after GPU approval. This probe checks the candidate and records stage timings. Official performance comparisons are a separate experiment.

## Prepare the source snapshot

From the local repository root in PowerShell, create a new ZIP under the sibling artifacts directory. The snapshot contains only the candidate entry points, the pinned serial engine, and the probe and replay dependencies. Retain the printed SHA-256 and an exact copy of the ZIP.

```powershell
@'
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

paths = (
    "submission.py", "src/baseline_engine.py", "src/qwen_forward.py",
    "src/decode_batching.py", "src/qwen_batch_forward.py",
    "benchmarks/replay.py", "benchmarks/metrics.py", "benchmarks/oracle.py",
    "benchmarks/run_baseline.py", "benchmarks/check_decode_batching.py",
)
out = Path("../artifacts/runs/iicpc-5b-decode-feasibility.zip")
with ZipFile(out, "x", compression=ZIP_DEFLATED) as archive:
    for name in paths:
        archive.write(name, name)
print(sha256(out.read_bytes()).hexdigest(), out)
'@ | python -B -
```

## Colab cell 1 · Verify the T4 and uploads

Select one hosted T4 GPU. Paste the snapshot SHA-256 below. Upload the original participant kit and the new source ZIP. The setup uses the official kit. If the current VM already passed the official setup, the same cell can be used to verify the uploads and then use the current pinned environment by setting `install_pins = False`.

```python
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile
from google.colab import files

source_sha = "PASTE_VERIFIED_SOURCE_ZIP_SHA256"
install_pins = True
assert len(source_sha) == 64 and all(c in "0123456789abcdef" for c in source_sha)
name = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True
).splitlines()
assert len(name) == 1 and name[0].strip().split()[-1] == "T4", name

expected = {
    "kit.zip": "261bab7ce968ddb607a2e10bc9872bcbf781c4d7aec0d8b688c313e087ac7c93",
    "source.zip": source_sha,
}
uploaded = {sha256(data).hexdigest(): data for data in files.upload().values()}
assert set(uploaded) == set(expected.values()), "Upload the two verified ZIPs."
root = Path("/content/iicpc-5b")
root.mkdir()
for filename, digest in expected.items():
    (root / filename).write_bytes(uploaded[digest])
with ZipFile(root / "source.zip") as archive:
    archive.extractall(root / "source")
if install_pins:
    with ZipFile(root / "kit.zip") as archive:
        archive.extractall(root / "setup")
    setup = root / "setup/drafts-on-two-clocks/benchmark/setup_t4.py"
    subprocess.run([sys.executable, str(setup)], check=True)
    print("SETUP PASSED — restart the Python session and keep the VM")
else:
    print("UPLOADS VERIFIED — verify the current runtime in cell 2")
```

## Colab cell 2 · Check pinned versions

If setup ran, restart only the Python session. Keep the VM and its uploaded files.

```python
from pathlib import Path
import torch
import torchvision
import transformers

root = Path("/content/iicpc-5b")
assert (root / "source/benchmarks/check_decode_batching.py").is_file()
versions = (torch.__version__, torchvision.__version__, transformers.__version__, torch.version.cuda)
assert versions == ("2.12.0+cu126", "0.27.0+cu126", "5.15.1", "12.6"), versions
assert torch.cuda.device_count() == 1 and torch.cuda.get_device_name(0).split()[-1] == "T4"
print("PINNED T4 ENVIRONMENT PASSED", versions)
```

## Colab cell 3 · Run the targeted probe

```bash
%%bash
set -euo pipefail
cd /content/iicpc-5b/source
python -B -m benchmarks.check_decode_batching --out ../feasibility 2>&1 | tee ../feasibility.log
```

The direct checks run equal-length groups of two and four before masked groups. They compare greedy tokens at every decode step, verify retained KV values and distinct storage, and include histories up to the legal 830-token pre-decode boundary. Next, short synthetic Burst and Pressure replays check the production adapter, serial ablation, and separately instrumented candidate against the isolated oracle. The traces exercise irregular releases, more than eight requests, mixed budgets and cache lengths, and delayed Pressure arrivals. The CPU tests cover forced ties, EOS continuation, and exact callback order.

The recorded stages are packing, model forward, argmax, host readback, and each surviving row's cache compaction. Host stage durations and device event spans can overlap. Report them separately. Each batched callback records elapsed time from batch start and from host readiness. The replay records every request's scheduled arrivals and commit timestamps, including its serial steps. These measurements are diagnostic and should never populate the submission results or guard calculations.

Expected completion marker `DECODE BATCHING T4 FEASIBILITY PASSED`. Require every tested greedy token and count to match, valid masks and positions, independent compact caches, and at least one observed batch per replay. Compare wall time including packing, readback, and compaction before deciding whether to proceed to official-protocol benchmarks. The probe stops at the first token mismatch and writes a mismatch JSON with the token prefix, failing inputs, and logits as float32 bit patterns. A mismatch or timeout requires inspection before any performance claims. The probe retains completed artifacts and the log.

## Colab cell 4 · Retrieve evidence

```python
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile
from google.colab import files

root = Path("/content/iicpc-5b")
out = root / "iicpc-5b-feasibility-evidence.zip"
with ZipFile(out, "x", compression=ZIP_DEFLATED) as archive:
    for path in sorted((root / "feasibility").glob("*.json")):
        archive.write(path, path.relative_to(root))
    archive.write(root / "feasibility.log", "feasibility.log")
with ZipFile(out) as archive:
    assert archive.testzip() is None
print("Evidence SHA-256:", sha256(out.read_bytes()).hexdigest())
files.download(str(out))
```

Evidence includes four direct geometry checks, two replay records with stage timings and token IDs, provenance with source hashes, and the run log when the probe completes. Keep it outside Git. A successful feasibility run still needs independent stress coverage and three fresh trials per variant and workload in the uninstrumented comparison.

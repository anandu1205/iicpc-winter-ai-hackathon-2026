# Milestone 5D stress and public comparison

Use a hosted Colab T4 after GPU execution is approved. Run stress and the timed comparison in separate processes on the same VM. The comparison source ZIP is `iicpc-5d-stress-and-public.zip` in the sibling `artifacts/runs/`. It contains 14 source and test files plus a source manifest. It reuses the byte-identical 5C candidate and the frozen baseline runtime.

## Cell 1 · Verify and unpack the two inputs

Select one hosted T4 GPU without paid compute. Upload the original participant kit ZIP and the 5D source ZIP. If the official setup has already passed on this VM and the Python session has been restarted, set `install_pins` to `False`. Keep the VM for both runs.

```python
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile
from google.colab import files

install_pins = True
gpu = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True
).splitlines()
assert len(gpu) == 1 and gpu[0].strip().split()[-1] == "T4", gpu
expected = {
    "kit.zip": "261bab7ce968ddb607a2e10bc9872bcbf781c4d7aec0d8b688c313e087ac7c93",
    "source.zip": "8e06c12bc90f2a75b6282e6621c996b182fd774557d456488e1ef566ffb85635",
}
uploads = files.upload()
by_digest = {sha256(value).hexdigest(): value for value in uploads.values()}
assert len(uploads) == 2 and set(by_digest) == set(expected.values())
root = Path("/content/iicpc-5d")
root.mkdir()
for name, checksum in expected.items():
    (root / name).write_bytes(by_digest[checksum])
    print("SHA-256 verified:", name)
with ZipFile(root / "source.zip") as archive:
    assert archive.testzip() is None
    archive.extractall(root / "source")

if install_pins:
    with ZipFile(root / "kit.zip") as archive:
        archive.extractall(root / "setup")
    subprocess.run(
        [sys.executable, str(root / "setup/drafts-on-two-clocks/benchmark/setup_t4.py")],
        check=True,
    )
    print("OFFICIAL SETUP PASSED — restart the Python session and keep the VM")
```

## Cell 2 · Verify the restarted runtime

```python
from pathlib import Path
import torch
import torchvision
import transformers

root = Path("/content/iicpc-5d")
assert (root / "source/benchmark-source-manifest.json").is_file()
versions = (torch.__version__, torchvision.__version__, transformers.__version__, torch.version.cuda)
assert versions == ("2.12.0+cu126", "0.27.0+cu126", "5.15.1", "12.6"), versions
assert torch.cuda.device_count() == 1 and torch.cuda.get_device_name(0).split()[-1] == "T4"
assert torch.cuda.get_device_capability(0) == (7, 5)
print("PINNED T4 ENVIRONMENT PASSED", versions)
```

## Cell 3 · Run stress validation

```bash
%%bash
set -euo pipefail
cd /content/iicpc-5d/source
python -B -m benchmarks.compare_public --mode stress \
  --kit ../kit.zip --snapshot ../source.zip --out ../stress \
  2>&1 | tee ../stress.log
```

Expect `STRESS_EXACT`, five exact cases in `stress/stress-summary.json`, actual padding rejection in the two-request case, and at least one real decoded batch in each 24-request case. Cases cover legal prompt and output endpoints, an isolated maximum cache, a minimum-size Pressure trace, simultaneous and irregular arrivals through 5,000 ms, repeated and near-matching prefixes, and queue pressure beyond eight active requests. Each case compares the optimized and serial ablation token streams against the isolated oracle with a fresh engine. The stress-only observer records batch sizes and padding rejections, separate from the timed comparison. If stress fails or times out, keep the VM, report the failure, and retrieve evidence before deciding whether to proceed.

## Cell 4 · Run the complete uninstrumented comparison

Run after approving the stress results. The command checks the stress completion status before using the same T4.

```bash
%%bash
set -euo pipefail
cd /content/iicpc-5d/source
python -B -c 'import json; assert json.load(open("../stress/completion.json"))["status"] == "stress_exact"'
python -B -m benchmarks.compare_public --mode public \
  --kit ../kit.zip --snapshot ../source.zip --out ../public \
  2>&1 | tee ../public.log
```

The runner uses the official tokenizer and fixtures from the verified kit. It computes independent oracle sequences outside the timed replay. Each workload and variant gets the specified two-request warmup and three fresh measured replays. The exact order is Burst then Pressure, with baseline, optimized, and ablation in that order. The frozen baseline is instantiated directly. The optimized and serial ablation use the normal judge adapter. The runner synchronizes and resets peak allocations before each replay, stamps synchronous callbacks on the host, and records peak allocation after replay. It performs oracle comparison, metric calculation, and file writes outside the replay boundary. Host callback timings are local practice measurements. The judge uses worker IPC timestamps.

Expect six warmup receipts and 18 raw trial records, plus `practice.json` and `comparison.json` after an exact run. The comparison uses medians of three trials, nearest-rank p95, and the official public-practice interpretations of the 125% makespan guards and Pressure p95 TTFT guard. It marks guard failure explicitly. A completed guard failure preserves the full comparison and raw evidence. Baseline and ablation provide a check on serial run-to-run variation in the fixed order.

## Cell 5 · Preserve evidence even after a failed run

The process writes a durable `*.started.json` before arming the hard deadline. After a replay returns, it atomically publishes `*.raw.json` and then `*.metrics.json`. A hard process termination can leave a start marker without a raw result, while previously completed results remain on disk. A normal mismatch retains the raw result and first-divergence record. The runner does not combine partial attempts into a final comparison. Use a new output directory for any later authorized retry.

Run this retrieval cell after success, failure, or timeout. The prepared public inputs stay on the VM. Their digest is recorded in `input-integrity.json`.

```python
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile
from google.colab import files

root = Path("/content/iicpc-5d")
bundle = root / "iicpc-5d-benchmark-evidence.zip"
with ZipFile(bundle, "x", compression=ZIP_DEFLATED) as archive:
    for folder in ("stress", "public"):
        for path in sorted((root / folder).glob("*.json")):
            if path.name != "prepared-inputs.json":
                archive.write(path, path.relative_to(root))
    for path in sorted(root.glob("*.log")):
        archive.write(path, path.name)
with ZipFile(bundle) as archive:
    assert archive.testzip() is None
print("Evidence SHA-256:", sha256(bundle.read_bytes()).hexdigest())
files.download(str(bundle))
```

## Independent fresh-T4 reproduction

Milestone 5E proposes one independent repeat after GPU approval. Allocate a new hosted T4 VM and rerun the upload, source manifest and kit verification, and official pin checks. Use the exact 14-file source ZIP and kit digests in Cell 1. An allocation reset can clear verified files. If that occurs, repeat the upload and verify the pinned packages from a fresh Python subprocess after official setup. The benchmark itself runs in a fresh process.

Run the five stress cases first. Then, on that new VM, run the complete 18-trial public comparison in a separate process using the existing variant order, warmup, hard deadline, and independent oracle. Preserve the first session's bundles and download the repeat as `iicpc-5e-fresh-t4-evidence.zip` by using that filename in Cell 5. Retain the new provenance, raw trials, oracles, metrics, stress coverage, and logs. Record the new allocation and the runtime image, driver and package versions. Never pool trials from separate sessions into one median.

Review the repeat against these criteria.

- Verify the same source, kit, prepared inputs, target revision, FP16 SDPA path, and package pins. Record any infrastructure differences with the repeat.
- Require five exact stress cases across both variants, actual padding rejection in the designated case, and batching in both 24-request cases.
- Require all 18 public trials to be token-exact with fresh state and all three public guards to pass. Recompute primary and guard metrics from raw callback records and compare optimized with both serial variants.
- Apply the previously agreed engineering target of at least 20% lower median primary latency on one public workload, with no regression on the other, against that session's frozen baseline. Compare the distributions of three trials and peak allocations across sessions. A substantial serial-control discrepancy, missed target, or correctness failure belongs in review before release.

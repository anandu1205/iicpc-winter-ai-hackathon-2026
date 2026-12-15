# Baseline freeze record

## Source and evidence

M1 base commit `90b0874ea79dbfd3521317e8bff4fc82a25f25c4`. The M2 archive contains the nine files used by the T4 integration checks. The M3 archive contains the 13 files used for the public baseline. All recorded source hashes match the archive members and working-tree files byte-for-byte. The source ZIPs remain in the sibling `artifacts/runs/` directory. The downloaded results ZIP was verified in the parent Downloads directory. Keep the official kit, source ZIPs, raw outputs, and prepared inputs outside Git.

| Local archive | SHA-256 |
| --- | --- |
| `iicpc-m2-t4-validation.zip` | `6d3072523b3302df43a72efa10f1e4384f61bbe6d24844d0e558380f25abcafc` |
| `iicpc-m3-public-baseline.zip` | `5d1ed09daa491f6e5dbcbc9b8fa6fb9c88f984ec93a2a442895cdc39675a526a` |
| `public-baseline-20261211T061507Z.zip` | `29d28dcfeea031f66d1829ac298a394b970fb05071734526f11c11f86737c96b` |
| Original official participant kit ZIP | `261bab7ce968ddb607a2e10bc9872bcbf781c4d7aec0d8b688c313e087ac7c93` |

| Measured source path | SHA-256 |
| --- | --- |
| `submission.py` | `5a756c527681dcbc5eb2b9d4d7c3b566c4e76617acd8a1e6287b47692786e50a` |
| `src/baseline_engine.py` | `c434b0963fbcd0eb7838a1c9c42120b12cce52bba74491fe225d24ccefe5a091` |
| `src/qwen_forward.py` | `afa1488c23c5c8c4b00dae5c26f751eaf4d0dde5a67dc02e310503165f2851ee` |
| `benchmarks/replay.py` | `899da2626076902f7ed2bed58cca10241a90f2021983f998a4b6df882746e2c2` |
| `benchmarks/oracle.py` | `13135e982e7e26d0dabef76fd71ec6099eb85b30a06a59e053a59e536c510438` |
| `benchmarks/metrics.py` | `381141c92957f0553ecee8311bfe1c986117c9626a742bd2c52d297a0fd6617c` |
| `benchmarks/run_baseline.py` | `f6a2b3960d620fc2d27a9d814e6eedfce52202e2126371cab3119666fffccf43` |
| `tests/test_scheduler.py` | `0da6e8a100598ef72b332b9f795d1d31874a86de0bbcb05e93d60953c65db081` |
| `tests/test_replay.py` | `bb80e35d54f7929d21237474e7a1f6bdf0a1308195248dcb3f9fb1384ac2f0ba` |
| `tests/test_qwen_contract.py` | `beae85dc5e1df6c9587dc5892101316bc091f5bb726ab470f08e63196534ac34` |
| `tests/test_qwen_t4.py` | `94f33ddd722af8cf2eb5953b8600dbce289dfa256595fbac279ce5f11cbc8c3b` |
| `tests/test_metrics.py` | `bc700899333162a20abd92c3e134f482a56e75f9fbdd4109b19a2a1984c7634e` |
| `tests/test_run_baseline.py` | `c1fe99f4781499b86c9090e68cf7159acb34b94d5e0aae5235e87bad1fd65709` |

The results archive contains `baseline.log`, `baseline-provenance.json`, and the files below. The checksums in the provenance were independently verified.

| Evidence member | SHA-256 |
| --- | --- |
| `prepared-inputs.json` | `ea026d4ba29da159beeea26b19eca70e92e01fba326f3819cf36811033354f25` |
| `baseline-raw.json` | `cfbe8a84357fc797dfa5fb0d1af8a04e2c8237be544838f92aeff72d803f2daa` |
| `baseline-metrics.json` | `027c17f3bf33216f1b53cce96145b4ecac7f77654e047aeb62eb5dcd12f12500` |

## Runtime and protocol

- December 11, 2026, 11:41:27–11:43:38 IST for the complete run. The provenance records the original UTC timestamps and full package inventory.
- Hosted Colab, one Tesla T4 with compute capability 7.5 and 14,912.6875 MiB total CUDA memory. Driver `580.82.07`, CUDA build `12.6`, and runtime image `release-colab-external-images_20261209-060051_RC00`.
- Python `3.13.18`, PyTorch `2.12.0+cu126`, TorchVision `0.27.0+cu126`, Transformers `5.15.1`, and Linux `6.6.159+-x86_64` with glibc 2.39.
- Qwen/Qwen2.5-1.5B and its tokenizer at `8faed761d45a263340a0528343f099c05c9a4323`, FP16 evaluation mode with SDPA.
- The independent oracle runs before timing. Each workload warms up with the two specified time-zero requests, then runs three measured trials with fresh engine and KV state. Peak memory is reset before each timed replay. The practice driver uses a host monotonic timestamp at callback entry and enforces a 90-second limit. The judge records commits on receipt from its worker.

## Verified measurements

Median across three trials per workload. Pressure takes the nearest-rank p95 of the four steady streams' individual maximum gaps. Exact counts are across all three trials.

| Workload | Exact requests | Tokens | p95 TTFT (ms) | p95 steady worst gap (ms) | Makespan (ms) | Tokens/s | Peak allocated (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Burst | 36/36 | 864 | 7,794.709 | — | 11,612.907 | 24.800 | 3,071.021 |
| Pressure | 36/36 | 960 | 12,087.560 | 410.495 | 13,502.730 | 23.699 | 3,080.755 |

The audit independently recomputed the metrics and checked every raw token sequence, release timestamp, and callback chronology. The longest measured makespan was 13.521 s. The T4 integration run passed cache and position progression `0 → 128 → 129 → 130 → 131`, interleaved and fresh-engine token agreement, and continuation through a test-controlled EOS. CPU validation passed 29 tests on Python 3.13.2, with the T4-only class skipped.

## Proposed diagnostic replay

The goal is to explain the slowest first-token waits and widest steady-stream gaps before choosing a mechanism. The last 128-token Burst request and last 768-token Pressure request were the slowest first-token cases in all three archived trials. Those observations identify which timelines to inspect first.

| Measurement | Boundaries and interpretation |
| --- | --- |
| Release delivery | Scheduled release to the driver handing the request to `step`. Report separately since a release can become due during a previous step. |
| Admission delay | Driver handoff to active-slot admission. Track queue length, active count, and the step that freed any slot. Report scheduled release to admission as the combined view. |
| Prefill waiting | Admission to the first prefill dispatch, plus the gaps from a chunk's host return to dispatch of that request's next chunk. Record chunk size, cursor, step, outstanding prefill requests, and work that ran in each gap. |
| Model execution | Record host dispatch and return for input preparation and each forward, with a prefill/decode label. In a separate diagnostic pass, bracket forwards with CUDA events on the work stream and read them after replay. Host forward time includes dispatch and can end while GPU work is pending. Device event time is a second view of that work. |
| Serial decode overhead | For each step, record number of decoders, each forward's start and return, selected-token readback start and end, callback entry, and prefill dispatch. Attribute delay to earlier decoders in that step and to prefill between steps. Track host gaps between decode calls and existing scalar readback separately from forward device time. |

1. Add a separate diagnostic entry point in a later approved change. Build a fake-clock test with known arrival, slot wait, two prefill chunks, and two serial decoders. Assert event order and exact interval totals. Keep the replay's normal token validation and check diagnostic outputs against the same independent oracle.
2. In a later approved Colab run, run both public workloads with the pinned environment and fresh state. First collect host event timestamps and counters in memory, then write diagnostic JSON after replay. Repeat a small diagnostic pass with CUDA events. Use request IDs for offline correlation only and retain cohort labels in the driver. Record the snapshot, environment, mode, and event counts with the output.
3. For each tail request, account for TTFT with non-overlapping host intervals for delivery, admission, waiting, prefill dispatch to host return, and final token selection and callback. For each worst steady-stream gap, identify which dispatches and waits fall on the critical path. Overlay GPU forward time on these host intervals. GPU activity and existing host readback waits can overlap, so they must not be added to the host totals.
4. Compare the diagnostic timelines across repeated fresh runs and against an uninstrumented control for perturbation. A change in tail ordering or a materially different latency profile limits what the trace can explain. Report the observed dominant intervals, variation across runs, and evidence for one proposed mechanism.

### Timing isolation

Keep the measured runner and judge adapter free of profiler hooks, additional diagnostic clocks, CUDA events, profiling synchronization, and per-token diagnostic output. Use a separate entry point and process with distinct artifact names and directories. Use the existing host-ready scalar readback within the engine; defer diagnostic event collection to after replay. Diagnostic times never enter `results/practice.json`, guard checks, or comparative latency claims. Future measured comparisons should use an uninstrumented run with the official warmup, three fresh trials, and oracle computation outside timing.

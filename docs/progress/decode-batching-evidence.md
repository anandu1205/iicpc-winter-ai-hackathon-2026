# Decode batching evidence

**December 15, 2026 · Verified on hosted Colab T4**

The tested policy used FIFO admission at step entry, eight active requests at most, serial 128-token prefill, no more than four consecutive decoders per batch, and a 1.5× padded attention-position bound. The ablation used the frozen serial engine. The Milestone 5D benchmark snapshot preserves every member of the tested 5C source ZIP byte-for-byte.

| Artifact or source | SHA-256 |
| --- | --- |
| `iicpc-5c-feasibility-evidence.zip` | `243c622d91b4b8dbf4c0d4bf91412473d79a7fe3c2af6ae347e1fccf883700f0` |
| `iicpc-5c-t4-feasibility.zip` | `2a6bb8508b8946bfe5a1260bc19699a4787863b4e3ec6b118f898f74ce2f4ab0` |
| `submission.py` | `e87bd5ca2a1b830bb0caf0279e1a6f94be919f64bb9e1efbd38c393c8d5f08ca` |
| `src/baseline_engine.py` | `c434b0963fbcd0eb7838a1c9c42120b12cce52bba74491fe225d24ccefe5a091` |
| `src/qwen_forward.py` | `afa1488c23c5c8c4b00dae5c26f751eaf4d0dde5a67dc02e310503165f2851ee` |
| `src/decode_batching.py` | `a1e8fb010ce21204de9971c2ffbebb33eac2d6f948e588c5759e8929aba5137a` |
| `src/qwen_batch_forward.py` | `f8442eacefd8560096753668de1de030a5d4c2592e425facab8cfb2cf4488559` |
| `benchmarks/check_decode_batching.py` | `8a1fdcb9d3916b14230828d08094ef0cdbad726801ec79902007e7d1c95d3be6` |

The evidence ZIP is in Downloads. The source ZIP is in the workspace's sibling `artifacts/runs/`. The archive CRCs and every result hash matched. Runtime provenance records one Tesla T4, driver `580.82.07`, Python `3.13.18`, PyTorch `2.12.0+cu126`, TorchVision `0.27.0+cu126`, Transformers `5.15.1`, CUDA build `12.6`, and Colab image `release-colab-external-images_20261211-060043_RC00`. Qwen/Qwen2.5-1.5B used revision `8faed761d45a263340a0528343f099c05c9a4323` in FP16 evaluation mode with SDPA.

The T4 probe passed 19 decode rounds and 66 greedy decisions across equal-two, equal-four, masked heterogeneous, and near-limit gates. The near-limit rows advanced from 830 to 831 cached tokens. The probe verified preserved KV contents and independent compact cache storage. The offline audit verified the recorded positions, valid mask suffixes, batch size and padding ratio, and every batched callback against its request and raw replay trace.

The serial ablation, optimized adapter, and separately observed adapter each produced the same 83 Burst and 85 Pressure tokens. The probe checked every stream against the independent oracle during execution. The succeeded-run archive records the three matching streams and the exact completion status, with individual oracle streams recorded only for mismatches. Burst batched 53 of 71 decode tokens across 18 calls. Pressure batched 66 of 75 across 23 calls. Both exercised batch sizes two, three, and four.

| Stage median, host ms | Burst | Pressure |
| --- | ---: | ---: |
| Packing per batch | 6.924 | 5.396 |
| Model forward per batch | 40.720 | 30.873 |
| Argmax per batch | 0.062 | 0.061 |
| Readback per batch | 1.665 | 1.696 |
| Compaction per surviving row | 3.244 | 2.158 |
| Batch start to callback per batched request | 50.320 | 38.276 |

The p95 host-ready-to-callback interval was 0.086 ms for Burst and 0.083 ms for Pressure. The diagnostic traces establish that model forwards were the largest measured batch stage and that cache handling is a material cost. They do not establish a speedup on the full public workloads. The next gate is the separate [stress and public benchmark procedure](decode-batching-benchmark.md).

## Milestone 5D T4 stress and public benchmark

The stress and public runs completed on December 16, 2026, on one hosted Colab Tesla T4. The run used Python `3.13.18`, driver `580.82.07`, Colab image `release-colab-external-images_20261214-060208_RC00`, CUDA `12.6`, PyTorch `2.12.0+cu126`, TorchVision `0.27.0+cu126`, and Transformers `5.15.1`. Both processes loaded the same pinned Qwen revision in FP16 evaluation mode with SDPA.

| Artifact | SHA-256 |
| --- | --- |
| `iicpc-5d-stress-and-public.zip` | `8e06c12bc90f2a75b6282e6621c996b182fd774557d456488e1ef566ffb85635` |
| `iicpc-5d-stress-evidence.zip` | `c6edd6776fd580dc966242796407aa3d09a349b59abc322ce86cff6e80e338c4` |
| `iicpc-5d-public-benchmark-evidence.zip` | `4f3c8154f37866cf686eff398bef19c9d323469efe92f5cd0c0f65ff83104ae5` |
| Official kit ZIP | `261bab7ce968ddb607a2e10bc9872bcbf781c4d7aec0d8b688c313e087ac7c93` |
| Prepared public inputs | `ea026d4ba29da159beeea26b19eca70e92e01fba326f3819cf36811033354f25` |

The snapshot is in the sibling `artifacts/runs/` directory. Both result ZIPs are in Downloads. Archive CRCs, all 14 snapshot files, and the 43 stress and 73 public provenance-recorded hashes verified. The prepared public inputs were omitted from the downloaded ZIP. Their recorded digest matches the byte-identical inputs retained from December 11. The raw replay records, oracles, checkpoints, metrics, logs, and provenance are in the result archives.

The source manifest inside the 5D snapshot records every file hash. All ten 5C files match byte-for-byte. The four added files have these hashes.

| Added source or test | SHA-256 |
| --- | --- |
| `benchmarks/compare_public.py` | `d9d897e5399f208f0764f05e49d1ee09bef1765a2809066c9138446e840cc95d` |
| `benchmarks/stress_decode.py` | `8e4c5b195d8c1329663dddd35bda9b5de2ae5d3a0115e24f73bafc422c27850f` |
| `tests/test_decode_batching.py` | `5c178dae4c0f790c0c9f0ff4258e78e72a9998656fc47ad1cdb3e3d03d903b95` |
| `tests/test_compare_public.py` | `22f54a2c4ecb8caa141a3bfa0926ac864ad850c3ba3230f880e2d8b896ef9f50` |

All 13 baseline manifest files match their Git blobs at `82b807014f36a79d15d1b98c11190b0f12f807c8`. Twelve also match the current checkout. The candidate's `submission.py` selects bounded batching for optimized runs and the frozen serial engine for ablation.

### Stress results

All ten replays matched the independent oracle, covering 112 request executions and 1,582 tokens. The audit verified output budgets, per-request callback chronology, and Pressure release offsets against the first fourth-token callback. The latest observed callback was 17.810 s from replay start. Earlier 5C checks verified cache storage isolation directly. The stress replays exercised that behavior with repeated and nearly matching prompts.

| Case | Exact requests per variant | Tokens per variant | Optimized decode coverage |
| --- | ---: | ---: | --- |
| Padding rejection | 2 | 40 | 7 padding rejections, serial decode |
| Burst queue | 24 | 402 | 200 tokens in batches of 2–4 |
| Pressure queue | 24 | 236 | 163 tokens in batches of 2–4 |
| Minimum Pressure | 5 | 49 | 42 tokens in batches of 2–4 |
| Maximum-cache singleton | 1 | 64 | 768-token prompt, serial decode |

### Public comparison

All 18 trials matched the independent oracle. The audit rechecked 216 request executions and 5,472 tokens, official warmup records, the 90-second limit, and medians recomputed from the raw data. Timings use three fresh, uninstrumented replays per variant and workload.

| Workload | Variant | p95 TTFT (s) | p95 worst steady-stream gap (ms) | Makespan (s) | Tokens/s | Peak allocation (MiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Burst | Frozen baseline | 8.156 | — | 12.283 | 23.45 | 3,071.02 |
| Burst | Optimized | 4.563 | — | 7.482 | 38.49 | 3,223.09 |
| Burst | Serial ablation | 9.037 | — | 12.558 | 22.93 | 3,071.02 |
| Pressure | Frozen baseline | 13.068 | 423.940 | 14.583 | 21.94 | 3,080.75 |
| Pressure | Optimized | 6.241 | 196.389 | 7.488 | 42.74 | 3,233.96 |
| Pressure | Serial ablation | 12.992 | 413.582 | 14.507 | 22.06 | 3,080.75 |

| Comparison | Against frozen baseline | Against serial ablation |
| --- | ---: | ---: |
| Burst p95 TTFT reduction and speedup | 44.1% · 1.79× | 49.5% · 1.98× |
| Pressure p95 worst gap reduction and speedup | 53.7% · 2.16× | 52.5% · 2.11× |
| Burst throughput increase | 64.2% | 67.8% |
| Pressure throughput increase | 94.7% | 93.7% |
| Burst makespan reduction | 39.1% | 40.4% |
| Pressure makespan reduction | 48.7% | 48.4% |

Optimized peak allocation increased by 152.07 MiB on Burst and 153.20 MiB on Pressure, about 5% on both. The earlier stage traces show the added K/V packing and compaction work. They do not attribute the entire memory increase to one operation.

| Guard | Optimized median (s) | 125% ceiling (s) |
| --- | ---: | ---: |
| Burst makespan | 7.482 | 15.353 |
| Pressure makespan | 7.488 | 18.229 |
| Pressure p95 TTFT | 6.241 | 16.334 |

Using the organizer's latency formula with the frozen baseline, the public Burst estimate is 17.88/20 and the public Pressure estimate is 20.00/20. Under the official four-trace weighting, an equivalent single scored trace would contribute 4.47/5 and 5.00/5, respectively. Hidden traces and judge IPC timings determine official points.

### Interpretation and limits

Every optimized trial beat every serial trial on its workload's primary metric. The two serial controls differed by 10.8% on Burst median TTFT. Report the frozen-baseline gain as the primary estimate and retain the ablation result as a control. One T4 session and fixed variant order leave cross-session performance and runtime variation open. The tested stress cases and public oracle agreement do not establish hidden-trace correctness or organizer reference timing parity.

The [mechanism decision](../decisions/bounded-decode-batching.md) records approval and the [runbook](decode-batching-benchmark.md#independent-fresh-t4-reproduction) defines the repeat.

## Milestone M6 independent T4 reproduction

The December 25, 2026 fresh T4 session repeated all ten stress replays and 18 public trials using the same source snapshot, kit, prepared inputs, pinned FP16 SDPA target, and package versions as December 16. All 112 stress and 216 public request executions matched the same saved oracles. Every stress batch count and padding rejection matched. All three public guards passed in both sessions. The driver remained `580.82.07`; the hosted image changed from `release-colab-external-images_20261214-060208_RC00` to `release-colab-external-images_20261217-060052_RC01`.

| Evidence | SHA-256 |
| --- | --- |
| `iicpc-5e-fresh-t4-evidence.zip` | `f8beaadf2c58791f20392fa1c38ed1b9a20f49ea0900be721aa8ccdaa2ea1dd6` |
| December 25 raw results packaged as `results/practice.json` | `24055b758baa223e13e5b6d4816ec79a0bb5ee5f0c99a62fac37221315129d13` |

The evidence audit checked the archive CRCs, 116 recorded artifact hashes and the 14-file source manifest. The December 16 and December 25 archives are retained separately outside Git. The packaged practice file is the unmodified December 25 18-trial record.

| December 25 workload | Variant | p95 TTFT (s) | p95 worst gap (ms) | Makespan (s) | Tokens/s | Peak allocated (MiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Burst | Frozen baseline | 8.014 | — | 11.219 | 25.67 | 3,071.02 |
| Burst | Optimized | 3.988 | — | 6.566 | 43.86 | 3,223.09 |
| Burst | Serial ablation | 7.989 | — | 11.189 | 25.74 | 3,071.02 |
| Pressure | Frozen baseline | 11.783 | 360.666 | 13.119 | 24.39 | 3,080.75 |
| Pressure | Optimized | 5.906 | 180.614 | 6.920 | 46.24 | 3,233.96 |
| Pressure | Serial ablation | 11.706 | 404.486 | 13.061 | 24.50 | 3,080.75 |

Burst p95 TTFT improved 44.1% on December 16 and 50.2% on December 25 against each session's frozen baseline. Pressure p95 worst gap improved 53.7% and 49.9%. Optimized throughput rose across sessions from 38.49 to 43.86 tokens/s for Burst and from 42.74 to 46.24 tokens/s for Pressure. Peak allocations matched across sessions. The fresh T4 guard ceilings were 14.024 s for Burst makespan, 16.399 s for Pressure makespan, and 14.729 s for Pressure p95 TTFT.

Two hosted sessions with the same fixed variant order support reproducibility on these public and stress traces. FP16 batch-shape sensitivity on hidden inputs and the judge's IPC timing remain open. The measured behavior and limits are engineering evidence for the team's separately authored report.

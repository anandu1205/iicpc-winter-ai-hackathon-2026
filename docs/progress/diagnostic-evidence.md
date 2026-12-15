# Milestone 4B diagnostic evidence

**December 15, 2026 · Verified on hosted Colab T4**

The control used baseline commit `82b807014f36a79d15d1b98c11190b0f12f807c8`. The separate host and CUDA diagnostic processes used the frozen runtime plus the verified profiler overlay. The control and the two diagnostics each ran the official warmup and three fresh trials per workload.

| Artifact | SHA-256 |
| --- | --- |
| `iicpc-4b-diagnostic-evidence.zip` | `6b3874dcc2bcf4d3a048987858f56bdf122930441df9a6e892d6489deee19f14` |
| `iicpc-4b-profiler.zip` | `1b181e609ec1ce671848b6c0bc3f03324a34f892775bb5634ad73da97e9b0ff9` |
| `iicpc-m3-public-baseline.zip` | `5d1ed09daa491f6e5dbcbc9b8fa6fb9c88f984ec93a2a442895cdc39675a526a` |
| Official participant kit ZIP | `261bab7ce968ddb607a2e10bc9872bcbf781c4d7aec0d8b688c313e087ac7c93` |
| Prepared public inputs | `ea026d4ba29da159beeea26b19eca70e92e01fba326f3819cf36811033354f25` |
| Control raw JSON | `0b241e0b3c816993d21b05d388fd0fa2d444a1da4bd2df8a5e4f38c709fa0c3c` |
| `benchmarks/profile_baseline.py` | `3c5c3d65af6b0aba5a32e922cec594f6bcdc195b437a60cc99623eb1d0313b56` |
| `benchmarks/profile_trace.py` | `e5fb847e98f9cfdabed93d1c9ab10c8fbcf6c23b9b8180d100750310f8fe2594` |

The evidence ZIP is stored in Downloads and the two source ZIPs are in the workspace's sibling `artifacts/runs/`. The evidence includes control raw data, metrics and provenance, 12 per-trial traces, both profiles' summaries and provenance, and all process logs. The prepared inputs were omitted from the downloaded ZIP. Their digest matches the byte-identical inputs retained in the December 11 public baseline archive. The participant kit, model weights, and full results archives stay outside Git. See the [Colab runbook](diagnostic-profiling.md) for the exact procedure.

The control began at 11:45 IST on December 15 and completed at 11:48 IST. All modes used one Tesla T4 with compute capability 7.5, driver `580.82.07`, CUDA build `12.6`, and Colab image `release-colab-external-images_20261211-060043_RC00`. Python `3.13.18`, PyTorch `2.12.0+cu126`, TorchVision `0.27.0+cu126`, and Transformers `5.15.1` were recorded. The target and tokenizer were pinned to Qwen/Qwen2.5-1.5B revision `8faed761d45a263340a0528343f099c05c9a4323`, with FP16 evaluation and SDPA for the target.

## Exactness and timing

The read-only audit verified the archive checksum and internal hashes, checked the source manifests, and recomputed raw token exactness, callback metrics, and interval summaries. All **18 trials, 216 request executions, and 5,472 tokens** matched the independent oracle. All 144 diagnostic request timelines reconciled. The audit checked 3,996 operations, 492 prefill-wait intervals, and 24 per-stream maximum gaps. The longest makespan was 15.562 s.

Medians across three trials per mode, in milliseconds.

| Workload and metric | Control | Host diagnostic | CUDA diagnostic |
| --- | ---: | ---: | ---: |
| Burst p95 TTFT | 8,111.974 | 9,585.013 | 8,985.903 |
| Burst makespan | 12,411.468 | 13,214.137 | 13,058.788 |
| Pressure p95 worst steady-stream gap | 482.549 | 394.000 | 463.758 |
| Pressure p95 TTFT | 12,837.825 | 13,205.941 | 13,640.149 |
| Pressure makespan | 14,442.861 | 14,847.859 | 15,164.030 |

Both diagnostic modes shifted several medians beyond the control's observed three-trial range. The same Burst and Pressure requests remained the TTFT tails in all modes. The worst-gap steady stream often changed. The processes ran sequentially on the same VM, so the comparison cannot separate instrumentation overhead from run-to-run variation. Use the control for performance comparisons.

## Measured bottlenecks and follow-up

- The last 128-token Burst request waited 7.30–8.79 s for admission, 87–91% of its time to first token. Other requests' decode forwards occupied 83–85% of that admission wait. Its own prefill forward took 39–65 ms.
- Other requests' decode forwards occupied 62–76% of the worst Pressure gaps in the six diagnostic trials. Prefill forwards accounted for 13–19% and scalar readback for 2.5–3.9%. The model-level traces do not identify which GPU kernels or memory effects account for the forward costs.
- The same last 768-token Pressure request incurred 10.12–11.52 s of admission delay and 0.80–1.09 s of inter-chunk waiting. Pressure TTFT remains a primary guard while evaluating changes.
- Bounded one-token decode batching is the approved direction for architecture review. Cache exactness, end-to-end speedup including packing, and behavior on legal non-public stress inputs are still unverified. Keep the frozen serial baseline as the ablation and use the uninstrumented path for controlled measurements.

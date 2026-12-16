# Project status

**December 16, 2026 · Milestone 5E mechanism acceptance review**

Drafts on Two Clocks is the approved track. The frozen target-only baseline is at `82b807014f36a79d15d1b98c11190b0f12f807c8`. The latest committed milestone on local and tracking `main` is the [M4B diagnostic evidence](docs/progress/diagnostic-evidence.md).

| Milestone | Verified result |
| --- | --- |
| M1–M4A · Baseline | Scheduler, replay, pinned Qwen target, and isolated oracle verified. Three direct T4 tests passed. All 72 requests and 1,824 tokens matched the oracle across six public baseline trials. See the [freeze record](docs/progress/baseline-freeze.md). |
| M4B · Diagnostics | The T4 control, host diagnostics, and CUDA diagnostics passed all 18 trials. Absent an independent causal measurement, the traces identify time spent in serial decode as the largest observed contributor to the two latency tails. |
| M5A–5C · Feasibility | The bounded candidate passed 19 direct T4 decode rounds and both targeted replays, including heterogeneous masks and the 831-token cache boundary. |
| M5D · Validation | All ten stress replays and all 18 public trials were oracle-exact. All three public guards passed. Against the frozen baseline, Burst p95 TTFT fell 44.1% and Pressure p95 worst steady-stream gap fell 53.7%. Peak allocation increased about 5% on each workload. See the [evidence record](docs/progress/decode-batching-evidence.md). |
| M5E · Acceptance | Bounded decode batching is approved for `optimized` with serial `ablation`. The [decision](docs/decisions/bounded-decode-batching.md) and proposed commit are ready for review. The local CPU suite passed 48 tests, with the GPU-only class skipped. |

The [fresh-T4 reproduction](docs/progress/decode-batching-benchmark.md#independent-fresh-t4-reproduction) awaits execution approval. Hidden-trace exactness, organizer reference timing parity, and the public release process remain open. The official cutoff time and submission channel still need confirmation from the event announcement. Final results packaging and the team's personally authored submission report remain separate release work.

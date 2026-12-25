# Project status

**M7 submission packaging review**

Drafts on Two Clocks is the approved track. The frozen target-only baseline is at `82b807014f36a79d15d1b98c11190b0f12f807c8`. Milestone 5E is committed and pushed at `710cf764068c25aa098f94a47e440a3d041d5753`.

| Milestone | Verified result |
| --- | --- |
| M1–M4A · Baseline | Scheduler, replay, pinned Qwen target, and isolated oracle verified. Three direct T4 tests passed. All 72 requests and 1,824 tokens matched the oracle across six public baseline trials. See the [freeze record](docs/progress/baseline-freeze.md). |
| M4B · Diagnostics | The T4 control, host diagnostics, and CUDA diagnostics passed all 18 trials. Absent an independent causal measurement, the traces identify time spent in serial decode as the largest observed contributor to the two latency tails. |
| M5A–5C · Feasibility | The bounded candidate passed 19 direct T4 decode rounds and both targeted replays, including heterogeneous masks and the 831-token cache boundary. |
| M5D · Validation | All ten stress replays and all 18 public trials were oracle-exact. All three public guards passed. Against the frozen baseline, Burst p95 TTFT fell 44.1% and Pressure p95 worst steady-stream gap fell 53.7%. Peak allocation increased about 5% on each workload. See the [evidence record](docs/progress/decode-batching-evidence.md). |
| M5E · Acceptance | Bounded decode batching is approved for `optimized` with serial `ablation`. The [decision](docs/decisions/bounded-decode-batching.md) and implementation are committed on `main`. The local CPU suite passed 48 tests, with the GPU-only class skipped. |
| M6 · Independent reproduction | The December 25 T4 repeated all ten stress replays and 18 public trials exactly. All three guards passed across both sessions and peak allocations matched. See the [cross-session evidence](docs/progress/decode-batching-evidence.md#milestone-m6-independent-t4-reproduction). |
| M7 · Packaging review | The requirements file, verified December 25 practice output, source manifest, and checkout reproduction command are prepared for review. |

Remaining release work includes the team's personally authored report, live technical check preparation, public release approval, and delivery of the public URL and full commit SHA. Confirm the official cutoff and submission channel from the event announcement. Hidden-trace exactness and organizer timing parity remain open.

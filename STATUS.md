# Project status

**December 15, 2026 · Milestone 4A baseline freeze review**

Drafts on Two Clocks is the approved track. The tested target-only baseline is ready for commit review.

| Milestone | Verified evidence |
| --- | --- |
| M1 · Scheduler and replay | Committed at `90b0874`. Covers FIFO admission, decode-before-prefill, request-owned cache state, and immediate callbacks. |
| M2 · Pinned Qwen target and independent oracle | Three real Colab T4 integration checks passed. Nine source files match the tested snapshot. |
| M3 · Public baseline | Six T4 trials passed. All 72 request executions and 1,824 emitted tokens matched the independent oracle. Thirteen source files match the measured snapshot. |
| M4A · Freeze review | The local CPU suite passed all 29 tests with the T4-only class skipped. Baseline docs and the proposed commit are ready for approval. |

The median Burst p95 time to first token (TTFT) was **7.795 s**. The median Pressure p95 worst steady-stream gap was **410.495 ms**, with **12.088 s** p95 TTFT. These are public practice results. The organizer's hidden traces and reference timing remain unverified. See the [baseline freeze record](docs/progress/baseline-freeze.md) for full metrics, hashes, and the diagnostic plan.

Open items are the provisional step-entry admission boundary, repeatable Colab T4 access, and the optimized mechanism, ablation, and submission workflow. Both adapter variants currently execute the baseline. The official cutoff time and submission channel still need confirmation from the event announcement.

After freeze approval, the proposed next step is a separate diagnostic replay to measure where admission, prefill, and serial decode consume time before selecting an optimization.

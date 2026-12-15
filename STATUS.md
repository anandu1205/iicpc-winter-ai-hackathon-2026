# Project status

**December 15, 2026 · Milestone 4B evidence and Milestone 5A architecture review**

Drafts on Two Clocks is the approved track. The frozen target-only baseline is on private `main` at `82b807014f36a79d15d1b98c11190b0f12f807c8`.

| Milestone | Verified evidence |
| --- | --- |
| M1 · Scheduler and replay | Committed at `90b0874`. FIFO admission, decode-before-prefill, request-owned cache, and immediate callbacks. |
| M2 · Pinned Qwen and independent oracle | Three hosted T4 integration checks passed. Nine source files match the tested snapshot. |
| M3 · Public baseline | All 72 requests and 1,824 tokens matched the oracle across six T4 trials. Thirteen source files match the measured snapshot. |
| M4A · Baseline freeze | The approved 12-file baseline is committed and synchronized with private `main`. See the [freeze record](docs/progress/baseline-freeze.md). |
| M4B · Diagnostics | CPU suite passed 34 tests, with the GPU-only class skipped locally. On hosted T4, the control and both diagnostic modes passed all 18 trials. All 216 requests and 5,472 tokens matched the oracle. The [evidence record](docs/progress/diagnostic-evidence.md) is ready for commit review. |
| M5A · Decode batching | Bounded one-token decode batching is the approved direction for architecture review. The concrete design and targeted T4 feasibility plan are pending approval. |

The December 15 uninstrumented control measured **8.112 s** Burst p95 TTFT and **482.549 ms** Pressure p95 worst steady-stream gap. Serial decode forwards dominated the traced Burst admission wait and Pressure token gaps. Diagnostic timings are kept separate from control timings.

Both submitted-adapter variant names currently execute the frozen serial baseline. Step-entry admission is provisional. Hidden exactness, reference timing parity, and the public release process remain open. The event announcement still needs to confirm the cutoff time and submission channel.

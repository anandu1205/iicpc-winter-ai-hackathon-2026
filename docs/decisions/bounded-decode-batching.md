# Accept bounded decode batching

**Status · Accepted on December 16, 2026**

The project owner approved the mechanism after reviewing the T4 stress and public benchmark evidence. The judge adapter uses bounded decode batching for `optimized` and the frozen serial engine for `ablation`.

Group consecutive ready decoders in FIFO admission order, with one token per request and at most four requests per forward. Apply the 1.5× padded attention-position bound and run singleton groups serially. Keep the eight-active-request cap, provisional step-entry admission, and 128-token prefill. Each request owns compact KV storage. Emit each selected token synchronously when it is host-ready and honor the full output budget through EOS.

Serial decode was the dominant observed contributor to the two latency tails. On one hosted T4, the accepted mechanism reduced Burst p95 TTFT by 44.1% and Pressure p95 worst steady-stream gap by 53.7% against the frozen baseline. All 18 public trials and ten stress replays were exact. All three public guards passed. Peak allocation increased by 152–153 MiB across the two public workloads. Retain the controlled serial ablation to measure the effect of removing batching. [Evidence and calculations](../progress/decode-batching-evidence.md#milestone-5d-t4-stress-and-public-benchmark)

The recommendation depends on public practice workloads and the tested stress cases. The December 25 fresh-T4 repeat reproduced exact tokens, guard compliance, and gains on both workloads. The owner approved the repeat and retained the mechanism and ablation. FP16 batch-shape sensitivity on hidden inputs and judge timing remain open. [Cross-session evidence](../progress/decode-batching-evidence.md#milestone-m6-independent-t4-reproduction)

# IICPC Winter AI Hackathon 2026

Our objective is to maximize our chances of winning or reaching the finals through correctness, strong evaluation scores, performance, reliability, innovation, and technical depth.

## Workspace

The official competition materials are in ../resources/. Treat them as read-only references. Engineering instructions and approval requirements are in AGENTS.md.

| Directory | Purpose |
| --- | --- |
| src/ | Solution code |
| tests/ | Correctness and regression checks, with reusable inputs in fixtures/ |
| benchmarks/ | Benchmark runners, baselines, and configurations |
| experiments/ | Experiment configurations, run records, and results summaries |
| docs/decisions/ | Technical decisions and approvals |
| docs/research/ | Research notes, references, and external credits |
| docs/progress/ | Progress updates and milestone records |
| scripts/ | Reusable project and packaging commands |
| submission/ | Packaging instructions, report sources, and validation checklist |

Store raw benchmark and experiment output in ../artifacts/runs/. Store packaged submission candidates in ../artifacts/submissions/.

## Baseline status

Drafts on Two Clocks is the approved track. The target-only baseline passed the synthetic canary, three real-target integration checks, and all six public practice trials. See [STATUS.md](STATUS.md) for the checkpoint and the [baseline freeze record](docs/progress/baseline-freeze.md) for measurements, checksums, and the profiling plan.

The baseline uses FIFO admission for up to eight active requests, decodes one token per already-decoding request, then runs one 128-token prefill chunk for the oldest request in prefill. A slot freed during a step is filled at the next step. This is a provisional interpretation of the organizer's reference, isolated in `BaselineEngine._admit_at_step_entry` and covered by a scheduler test.

The working-tree judge entry point in `submission.py` uses the accepted bounded decode batching mechanism for `optimized` and the frozen serial engine for `ablation`. The targeted T4 checks, five stress cases, and 18 public trials were oracle-exact. Against the frozen baseline, the optimized adapter reduced Burst p95 time to first token by 44.1% and Pressure p95 worst steady-stream gap by 53.7%, with all public guards passing. See the [engineering decision](docs/decisions/bounded-decode-batching.md) and [measured evidence](docs/progress/decode-batching-evidence.md). The independent practice oracle calls Qwen directly with explicit positions and its own generation loop. Public exactness establishes agreement with that oracle on the tested traces. The organizer's hidden traces and reference timing remain unverified.

## Diagnostic profiling

The December 15 hosted T4 diagnostics verified token exactness across the control, host, and CUDA runs. See the [evidence record](docs/progress/diagnostic-evidence.md) for the verified baseline, profiler perturbation, and bottleneck findings. The [Colab runbook](docs/progress/diagnostic-profiling.md) reproduces the experiment in separate processes. Diagnostic timings stay outside competition comparisons.


## Local correctness checks

Run from the repository root.

```text
python -B -m unittest discover -s tests -v
```

The CPU suite uses scripted forwards and a fake clock. It reads the synthetic canary and public workload fixture from the extracted official kit in the sibling resources directory. For a checkout without that sibling, set `IICPC_DRAFTS_KIT` to the extracted `drafts-on-two-clocks` directory.

The untimed T4 integration checks use `run_t4_checks(model)` in `tests/test_qwen_t4.py`. Supply the pinned Qwen2.5-1.5B base model in FP16, in evaluation mode, with SDPA on one hosted Colab T4. The checks cover actual rotary positions and cache lengths, exact tokens against the isolated oracle, request and replay isolation, and continuation after a test-controlled EOS.

## Reproduce the archived public baseline

On a hosted Colab T4, run the official kit setup script and restart the Python session. Verify the original kit and snapshot archive against the [recorded checksums](docs/progress/baseline-freeze.md#source-and-evidence). Unpack the M3 source snapshot separately from the official kit. Run from the extracted source root, using the original participant ZIP and a results directory that does not exist yet.

```bash
python -B -m benchmarks.run_baseline \
  --kit "/path/to/original-participant-kit.zip" \
  --out "/path/to/new-baseline-results-directory" \
  --source-zip-sha256 5d1ed09daa491f6e5dbcbc9b8fa6fb9c88f984ec93a2a442895cdc39675a526a
```

The runner prepares inputs and oracle outputs before timing. It warms up each workload, then measures three fresh replays with callback timestamps and peak allocated GPU memory. Keep the raw JSON, metric summary, provenance, and log with the source checksum outside the Git working tree. The [all-variant runbook](docs/progress/decode-batching-benchmark.md) reproduces the stress and public comparison from the verified snapshot. Follow its [fresh-T4 procedure](docs/progress/decode-batching-benchmark.md#independent-fresh-t4-reproduction) for an independent session.

## Reproduce the submission practice results

Use one hosted Colab NVIDIA T4 with the official participant kit setup and pinned packages. The adapter adds no Python dependencies. From the submitted checkout, point to the original kit ZIP and a new evidence directory outside that checkout.

```bash
python -B scripts/reproduce_practice.py --kit /content/participant-kit.zip --evidence-dir /content/iicpc-public-reproduction
```

The command checks the committed benchmark source manifest, runs the validated three-variant comparison, and writes `results/practice.json` after all 18 replays are exact. The evidence directory retains the source snapshot, raw trials, oracles, guard results, and provenance. The checked-in practice result comes from December 25. A local rerun produces new timings. See the [cross-session evidence](docs/progress/decode-batching-evidence.md#milestone-m6-independent-t4-reproduction) for the measured results.

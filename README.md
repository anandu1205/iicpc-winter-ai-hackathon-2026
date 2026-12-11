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

## Current status

Workspace setup is complete. Drafts on Two Clocks is the approved track. The current milestone covers the CPU scheduler and public replay contract.

## CPU scheduler and replay checks

From the repository root, run:

```text
python -B -m unittest discover -s tests -v
```

The tests use the standard library, scripted forwards, and a fake clock. The canary test reads the original `adapter-canary.json` from the extracted official kit in the sibling resources directory. For a checkout without that sibling, set `IICPC_DRAFTS_KIT` to the extracted `drafts-on-two-clocks` directory.

The baseline fills open slots once at step entry. A slot freed during a step is available on the next step. This is a provisional interpretation of the organizer's reference, isolated in `BaselineEngine._admit_at_step_entry` and its scheduler test.

The replay returns raw token IDs, scheduled arrival times, and commit times. Preserve this evidence alongside the exact code revision, kit checksum, model revision, runtime versions, GPU, and workload when real trials begin. The fake-clock tests are contract checks. They supply no GPU timings or evidence of parity with the organizer's reference.

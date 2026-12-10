# Agent coordination workflow

The current Codex chat is the Orchestrator. It assigns scoped work, records decisions, checks the evidence, and brings decisions back to the user. The six specialist definitions live in `.codex/agents/`. They inherit the Orchestrator's model and existing permissions.

## Roles

| Role | Responsibility | Reasoning effort | Write scope |
| --- | --- | --- | --- |
| researcher | Verify requirements and compare evidence | High | Read-only |
| architect | Compare designs and recommend one for approval | High | Read-only |
| implementer | Deliver the approved patch and smoke checks | Medium | Explicitly allowlisted source files |
| tester | Verify acceptance criteria and regressions independently | Medium | Tests and fixtures only when authorized |
| optimizer | Measure a baseline and test an approved optimization | High | Explicitly allowlisted experiment or source files |
| reviewer | Review the specified diff and evidence independently | High | Read-only |

Read-only role instructions are behavioral constraints. OS-enforced read-only access requires an appropriately sandboxed session. A command or filesystem approval does not substitute for the user's approval of a project decision.

## Coordination

1. Confirm the task and applicable policy. Obtain the user's approval before track selection, major architecture or technology decisions, major feature additions or removals, expenditures, strategy changes, deployment, or submission. Block autonomous competition implementation until the selected track's AI policy is verified and the user has authorized the work. Treat ambiguous rules as unresolved and raise them with the user.
2. The Orchestrator issues one brief per independent task. It is the only role that delegates. Specialists do not spawn, fork, or delegate. Run at most three specialists at once, for four slots including the Orchestrator. The project config sets the child-thread cap and a V1-only depth limit of one. The Orchestrator applies the same no-recursion rule even when the backend ignores the depth setting.
3. Name the repository or worktree, base revision, and file ownership before assigning work. Independent parallel tasks that write files must have separate Git worktrees. Confirm filesystem permission before creating or using those worktrees for writes. Use the actual read-only resource path in each brief, since `../resources/` resolves relative to the original checkout.
4. Sequence dependent work. After design approval, implement the change, verify correctness, measure approved optimizations, and review the exact candidate revision. Assign independent checks or reviews in parallel only when their inputs are stable and their write scopes are isolated.
5. Collect each result, inspect the actual diff and evidence, and record unresolved items in the appropriate project log. Integrate only approved changes. Seek the user's approval before advancing to the next project phase.

## Task brief

- **Objective** — One outcome and the question the agent must answer.
- **Scope** — Role, checkout or worktree, base revision, allowed operations, and work that is out of scope.
- **Permitted files** — Exact writable paths or globs. Use `none` for read-only tasks. Specify the applicable read-only reference paths.
- **Constraints** — Competition rules, tool and network boundaries, applicable approvals, overlapping tasks, and stopping conditions.
- **Acceptance criteria** — Observable checks for completion.
- **Required evidence** — Source citations or diff references, exact commands, outputs or log paths, and any required reproducibility details.

## Agent result

- **Status** — Complete, partial, or blocked, with checkout and revision.
- **Findings** — Evidence-backed conclusions and the acceptance criteria met.
- **Changes** — Files changed and why, or `none`.
- **Commands** — Commands actually run and relevant exit status, or `none`.
- **Test results** — Passes, failures and unrun checks, with output or artifact locations. Label unmeasured outcomes explicitly.
- **Risks** — Limitations, unknowns, regressions, and any permission or policy issues.
- **Recommended next actions** — Follow-up work, decisions or approvals needed, and who should act.

For benchmarks, include the baseline and candidate revisions, environment and hardware, workload, repeat count, aggregation method, raw measurements or their locations, and correctness results. Keep raw run artifacts in the designated artifact location.

## Competition safeguards

- Keep official materials read-only and outside the Git working tree. Do not redistribute them without verified permission and explicit authorization.
- Do not draft or rewrite documents whose official rules require personal authorship.
- Record AI assistance and reused code, and disclose or attribute them as the selected track requires.
- Never modify or patch an official evaluator to manipulate results. Leave the official harness intact.
- Never invent tests, measurements, benchmark results, or claims of performance. Mark incomplete and unverified checks.
- Keep sandbox, approvals, and human decision authority in force for delegated work.

## Verified operating mode

Use the current Codex chat as the Orchestrator and delegate through native subagents with explicit specialist role briefs. This is the primary operating mode for the hackathon. Keep the six TOML definitions for a future session opened on the Git checkout. Named custom-agent discovery and runtime application of custom reasoning settings remain unverified in the current desktop session. Treat the role table's reasoning levels as preferences unless the active session confirms the settings.

The Orchestrator may run at most three specialists concurrently, for four active slots including itself. Specialists do not delegate. Use the same task brief, result format, human approvals, and competition safeguards regardless of how a role is assigned.

## Delegation smoke test

Two generic native subagents ran independent, read-only tasks using explicit briefs. Both were observed running at the same time. They returned separate results to the Orchestrator and completed normally. Peak observed concurrency was two specialists plus the Orchestrator. No recursive delegation occurred.

- The researcher read only `README.md` and identified the project directories, official materials in `../resources/`, raw runs in `../artifacts/runs/`, and packaged submissions in `../artifacts/submissions/`.
- The reviewer read only `.gitignore` and `.gitattributes`. The reviewer confirmed common local and generated-file ignore rules and LF normalization for text.
- The before-and-after comparison matched across 59 files. Git HEAD, working-tree status, and the worktree list were unchanged.

## Reviewer findings

- Keep any trackable `.env.example` files placeholder-only. Ignore rules match filenames and do not detect secret values.
- The generated-output ignore patterns `/artifacts/`, `/build/`, `/dist/`, `/coverage/`, and `/outputs/` apply only at the repository root. Use the designated external artifact directories for generated output. A same-named nested directory may be eligible for tracking.

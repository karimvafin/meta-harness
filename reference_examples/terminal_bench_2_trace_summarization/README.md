# Terminal-Bench 2 — trace summarization

Terminal-Bench 2 reference experiment for Meta-Harness. The default search uses Harbor on the full 89-task TB2 dataset, with two trials per task on Vultr Qwen 3.8 Flash Next Free.

To run the paper's optimized harness, use the [artifact repository](https://github.com/stanford-iris-lab/meta-harness-tbench2-artifact).
This directory contains the search loop for generating and evaluating new harnesses.

Each candidate must name an evaluated `base_system` from this run. The loop records it in `evolution_summary.jsonl` and writes `parent_comparison.json` in the candidate job directory. For each changed task pass rate, the file links one parent and candidate pair of `agent/trajectory_compressed.json` files. Paths are relative to this directory. The proposer reviews the latest evaluated batch before choosing its next change.

## Trace summarization

After baseline and candidate validation, each readable trial gets a fresh read-only
Codex session. Workers inspect the original trajectory and return Markdown to
the harness. The proposer reads all latest-batch summaries and the summaries on
both sides of changed pairs before checking specific steps in full traces.
Smoke tests and optional final evaluation skip summarization.

Run a small experiment after following SETUP.md. The four summarizer flags below
show their defaults and are independent of the solver and proposer.

```bash
uv run python meta_harness.py --run-name summaries-small --iterations 1 \
  --n-tasks 2 --trials 1 --summarizer-model gpt-6.2-sol \
  --summarizer-effort high --summarizer-concurrency 4 --summarizer-timeout 900
```

- Each job's `trace_summaries.jsonl` lists all trials, rewards, availability and
  job-relative summary paths. Missing or malformed trajectories are marked unavailable.
- Each trial stores `agent/trajectory_summary.md` and `agent/trajectory_summary.meta.json`.
  The latter records cache inputs, session location, token usage and elapsed seconds.
  Each attempt has separate logs under `logs/<run>/summarizers/<job>/<trial>/`.
- A Codex cybersecurity content flag marks that trial's summary unavailable.
  The harness caches this outcome, skips retries, and keeps the trial in scoring
  and pair selection. The proposer skips the flagged trace.
- Other failed or incomplete responses get one retry. Persistent failures stop evolution
  after scores are saved. Resume with the same run name and validation settings,
  without `--fresh`. Cached summaries are reused while the trace, outcome, prompt,
  model, effort and report contents match. Changing summarizer settings that affect
  the report regenerates summaries for historical parents too.
- With 89 tasks and two trials, budget for up to 356 initial baseline sessions
  and 178 per new candidate before retries. Compare proposer usage separately
  from summarizer usage when evaluating the experiment.

Run the provider-free simulation with `uv run python -m unittest tests.test_summarization`.

## Quick Start

Install:

```bash
cd reference_examples/terminal_bench_2_trace_summarization
uv sync
```

Read setup details first:

```bash
sed -n '1,200p' SETUP.md
```

Start with a single-task check:

```bash
HARBOR_ENVIRONMENT=docker uv run bash scripts/run_eval.sh \
  agents.baseline_kira:AgentHarness full 1 1 -i extract-elf
```

`run_eval.sh` first verifies that the exact imported object exists, is a class, and subclasses Harbor's `Terminus2`.
For subsequent commands, set `HARBOR_ENVIRONMENT=docker` in the project `.env`
or export it in your shell. To use Modal for a single run:

```bash
HARBOR_ENVIRONMENT=modal uv run bash scripts/run_eval.sh \
  agents.baseline_kira:AgentHarness full 1 1 -i extract-elf
```

When trying a new idea, validate it on the cheaper 30-task `hard` subset before paying for a full default search:

```bash
uv run bash scripts/run_eval.sh agents.baseline_kira:AgentHarness hard 1 4
```

Run one search iteration with the default full-dataset configuration:

```bash
uv run python meta_harness.py --iterations 1
```

Pass `--n-tasks 20` for a 20-task run. The optional `--full-eval` repeats the winner five times per task on the selected set.

## Repro And Troubleshooting

- The default solver requires `VULTR_INFERENCE_API_KEY`. Runloop also requires `RUNLOOP_API_KEY`.
- The Modal path requires `modal token new` or `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET`.
- Each Harbor run allows four simultaneous requests to the free Vultr model, spaces request starts at least 2.1 seconds apart, and pauses new requests when Vultr sends `Retry-After`.
- To run the paper's Opus 4.6 configuration, set `HARBOR_MODEL=anthropic/claude-opus-4-6` and `ANTHROPIC_API_KEY`. Use a new `--run-name` when switching solvers.
- The recommended bring-up order is `extract-elf`, then `hard`, then the full default run.

## Key Files

- `.claude/skills/meta-harness-terminal-bench-2/SKILL.md`: proposer prior used by `meta_harness.py`.
- `agents/`: baseline agents and the write target for generated candidates.
- `prompt-templates/terminus-kira.txt`: prompt template used by `baseline_kira.py`.

## Runtime And Cost

The paper's 89×2 search run with Opus 4.6, a high-tier API key, and concurrency 50 took about 4–6 hours and cost roughly $500 per iteration.

The Harbor wall-clock timeout defaults to 8 hours. Override it for both the Python and shell layers with `HARBOR_TIMEOUT_SECONDS`.

## Provider-Free Tests

Run the agent import-path checks independently:

```bash
uv run python -m unittest -v tests.test_meta_harness.AgentClassValidationTests
```

Run the timeout wiring checks independently:

```bash
uv run python -m unittest -v tests.test_meta_harness.TimeoutWiringTests
```

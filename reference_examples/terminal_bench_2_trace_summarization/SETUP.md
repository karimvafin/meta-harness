# Terminal-Bench 2 Setup

This directory contains the Terminal-Bench 2 reference experiment from the paper.
For local evaluation on an Ubuntu VPS, use Harbor's `docker` backend.

## Requirements

- Codex CLI on `PATH` for the proposer. Authenticate with `codex login` or set `CODEX_API_KEY`.
- `VULTR_INFERENCE_API_KEY` for the default solver model.
- For local Docker, a running Docker Engine with the Compose v2 and Buildx plugins, accessible to the experiment account.
- The `terminal-bench` package installed from this directory's `pyproject.toml`.
- Python 3.12.

Install:

```bash
cd reference_examples/terminal_bench_2_trace_summarization
uv sync
```

## Environment Variables

The repo root ships `.env.example`, but the shell wrappers in `scripts/` source `.env` from this directory. In practice:

- Put the same `.env` file in this directory, or
- Export the needed variables in your shell before running the scripts.

Set `HARBOR_ENVIRONMENT=docker` in this directory's `.env` or export it in your
shell. An explicitly exported backend takes precedence. The solver still uses
its configured inference API.

The default solver is `vultr/qwen3.8-flash-next:free`. Set `HARBOR_MODEL` in this directory's `.env` or export it in your shell. The exported model takes precedence. Both the standalone evaluator and the evolution loop use this setting.

The free model defaults to four concurrent trials. Within each Harbor invocation, up to four inference requests can be in flight, request starts are spaced at least 2.1 seconds apart, and a Vultr `Retry-After` pauses new requests. This pacing also applies to retries. Use separate times for Terminal-Bench and text classification when they use the same Vultr subscription.

For the Opus 4.6 paper configuration, set `ANTHROPIC_API_KEY` and run:

```bash
HARBOR_MODEL=anthropic/claude-opus-4-6 uv run python meta_harness.py --iterations 1 --run-name opus
```

The Opus configuration defaults to 50 concurrent trials. Use a new run name whenever you switch solvers.

## Task Set

- Dataset ID in the paper code: `terminal-bench@2.0`
- `meta_harness.py` defaults to the full TB2 dataset: 89 tasks, 2 search trials each
- `--n-tasks N` uses the first N tasks in dataset order for baselines, candidate scoring, and the optional final evaluation
- `--full-eval` adds an optional five-trial winner pass on that same task set
- The paper submission metadata targeted `laude-institute/terminal-bench-2` commit `69671fbaac6d67a7ef0dfec016cc38a64ef7a77c`

## Smoke Check

```bash
HARBOR_ENVIRONMENT=docker uv run bash scripts/run_eval.sh \
  agents.baseline_kira:AgentHarness full 1 1 -i extract-elf
```

Modal:

```bash
HARBOR_ENVIRONMENT=modal uv run bash scripts/run_eval.sh \
  agents.baseline_kira:AgentHarness full 1 1 -i extract-elf
```

## Recommended Bring-Up Order

For new harness ideas, do not start with the default 89x2 search loop.

1. Smoke-test a candidate on `extract-elf`.
2. Run the cheaper 30-task `hard` subset while the idea is still unstable.
3. Move to `uv run python meta_harness.py --iterations 1` once the idea looks promising.

Hard-subset example:

```bash
HARBOR_ENVIRONMENT=docker uv run bash scripts/run_eval.sh agents.baseline_kira:AgentHarness hard 1 4
```

The shell wrappers use `timeout` when available and fall back to `gtimeout` if GNU coreutils is installed on macOS. If neither command is present, the Harbor run still works but has no shell-level wall-clock timeout. `HARBOR_TIMEOUT_SECONDS` controls both the Python and shell layers and defaults to 28800 seconds (8 hours).

Use `--task-timeout 900` or `--task-timeout 1800` with `meta_harness.py` to
give each validation attempt 15 or 30 minutes. The budget covers environment
startup, agent setup and execution, and verification. Harbor records a timed-out
attempt as failed, cleans up, and continues with the remaining tasks. Cleanup
can extend past the deadline. The whole-job timeout still applies.

```bash
uv run --locked python meta_harness.py --iterations 1 --task-timeout 1800 --run-name validation-30m
```

For standalone evaluation with `scripts/run_eval.sh`, set
`HARBOR_TASK_TIMEOUT_SECONDS=1800` for the same per-attempt budget. Use a new
run name when changing the evolution timeout so cached baselines and candidates
use the same budget.

For one evolution iteration on 20 tasks, with one attempt per task:

```bash
HARBOR_ENVIRONMENT=docker uv run --locked python meta_harness.py \
  --iterations 1 --n-tasks 20 --trials 1 --concurrent 1 --task-timeout 900 \
  --skip-smoke --run-name tb2-20
```

This skips the separate `extract-elf` smoke check. Use a new run name when
changing the task count.

Provider-free checks, runnable independently:

```bash
uv run python -m unittest -v tests.test_meta_harness.AgentClassValidationTests
uv run python -m unittest -v tests.test_meta_harness.TimeoutWiringTests
```

## Sandbox Backend

`HARBOR_ENVIRONMENT` accepts `docker`, `modal`, or `runloop`. The runner
defaults to `runloop` when the variable is unset. Select a backend explicitly
for new runs.

- `docker` builds or pulls images and runs task containers on the VPS. Start at one concurrent trial and scale based on CPU, RAM, and disk usage.
- `modal` runs tasks remotely. Run `modal token new` or provide `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET`.
- `runloop` runs tasks remotely and uses `RUNLOOP_API_KEY`. Runloop is [winding down its service](https://docs.runloop.ai/docs/transitions/overview).

## Version Note

The direct TB2 example dependencies are pinned in `pyproject.toml`:

- `harbor[modal,runloop]==0.18.0`
- `litellm==1.84.10`
- `python-dotenv==1.2.2`
- `tenacity==9.1.4`
- `terminal-bench==0.2.18` from `harbor-framework/terminal-bench-1` commit `1a6ffa9674b571da0ed040c470cb40c4d85f9b9b`

## Ubuntu VPS

Connect to the VPS as root with `ssh harness_evolution_vps`. On the VPS,
download the installer from the published commit on `my_branch` and run it.
Replace the placeholder with the full commit SHA.

```bash
sha=PASTE_PUBLISHED_COMMIT_SHA_HERE
cd /root
curl -fsSL "https://raw.githubusercontent.com/karimvafin/meta-harness/$sha/scripts/setup-vps.sh" -o setup-vps.sh &&
    bash setup-vps.sh "$sha"
```

To verify a rerun, run `bash /root/setup-vps.sh "$sha"` again in the same shell.
Use the same SHA on a replacement Ubuntu VPS. Setup uses `~/meta-harness` in
the `meta-harness` account and syncs the Terminal-Bench 2 environment from
`uv.lock`. Setup installs Docker Engine, Compose v2, and Buildx as needed and
adds the experiment account to the `docker` group. This group grants
[root-equivalent access](https://docs.docker.com/engine/install/linux-postinstall/#manage-docker-as-a-non-root-user).

After setup passes, log in as root on the VPS and switch to the experiment
account:

```bash
su - meta-harness
export PATH="$HOME/.local/bin:$PATH"
codex login --device-auth
cd ~/meta-harness/reference_examples/terminal_bench_2_trace_summarization
```

Configure `VULTR_INFERENCE_API_KEY` and `HARBOR_ENVIRONMENT=docker` in this
directory's `.env` with mode `0600`. Open a tmux session and run the one-task
smoke check before launching an experiment:

```bash
tmux new -s meta-harness -c "$PWD"
uv run --locked bash scripts/run_eval.sh agents.baseline_kira:AgentHarness full 1 1 -i extract-elf
uv run --locked python meta_harness.py --iterations 1 --concurrent 1
```

"""One fresh, read-only Codex session per validation trajectory."""

import hashlib
import json
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

import claude_wrapper

TEMPLATE = Path(__file__).parent / "prompt-templates/trace-summary.txt"
SUMMARY = "trajectory_summary.md"
INDEX = "trace_summaries.jsonl"
HEARTBEAT_SECONDS = 30
FLAG_MESSAGE = "this content was flagged for possible cybersecurity risk"


def add_arguments(parser):
    parser.add_argument("--summarizer-model", default="gpt-6.2-sol")
    parser.add_argument("--summarizer-effort", default="high")
    parser.add_argument("--summarizer-concurrency", type=int, default=4)
    parser.add_argument("--summarizer-timeout", type=int, default=900, metavar="SECONDS")


def atomic_write(path, text):
    f = NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8")
    try:
        with f:
            f.write(text)
        Path(f.name).replace(path)
    finally:
        Path(f.name).unlink(missing_ok=True)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def summarize_trial(trial, outcome, template, args, logs, interrupted):
    agent = trial / "agent"
    source = agent / "trajectory.json"
    summary = agent / SUMMARY
    metadata = agent / "trajectory_summary.meta.json"
    row = {"trial": trial.name, **outcome}
    try:
        raw = source.read_bytes()
        data = json.loads(raw)
        if not isinstance(data, dict) or not isinstance(data.get("steps"), list):
            raise ValueError("expected trajectory steps")
    except (OSError, ValueError) as exc:
        return dict(row, status="unavailable", error=str(exc))

    prompt = f"{template}\nValidation outcome: {json.dumps(row, sort_keys=True)}"
    key = dict(trace_sha256=digest(raw), prompt_sha256=digest(prompt.encode()),
               model=args.summarizer_model, effort=args.summarizer_effort)
    del raw, data
    ready = dict(row, status="ready", summary=f"{trial.name}/agent/{SUMMARY}")
    blocked = dict(row, status="unavailable", error="Codex content flag; skip this trace")
    try:
        cached = json.loads(metadata.read_text())
        if isinstance(cached, dict) and cached.get("inputs") == key and cached.get("blocked"):
            return blocked
        if (isinstance(cached, dict) and cached.get("inputs") == key
                and cached.get("summary_sha256") == digest(summary.read_bytes())):
            return ready
    except (OSError, ValueError):
        pass

    headings = [line for line in template.splitlines() if line.startswith("## ")]
    for attempt in range(2):
        if interrupted():
            return dict(row, status="interrupted")
        if attempt:
            print(f"  {trial.name} retrying after {error}", flush=True)
        print(f"  {trial.name} starting Codex attempt {attempt + 1}/2 "
              f"({args.summarizer_model}, {args.summarizer_effort}, "
              f"timeout {args.summarizer_timeout}s)", flush=True)
        try:
            result = claude_wrapper.run(
                prompt=prompt, cwd=str(agent), sandbox="read-only",
                model=args.summarizer_model, effort=args.summarizer_effort,
                log_dir=logs / "summarizers" / trial.parent.name / trial.name,
                name=uuid4().hex, timeout_seconds=args.summarizer_timeout, progress=False,
            )
            report = result.text.strip()
            if result.exit_code and FLAG_MESSAGE in result.stderr.lower():
                atomic_write(metadata, json.dumps(dict(
                    inputs=key, blocked=True, session=result.log_dir,
                ), indent=2))
                return blocked
            if result.exit_code or not report:
                error = f"exit={result.exit_code}: {result.stderr[:300] or 'no usable report'}"
                continue
            if any(heading not in report.splitlines() for heading in headings):
                error = "incomplete report, missing required Markdown headings"
                continue
            text = f"# {trial.name} (reward {outcome['reward']})\n\n{report}\n"
            atomic_write(summary, text)
            atomic_write(metadata, json.dumps(dict(
                inputs=key, summary_sha256=digest(text.encode()), session=result.log_dir,
                token_usage=result.token_usage, duration_seconds=result.duration_seconds,
                attempts=attempt + 1,
            ), indent=2))
            return ready
        except (OSError, ValueError) as exc:
            error = str(exc)
    return dict(row, status="failed", error=error)


def summarize_jobs(jobs, args, logs, trial_outcome, interrupted):
    """Finish all available validation work before releasing the proposer."""
    template = TEMPLATE.read_text()
    failed = []
    with ThreadPoolExecutor(max_workers=args.summarizer_concurrency) as pool:
        for job in jobs:
            if interrupted():
                return
            trials = [p for p in sorted(job.iterdir()) if p.is_dir() and "__" in p.name]
            start = time.monotonic()
            print(f"Summarizing {len(trials)} trials in {job.name}", flush=True)

            def run(trial):
                return summarize_trial(trial, trial_outcome(trial), template, args, logs, interrupted)

            futures = {pool.submit(run, trial): trial.name for trial in trials}
            pending = set(futures)
            completed = 0
            while pending:
                done, pending = wait(pending, timeout=HEARTBEAT_SECONDS,
                                     return_when=FIRST_COMPLETED)
                elapsed = time.monotonic() - start
                if not done:
                    active = sorted(futures[f] for f in pending if f.running())
                    print(f"  {job.name} {len(trials) - len(pending)}/{len(trials)} "
                          f"finished in {elapsed:.0f}s, active: {', '.join(active)}",
                          flush=True)
                for future in done:
                    completed += 1
                    row = future.result()
                    detail = f" ({row['error']})" if "error" in row else ""
                    print(f"  [{completed}/{len(trials)}] "
                          f"{row['trial']} {row['status']}{detail} ({elapsed:.0f}s elapsed)",
                          flush=True)
            # Preserve deterministic trial order regardless of completion order.
            rows = [future.result() for future in futures]
            atomic_write(job / INDEX, "".join(json.dumps(row) + "\n" for row in rows))
            for row in rows:
                if row["status"] == "failed":
                    failed.append(f"{job.name}/{row['trial']}: {row['error']}")
            ready = sum(row["status"] == "ready" for row in rows)
            unavailable = sum(row["status"] == "unavailable" for row in rows)
            print(f"  {ready}/{len(rows)} summaries ready, {unavailable} unavailable "
                  f"in {time.monotonic() - start:.1f}s")
    if failed:
        raise SystemExit("Summarization failed. Resume with the same --run-name.\n"
                         + "\n".join(failed))

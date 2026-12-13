"""Run `codex exec --json` and log its response, tool calls, and token usage."""

import json
import os
import queue
import re
import subprocess
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_LOG_DIR = os.environ.get(
    "CODEX_WRAPPER_LOG_DIR", os.environ.get("CLAUDE_WRAPPER_LOG_DIR", "experience")
)


def _slugify(text, max_words=4):
    """Create a short slug from text for directory names."""
    words = re.sub(r"[^a-z0-9\s]", "", text.lower()).split()
    return "-".join(words[:max_words]) or "run"


@dataclass
class ToolCall:
    name: str
    tool_id: str
    input: dict
    output: str = ""
    is_error: bool = False

    def summary(self):
        if self.name == "file_change":
            return ", ".join(change["path"] for change in self.input["changes"])
        return (
            self.input.get("command")
            or self.input.get("tool")
            or self.input.get("query", "")
        )


@dataclass
class SessionResult:
    prompt: str
    text: str
    tool_calls: list
    files_read: dict  # Reserved for structured file-read events.
    files_written: dict  # Explicit patches by path. Shell writes are logged as commands.
    token_usage: dict
    duration_seconds: float
    model: str | None
    session_id: str
    exit_code: int
    cost_usd: float | None
    raw_events: list
    command: list = None
    cwd: str = None
    stderr: str = ""
    skill: list | None = None
    name: str = None
    log_dir: str = None

    def show(self):
        """Print compact one-line-per-event summary."""
        if self.exit_code != 0:
            print(f"  FAILED (exit={self.exit_code})")
            print(f"  {(self.stderr or 'No stderr.')[:300]}")
            return
        for tc in self.tool_calls:
            err = " ERR" if tc.is_error else ""
            print(f"  tool: {tc.name}({tc.summary()[:120]}){err}")
        text = self.text.strip().replace("\n", " ")
        if text:
            print(f"  text: {text[:200]}")
        if self.files_written:
            print(f"  changed: {', '.join(self.files_written)}")
        cost = "cost unavailable" if self.cost_usd is None else f"${self.cost_usd:.4f}"
        print(
            f"  {self.token_usage['input_tokens']}in/"
            f"{self.token_usage['output_tokens']}out  "
            f"{cost}  {self.duration_seconds:.1f}s"
        )


def build_command(
    prompt, model=None, system_prompt=None, effort=None, sandbox="workspace-write"
):
    """Build the non-interactive Codex command."""
    cmd = [
        "codex",
        "-a", "never",
        "exec",
        "--json",
        "--sandbox", sandbox,
        "--ignore-user-config",
        "--disable", "plugins",
        "--disable", "apps",
        "-c", 'web_search="disabled"',
    ]
    if model:
        cmd.extend(["--model", model])
    if effort:
        cmd.extend(["-c", f"model_reasoning_effort={json.dumps(effort)}"])
    if system_prompt:
        instructions = json.dumps(system_prompt, ensure_ascii=False)
        cmd.extend(["-c", f"developer_instructions={instructions}"])
    return [*cmd, "--", prompt]


def _make_relative(filepath, cwd):
    """Express absolute paths relative to the working directory."""
    if cwd and os.path.isabs(filepath):
        try:
            return os.path.relpath(os.path.realpath(filepath), os.path.realpath(cwd))
        except ValueError:
            pass
    return filepath


def _decode_event(line):
    try:
        event = json.loads(line)
    except json.JSONDecodeError:
        return None
    return event if isinstance(event, dict) else None


def _track_tool_call(event, tool_calls):
    """Update the tool item by ID and return whether it was first seen."""
    if event.get("type") not in ("item.started", "item.updated", "item.completed"):
        return False

    item = event["item"]
    name = item["type"]
    status = item.get("status")
    is_error = status in ("failed", "declined")
    output = ""

    if name == "command_execution":
        arguments = {"command": item["command"], "exit_code": item.get("exit_code")}
        output = item.get("aggregated_output", "")
        is_error = is_error or item.get("exit_code") not in (None, 0)
    elif name == "file_change":
        arguments = {"changes": item["changes"]}
    elif name == "collab_tool_call":
        arguments = {
            "tool": item["tool"],
            "prompt": item.get("prompt"),
            "receiver_thread_ids": item.get("receiver_thread_ids", []),
        }
    elif name == "mcp_tool_call":
        arguments = {
            "tool": f"{item['server']}.{item['tool']}",
            "arguments": item.get("arguments"),
        }
        payload = item.get("error") if is_error else item.get("result")
        if payload is not None:
            output = json.dumps(payload, ensure_ascii=False)
    elif name == "web_search":
        arguments = {"query": item["query"]}
    else:
        return False

    tool_id = item["id"]
    is_new = tool_id not in tool_calls
    tool_calls[tool_id] = ToolCall(name, tool_id, arguments, output, is_error)
    return is_new


def parse_stream_events(stdout, prompt, model, duration, exit_code, cwd=None):
    """Convert the Codex JSONL stream to a session result."""
    events = []
    text = ""
    tool_calls = {}
    files_written = {}
    token_usage = {"input_tokens": 0, "output_tokens": 0}
    session_id = ""
    error_message = ""

    for line in stdout.split("\n"):
        event = _decode_event(line)
        if event is None:
            continue

        events.append(event)
        event_type = event.get("type")
        _track_tool_call(event, tool_calls)

        if event_type == "thread.started":
            session_id = event["thread_id"]
        elif event_type == "turn.completed":
            token_usage.update(event["usage"])
        elif event_type == "turn.failed":
            exit_code = exit_code or 1
            error_message = event["error"]["message"]
        elif event_type == "item.completed":
            item = event["item"]
            if item["type"] == "agent_message":
                text = item["text"]
            elif item["type"] == "file_change" and item["status"] == "completed":
                for change in item["changes"]:
                    path = _make_relative(change["path"], cwd)
                    files_written[path] = {"kind": change["kind"], "lines_written": None}

    return SessionResult(
        prompt=prompt,
        text=text,
        tool_calls=list(tool_calls.values()),
        files_read={},
        files_written=files_written,
        token_usage=token_usage,
        duration_seconds=duration,
        model=model,
        session_id=session_id,
        exit_code=exit_code,
        cost_usd=None,
        raw_events=events,
        stderr=error_message,
    )


def _extract_json_blocks(text):
    """Extract named JSON code blocks from response text.

    Looks for patterns like:
        **`logs/pending_eval.json`:**
        ```json
        { ... }
        ```
    Returns list of (filename, parsed_json) tuples.
    """
    results = []
    # Match: optional bold/backtick filename hint, then ```json block
    pattern = re.compile(
        r"(?:\*\*`?([^`*\n]+\.json)`?\*\*[: \t]*\n)?"
        r"```json\s*\n(.*?)```",
        re.DOTALL,
    )
    for m in pattern.finditer(text):
        name_hint = m.group(1)
        body = m.group(2).strip()
        try:
            parsed = json.loads(body)
        except (json.JSONDecodeError, ValueError):
            continue
        filename = Path(name_hint).name if name_hint else None
        results.append((filename, parsed))
    return results


def log_session(result, log_dir):
    """Write session to a directory. Returns the directory path.

    Structure:
        <log_dir>/<timestamp>_<slug>/
            meta.json      - prompt, model, tokens, cost, file stats
            response.md    - text output
            events.jsonl   - raw stream events
            artifacts/     - JSON blocks extracted from response
            tools/
                001_command_execution.txt - human-readable tool log
    """
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    slug = result.name or _slugify(result.prompt)
    run_dir = Path(log_dir) / f"{ts}_{slug}"
    run_dir.mkdir(parents=True, exist_ok=True)

    # meta.json - compact, scannable (no raw events or tool outputs)
    meta = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "prompt": result.prompt,
        "model": result.model,
        "session_id": result.session_id,
        "exit_code": result.exit_code,
        "duration_seconds": round(result.duration_seconds, 2),
        "cost_usd": result.cost_usd,
        "token_usage": result.token_usage,
        "command": result.command,
        "cwd": result.cwd,
        "skill": result.skill,
        "files_read": result.files_read,
        "files_written": result.files_written,
        "tool_summary": [
            f"{tc.name}({'ERR ' if tc.is_error else ''}{tc.summary()[:120]})"
            for tc in result.tool_calls
        ],
    }
    if result.stderr:
        meta["stderr"] = result.stderr
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2, default=str))

    # response.md
    if result.text:
        (run_dir / "response.md").write_text(result.text)

    # artifacts/ - JSON blocks extracted from response text
    if result.text:
        json_blocks = _extract_json_blocks(result.text)
        if json_blocks:
            art_dir = run_dir / "artifacts"
            art_dir.mkdir(exist_ok=True)
            for i, (name, data) in enumerate(json_blocks, 1):
                fname = name or f"{i:03d}.json"
                (art_dir / fname).write_text(json.dumps(data, indent=2) + "\n")

    # events.jsonl
    if result.raw_events:
        lines = [json.dumps(e, default=str) for e in result.raw_events]
        (run_dir / "events.jsonl").write_text("\n".join(lines) + "\n")

    # tools/ - one human-readable file per tool call
    if result.tool_calls:
        tools_dir = run_dir / "tools"
        tools_dir.mkdir(exist_ok=True)
        for i, tc in enumerate(result.tool_calls, 1):
            header = f"{tc.name} [ERROR]" if tc.is_error else tc.name
            parts = [header, ""]

            for k, v in tc.input.items():
                val = str(v)
                if "\n" in val or len(val) > 80:
                    parts.append(f"{k}:")
                    parts.append(val)
                    parts.append("")
                else:
                    parts.append(f"{k}: {v}")

            if tc.output:
                parts.extend(["", "--- output ---", tc.output])

            (tools_dir / f"{i:03d}_{tc.name}.txt").write_text("\n".join(parts))

    result.log_dir = str(run_dir)
    return str(run_dir)


def load_skill(skill_path):
    """Load a skill markdown file. Returns content string or None if not found."""
    path = Path(skill_path)
    if path.exists():
        return path.read_text()
    return None


def load_skills(skills, skill_dir=None):
    """Load one or more skills by path, name, or from a directory."""
    if skill_dir is None:
        skill_dir = ".claude/skills"
    skill_dir = Path(skill_dir)
    loaded = []

    for s in skills:
        p = Path(s)
        if p.is_dir() and (p / "SKILL.md").is_file():
            skill_file = p / "SKILL.md"
            loaded.append(
                {
                    "path": str(skill_file),
                    "name": p.name,
                    "content": skill_file.read_text(),
                }
            )
        elif p.is_dir():
            for md in sorted(p.glob("*.md")):
                loaded.append(
                    {"path": str(md), "name": md.stem, "content": md.read_text()}
                )
        elif p.is_file():
            loaded.append({"path": str(p), "name": p.stem, "content": p.read_text()})
        else:
            candidates = [
                skill_dir / s / "SKILL.md",
                skill_dir / s,
                skill_dir / f"{s}.md",
            ]
            for c in candidates:
                if c.is_file():
                    name = c.parent.name if c.name == "SKILL.md" else c.stem
                    loaded.append(
                        {"path": str(c), "name": name, "content": c.read_text()}
                    )
                    break

    return loaded


def _default_progress(tool_call, index):
    """Print one line when a tool item is first seen."""
    arg = tool_call.summary().replace("\n", " ").strip()
    print(f"  [{index}] {tool_call.name}({arg[:120]})", flush=True)


def _enqueue_lines(pipe, q, stream_name):
    """Read lines from a pipe in a background thread and push them into a queue."""
    try:
        for line in iter(pipe.readline, ""):
            q.put((stream_name, line))
    finally:
        pipe.close()
        q.put((stream_name, None))


def run(
    prompt,
    model=None,
    cwd=None,
    log_dir=None,
    name=None,
    system_prompt=None,
    skill_path=None,
    skills=None,
    skill_dir=None,
    timeout_seconds=None,
    progress=True,
    effort=None,
    sandbox="workspace-write",
):
    """Run Codex and return a SessionResult with logs under log_dir.

    Codex uses saved CLI authentication or an explicit CODEX_API_KEY.

    Args:
        progress: Show live progress. True = default printer, callable = custom
                  callback(event, list_of_ToolCall_objects), False/None = silent.
    """
    if log_dir is None:
        log_dir = DEFAULT_LOG_DIR
    # Load skills
    all_skills = []
    if skill_path:
        content = load_skill(skill_path)
        if content:
            all_skills.append(
                {"path": skill_path, "name": Path(skill_path).stem, "content": content}
            )
    if skills:
        all_skills.extend(load_skills(skills, skill_dir))

    # Pass the explicitly selected skills as developer instructions.
    skill_info = all_skills if all_skills else None
    if all_skills:
        skill_text = "\n\n".join(
            f"## Skill: {s['name']}\n{s['content']}" for s in all_skills
        )
        prefix = f"Follow these skill instructions:\n\n{skill_text}\n\n"
        system_prompt = prefix + (system_prompt or "")

    cmd = build_command(
        prompt,
        model=model,
        system_prompt=system_prompt,
        effort=effort,
        sandbox=sandbox,
    )

    effective_cwd = cwd or os.getcwd()

    env = os.environ.copy()
    env.pop("ANTHROPIC_API_KEY", None)

    start = time.monotonic()
    stdout_lines = []
    stderr_lines = []
    exit_code = 0
    live_tool_calls = {}
    try:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            stdin=subprocess.DEVNULL,
            encoding="utf-8",
            errors="replace",
            cwd=cwd,
            env=env,
        )
        deadline = start + timeout_seconds if timeout_seconds else None
        q = queue.Queue()
        stdout_thread = threading.Thread(
            target=_enqueue_lines,
            args=(proc.stdout, q, "stdout"),
            daemon=True,
        )
        stderr_thread = threading.Thread(
            target=_enqueue_lines,
            args=(proc.stderr, q, "stderr"),
            daemon=True,
        )
        stdout_thread.start()
        stderr_thread.start()

        open_streams = 2
        while open_streams or proc.poll() is None:
            if deadline and time.monotonic() > deadline:
                proc.kill()
                stderr_lines.append(
                    f"\nProcess timed out after {timeout_seconds} seconds."
                )
                exit_code = 124
                break

            try:
                stream_name, line = q.get(timeout=0.1)
            except queue.Empty:
                continue
            if line is None:
                open_streams -= 1
                continue

            if stream_name == "stdout":
                stdout_lines.append(line)
                if progress is True or callable(progress):
                    event = _decode_event(line)
                    if event is None:
                        continue
                    is_new = _track_tool_call(event, live_tool_calls)
                    if progress is True and is_new:
                        tool_call = live_tool_calls[event["item"]["id"]]
                        _default_progress(tool_call, len(live_tool_calls))
                    elif callable(progress):
                        progress(event, list(live_tool_calls.values()))
            else:
                stderr_lines.append(line)

        proc.wait()
        if exit_code == 0:
            exit_code = proc.returncode
    except FileNotFoundError as e:
        stderr_lines = [str(e)]
        exit_code = 127
    duration = time.monotonic() - start

    stdout = "".join(stdout_lines)
    stderr = "".join(stderr_lines)
    result = parse_stream_events(
        stdout, prompt, model, duration, exit_code, cwd=effective_cwd
    )
    result.command = cmd
    result.cwd = effective_cwd
    result.stderr = "\n".join(part for part in (result.stderr, stderr) if part)
    result.skill = skill_info
    result.name = name
    log_session(result, log_dir)
    return result


if __name__ == "__main__":
    import tempfile

    print("=== Test 1: Summarize this example ===")
    run(
        "Read the key files in this directory and summarize the terminal benchmark example.",
        sandbox="read-only",
        cwd=Path(__file__).resolve().parent,
        name="summarize-example",
    ).show()
    print()

    print("=== Test 2: Write 5 files ===")
    work_dir = tempfile.mkdtemp(prefix="meta-harness-test-")
    subprocess.run(["git", "init", "-q", work_dir], check=True)
    run(
        "Create 5 Python files named 001.py through 005.py in the working directory. "
        "Each should contain one function named task_N that returns its file number N.",
        cwd=work_dir,
        name="write-5-files",
    ).show()
    print(f"Files in {work_dir}")
    print(f"Logs in {DEFAULT_LOG_DIR}")

import argparse
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import meta_harness as m
import trace_summarizer as ts


def trial(job, name, reward):
    path = job / name
    agent = path / "agent"
    agent.mkdir(parents=True)
    (agent / "trajectory.json").write_text('{"steps":[{"message":"task"}]}')
    (path / "result.json").write_text(json.dumps(
        {"verifier_result": {"rewards": {"reward": reward}}}))
    return path


def response(code=0):
    report = "\n".join(line + "\nObservation." for line in ts.TEMPLATE.read_text().splitlines()
                       if line.startswith("## "))
    return SimpleNamespace(exit_code=code, stderr="timeout" if code else "",
                           text=report, token_usage={},
                           duration_seconds=1, log_dir="session")


class SummaryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.job = self.root / "job"
        parser = argparse.ArgumentParser()
        ts.add_arguments(parser)
        self.args = parser.parse_args([])
        self.codex = self.enterContext(patch.object(ts.claude_wrapper, "run",
                                                   return_value=response()))

    def summarize(self, interrupted=lambda: False):
        ts.summarize_jobs([self.job], self.args, self.root / "logs", m.trial_outcome,
                          interrupted)
        return [json.loads(line) for line in (self.job / ts.INDEX).read_text().splitlines()]

    def test_all_trials_and_cache(self):
        for name in ["one__1", "one__2", "two__1"]:
            trial(self.job, name, 1)
        rows = self.summarize()
        self.assertEqual(len(rows), 3)
        for row in rows:
            self.assertTrue((self.job / row["summary"]).is_file())
        self.summarize()
        self.assertEqual(self.codex.call_count, 3)
        self.assertEqual(len({c.kwargs["cwd"] for c in self.codex.call_args_list}), 3)
        for call in self.codex.call_args_list:
            self.assertEqual(call.kwargs["sandbox"], "read-only")
            self.assertEqual(call.kwargs["model"], "gpt-6.2-sol")
            self.assertEqual(call.kwargs["effort"], "high")
            self.assertEqual(call.kwargs["timeout_seconds"], 900)
            self.assertNotIn("skills", call.kwargs)
        path = self.job / "one__1"
        (path / "result.json").write_text("{}")
        self.summarize()
        self.assertEqual(self.codex.call_count, 4)
        (path / "agent/trajectory.json").write_text('{"steps":[]}')
        self.summarize()
        self.assertEqual(self.codex.call_count, 5)
        self.args.summarizer_model = "other"
        self.args.summarizer_effort = "medium"
        self.summarize()
        self.assertEqual(self.codex.call_count, 8)
        self.assertEqual(self.codex.call_args.kwargs["model"], "other")
        self.assertEqual(self.codex.call_args.kwargs["effort"], "medium")

    def test_unavailable_and_timeout(self):
        a = trial(self.job, "a__1", 0)
        (a / "agent/trajectory.json").unlink()
        b = trial(self.job, "b__1", 0)
        (b / "agent/trajectory.json").write_text("{")
        c = trial(self.job, "c__1", 1)
        (c / "result.json").write_text(json.dumps({
            "exception_info": {"exception_type": m.ValidationTaskTimeoutError.__name__},
            "verifier_result": {"rewards": {"reward": 1}},
        }))
        rows = self.summarize()
        self.assertEqual([r["status"] for r in rows], ["unavailable", "unavailable", "ready"])
        self.assertEqual(rows[2]["reward"], 0)
        self.assertEqual(self.codex.call_count, 1)

    def test_content_flag_skips_only_one_trial_and_survives_resume(self):
        trial(self.job, "a__1", 1)
        trial(self.job, "b__1", 0)
        refusal = response(1)
        refusal.stderr = "This content was flagged for possible cybersecurity risk."
        self.args.summarizer_concurrency = 1
        self.codex.side_effect = [refusal, response()]
        rows = self.summarize()
        self.assertEqual([r["status"] for r in rows], ["unavailable", "ready"])
        self.assertNotIn("summary", rows[0])
        self.assertEqual(self.summarize(), rows)
        self.assertEqual(self.codex.call_count, 2)
        self.assertEqual(m.parse_job_results(self.job), {"a": [1], "b": [0]})

    def test_failure_resume_and_interruption(self):
        path = trial(self.job, "task__1", 1)
        self.codex.side_effect = [response(124), response(124), response()]
        with self.assertRaisesRegex(SystemExit, "Resume"):
            self.summarize()
        self.assertFalse((path / "agent" / ts.SUMMARY).exists())
        self.assertEqual(self.summarize()[0]["status"], "ready")
        self.assertEqual(self.codex.call_count, 3)
        self.summarize(lambda: True)
        self.assertEqual(self.codex.call_count, 3)

    def test_partial_response_retried_and_concurrency_bounded(self):
        from threading import Barrier, Lock

        barrier = Barrier(2, timeout=5)
        lock = Lock()
        active = peak = calls = 0

        def worker(**kwargs):
            nonlocal active, peak, calls
            with lock:
                calls += 1
                count = calls
                active += 1
                peak = max(peak, active)
            if count <= 2:
                barrier.wait()
            with lock:
                active -= 1
            result = response()
            if count == 1:
                result.text = "I couldn't read this file."
            return result

        for i in range(4):
            trial(self.job, f"task__{i}", 1)
        self.args.summarizer_concurrency = 2
        self.codex.side_effect = worker
        self.assertTrue(all(row["status"] == "ready" for row in self.summarize()))
        self.assertEqual(peak, 2)
        self.assertEqual(calls, 5)

    def test_progress_while_first_trial_is_waiting(self):
        from threading import Event

        release = Event()
        messages = []
        for name in ("slow__1", "zippy__1"):
            trial(self.job, name, 1)

        def worker(**kwargs):
            if "slow__1" in Path(kwargs["cwd"]).parts:
                self.assertTrue(release.wait(timeout=5))
            return response()

        def capture(message, **kwargs):
            messages.append(message)
            if "1/2 finished" in message and "active: slow__1" in message:
                release.set()

        self.codex.side_effect = worker
        with patch.object(ts, "HEARTBEAT_SECONDS", 0.01), patch("builtins.print", capture):
            rows = self.summarize()
        self.assertTrue(any("[1/2] zippy__1 ready" in line for line in messages))
        self.assertEqual([row["trial"] for row in rows], ["slow__1", "zippy__1"])

    def test_two_task_evolution(self):
        args = self.args
        vars(args).update(run_name="test", skip_baseline=False, trials=1, n_tasks=2,
                          task_timeout=None, fresh=False, iterations=2, full_eval=False,
                          propose_timeout=60, concurrent=1, skip_smoke=True)
        self.enterContext(patch.multiple(
            m, EVOLVE_DIR=self.root, AGENTS_DIR=self.root / "agents", JOBS_DIR=None,
            LOGS_DIR=None, PENDING_EVAL=None, FRONTIER_VAL=None, EVOLUTION_SUMMARY=None,
        ))

        def harbor(import_path, name, **kwargs):
            job = m.JOBS_DIR / name
            candidate = name.startswith("evolve-")
            trial(job, "gain__1", int(candidate))
            trial(job, "loss__1", int(not candidate))
            return job, True

        def propose(prompt, iteration, timeout):
            self.assertIn("trajectory_summary.md", prompt)
            self.assertIn("trace_summaries.jsonl", prompt)
            if iteration == 2:
                self.assertEqual(self.codex.call_count, 6)
                self.assertIn("evolve-next_agent-t1/trace_summaries.jsonl", prompt)
                self.assertIn("parent_comparison.json", prompt)
                return False
            self.assertEqual(self.codex.call_count, 4)
            m.PENDING_EVAL.write_text(json.dumps({"candidates": [{
                "name": "next_agent", "base_system": "kira-baseline",
                "import_path": "agents.next_agent:AgentHarness",
            }]}))
            return True

        with patch.object(m, "harbor_run", side_effect=harbor), \
             patch.object(m, "validate_candidate", return_value=True), \
             patch.object(m, "propose_codex", side_effect=propose) as proposer:
            m.run_evolve(args)
        self.assertEqual(proposer.call_count, 2)
        job = self.root / "jobs/test/evolve-next_agent-t1"
        pairs = json.loads((job / "parent_comparison.json").read_text())
        self.assertEqual(pairs["wrong_to_right"][0]["task"], "gain")
        self.assertEqual(pairs["right_to_wrong"][0]["task"], "loss")
        for key in ["base_trace", "candidate_trace"]:
            trace = self.root / pairs["wrong_to_right"][0][key]
            self.assertTrue(trace.is_file())
            self.assertTrue(trace.with_name(ts.SUMMARY).is_file())

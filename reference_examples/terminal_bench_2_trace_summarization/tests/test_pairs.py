import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import meta_harness as m


class PairTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.enterContext(patch.multiple(
            m, EVOLVE_DIR=self.root, EVOLUTION_SUMMARY=self.root / "summary",
            FRONTIER_VAL=self.root / "frontier",
        ))

    def test_compression(self):
        path = self.root / "trajectory.json"
        self.assertIsNone(m.compress_trajectory(path))
        path.write_text("{")
        self.assertIsNone(m.compress_trajectory(path))
        original = json.dumps({
            "agent": {"model_name": "m"}, "final_metrics": {},
            "steps": [{"message": "keep", "metrics": {}, "reasoning_content": "drop",
                       "model_name": "m", "observation": {"text": "keep"}}],
        })
        path.write_text(original)
        output = m.compress_trajectory(path)
        self.assertEqual(path.read_text(), original)
        self.assertEqual(json.loads(output.read_text()), {
            "agent": {}, "steps": [{"message": "keep", "observation": {"text": "keep"}}],
        })
        self.assertEqual(m.compress_trajectory(path), output)

    def test_pairs(self):
        def evaluate(name, outcomes):
            job = self.root / name
            for task, rewards in outcomes.items():
                for index, reward in enumerate(rewards):
                    trial = job / f"{task}__{name}{index}"
                    (trial / "agent").mkdir(parents=True)
                    (trial / "result.json").write_text(json.dumps({
                        "verifier_result": {"rewards": {"reward": reward}}
                    }))
                    if task != "missing":
                        (trial / "agent/trajectory.json").write_text('{"steps":[]}')
            traces = {}
            m.parse_job_results(job, traces=traces)
            return traces

        base = evaluate("old", dict(up=[0, 0], down=[1], tie=[1, 0], missing=[0]))
        new = evaluate("new", dict(up=[0, 1], down=[0], tie=[0, 1], missing=[1]))
        job = self.root / "new"
        path = job / "parent_comparison.json"
        m.write_comparison(job, "new", "old", base, new)
        result = json.loads(path.read_text())
        self.assertEqual(result["wrong_to_right"], [{
            "task": "up", "base_trace": "old/up__old0/agent/trajectory_compressed.json",
            "candidate_trace": "new/up__new1/agent/trajectory_compressed.json",
        }])
        self.assertEqual([x["task"] for x in result["right_to_wrong"]], ["down"])
        m.write_comparison(job, "new", "old", base, base)
        self.assertEqual(json.loads(path.read_text())["wrong_to_right"], [])

    def test_lineage(self):
        c = dict(name="new", import_path="agents.new:AgentHarness")
        for parent in (None, "unknown", "new"):
            self.assertFalse(m.valid_lineage(dict(c, base_system=parent), {"old"}, set()))
        c["base_system"] = "old"
        self.assertTrue(m.valid_lineage(c, {"old"}, set()))
        self.assertFalse(m.valid_lineage(c, {"old"}, {"new"}))
        m.update_evolution_summary(1, [c], {"new": ({"task": 0}, 0)})
        self.assertEqual(next(m.read_history())["base_system"], "old")
        prompt = m.render_task_prompt(2, 1, 1, {"new": "job"}, ["job/parent_comparison.json"])
        self.assertIn("job/parent_comparison.json", prompt)
        self.assertIn("trajectory_compressed.json", prompt)

    def test_resume_latest_batch(self):
        from types import SimpleNamespace

        args = SimpleNamespace(run_name="test", skip_baseline=True, trials=1, n_tasks=1,
                               task_timeout=None, fresh=False, iterations=1, full_eval=False,
                               propose_timeout=60, summarizer_concurrency=2)
        logs = self.root / "logs/test"
        logs.mkdir(parents=True)
        with (logs / "evolution_summary.jsonl").open("w") as summary:
            for iteration, name in [(1, "old"), (2, "one"), (2, "two")]:
                job = self.root / f"jobs/test/evolve-{name}-t1"
                job.mkdir(parents=True)
                (job / "parent_comparison.json").write_text("{}")
                print(json.dumps(dict(iteration=iteration, agent=name, per_task={"x": 0})),
                      file=summary)
        with patch.multiple(m, AGENTS_DIR=self.root / "agents", JOBS_DIR=None,
                            LOGS_DIR=None, PENDING_EVAL=None, FRONTIER_VAL=None), \
             patch.object(m, "record_run_solver"), \
             patch.object(m, "propose_codex", return_value=False) as propose:
            m.run_evolve(args)
        prompt, iteration = propose.call_args.args
        self.assertEqual(iteration, 3)
        self.assertIn("evolve-one-t1/parent_comparison.json", prompt)
        self.assertIn("evolve-two-t1/parent_comparison.json", prompt)
        self.assertNotIn("evolve-old-t1/parent_comparison.json", prompt)

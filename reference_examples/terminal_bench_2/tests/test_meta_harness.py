from __future__ import annotations

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
from unittest.mock import AsyncMock

import meta_harness
from agents.baseline_kira import AgentHarness
from harbor.llms.base import LLMResponse
from harbor.models.agent.context import AgentContext
from solver import CLAUDE_MODEL, VULTR_API_BASE, VULTR_FREE_MODEL, Solver


ROOT = Path(__file__).resolve().parents[1]
RUN_EVAL = ROOT / "scripts" / "run_eval.sh"


class AgentClassValidationTests(unittest.TestCase):
    def test_accepts_terminus2_subclass(self) -> None:
        agent_class = meta_harness.validate_agent_class(
            "agents.baseline_kira:AgentHarness"
        )

        self.assertEqual(agent_class.__name__, "AgentHarness")

    def test_rejects_missing_exact_class(self) -> None:
        with self.assertRaisesRegex(AttributeError, "AgentHarness"):
            meta_harness.validate_agent_class("anthropic_caching:AgentHarness")

    def test_rejects_non_class(self) -> None:
        with self.assertRaisesRegex(TypeError, "is not a class"):
            meta_harness.validate_agent_class("anthropic_caching:add_anthropic_caching")

    def test_rejects_class_that_is_not_terminus2(self) -> None:
        with self.assertRaisesRegex(TypeError, "must subclass Terminus2"):
            meta_harness.validate_agent_class("pathlib:Path")

    def test_run_eval_rejects_invalid_class_before_harbor(self) -> None:
        result = subprocess.run(
            [str(RUN_EVAL), "pathlib:Path", "full", "1", "1"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=60,
        )

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("must subclass Terminus2", result.stderr)
        self.assertNotIn("harbor run", result.stdout)


class TimeoutWiringTests(unittest.TestCase):
    def _run_shell(
        self,
        harbor_environment: str | None = None,
        external_timeout: bool = False,
    ) -> tuple[list[str], str]:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            capture = tmp_path / "timeout-args"
            capture_pythonpath = tmp_path / "pythonpath"
            fake_timeout = tmp_path / "timeout"
            fake_uv = tmp_path / "uv"
            fake_timeout.write_text(
                '#!/usr/bin/env bash\nprintf "%s\\n" "$@" > "$CAPTURE"\n'
                'printf "%s" "$PYTHONPATH" > "$CAPTURE_PYTHONPATH"\n'
            )
            fake_timeout.chmod(0o755)
            fake_uv.write_text(
                "#!/usr/bin/env bash\n"
                'if [[ "$*" == *"-m solver"* ]]; then\n'
                '  printf "%s\\n" "$@" > "$CAPTURE"\n'
                '  printf "%s" "$PYTHONPATH" > "$CAPTURE_PYTHONPATH"\n'
                "fi\n"
            )
            fake_uv.chmod(0o755)
            env = os.environ.copy()
            env.pop("HARBOR_ENVIRONMENT", None)
            env.pop("HARBOR_EXTERNAL_TIMEOUT", None)
            env.pop("PYTHONPATH", None)
            env.update(
                {
                    "CAPTURE": str(capture),
                    "CAPTURE_PYTHONPATH": str(capture_pythonpath),
                    "HARBOR_TIMEOUT_SECONDS": "12345",
                    "PATH": f"{tmp_path}:{env['PATH']}",
                }
            )
            if harbor_environment:
                env["HARBOR_ENVIRONMENT"] = harbor_environment
            if external_timeout:
                env["HARBOR_EXTERNAL_TIMEOUT"] = "1"

            result = subprocess.run(
                [
                    str(RUN_EVAL),
                    "agents.baseline_kira:AgentHarness",
                    "full",
                    "1",
                    "1",
                ],
                cwd=ROOT,
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            return capture.read_text().splitlines(), capture_pythonpath.read_text()

    def test_python_runner_uses_harbor_timeout(self) -> None:
        completed = subprocess.CompletedProcess([], 0, "", "")
        with (
            mock.patch.object(meta_harness, "HARBOR_TIMEOUT_SECONDS", 12345),
            mock.patch.object(
                meta_harness.subprocess, "run", return_value=completed
            ) as run,
        ):
            _, result = meta_harness.harbor_run(
                "agents.baseline_kira:AgentHarness", "test-job", task_timeout=900, n_tasks=20
            )

        self.assertTrue(result)
        self.assertEqual(run.call_args.kwargs["timeout"], 12345)
        self.assertEqual(run.call_args.kwargs["env"]["HARBOR_TIMEOUT_SECONDS"], "12345")
        self.assertEqual(run.call_args.kwargs["env"]["HARBOR_EXTERNAL_TIMEOUT"], "1")
        self.assertEqual(run.call_args.kwargs["env"]["HARBOR_TASK_TIMEOUT_SECONDS"], "900")
        self.assertEqual(run.call_args.args[0][-2:], ["--n-tasks", "20"])

    def test_python_runner_does_not_complete_on_timeout(self) -> None:
        timed_out = subprocess.CompletedProcess([], 124, "", "timed out")
        with mock.patch.object(meta_harness.subprocess, "run", return_value=timed_out):
            _, result = meta_harness.harbor_run(
                "agents.baseline_kira:AgentHarness", "test-job"
            )

        self.assertIsNone(result)

    def test_shell_runner_uses_harbor_timeout(self) -> None:
        timeout_args, pythonpath = self._run_shell()

        self.assertEqual(
            timeout_args[:3], ["--signal=TERM", "--kill-after=60", "12345"]
        )
        self.assertEqual(timeout_args[3:8], ["uv", "run", "python", "-m", "solver"])
        agent_flag = timeout_args.index("--agent")
        self.assertEqual(
            timeout_args[agent_flag + 1], "agents.baseline_kira:AgentHarness"
        )
        environment_flag = timeout_args.index("-e")
        self.assertEqual(timeout_args[environment_flag + 1], "runloop")
        self.assertIn("temperature=0.7", timeout_args)
        self.assertEqual(Path(pythonpath.split(os.pathsep)[0]), ROOT)

    def test_shell_runner_supports_modal(self) -> None:
        timeout_args, _ = self._run_shell("modal")

        environment_flag = timeout_args.index("-e")
        self.assertEqual(timeout_args[environment_flag + 1], "modal")

    def test_shell_runner_supports_local_docker(self) -> None:
        command_args, _ = self._run_shell("docker", external_timeout=True)

        environment_flag = command_args.index("-e")
        self.assertEqual(command_args[environment_flag + 1], "docker")

    def test_shell_runner_defers_to_external_timeout(self) -> None:
        command_args, _ = self._run_shell(external_timeout=True)

        self.assertEqual(command_args[:5], ["run", "python", "-m", "solver", "1"])


class SolverRunTests(unittest.TestCase):
    def test_cached_job_matches_pinned_harbor_config(self):
        solver = Solver(VULTR_FREE_MODEL)
        agent = {
            "model_name": solver.harbor_model,
            "kwargs": {"api_base": VULTR_API_BASE},
        }
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(
            meta_harness, "SOLVER", solver
        ):
            job_dir = Path(tmp)
            config = job_dir / "config.json"
            # Harbor omits n_attempts when it uses the default of one trial.
            config.write_text(json.dumps({"agents": [agent]}))
            self.assertTrue(meta_harness.baseline_config_matches(job_dir, 1))
            self.assertFalse(meta_harness.baseline_config_matches(job_dir, 2))
            config.write_text(json.dumps({"agents": [agent], "n_attempts": 2}))
            self.assertTrue(meta_harness.baseline_config_matches(job_dir, 2))
            self.assertFalse(meta_harness.baseline_config_matches(job_dir, 1))
            agent["kwargs"] = {}
            config.write_text(json.dumps({"agents": [agent], "n_attempts": 2}))
            self.assertFalse(meta_harness.baseline_config_matches(job_dir, 2))

    def test_legacy_run_can_resume_with_claude_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            logs = Path(tmp) / "logs"
            jobs = Path(tmp) / "jobs"
            logs.mkdir()
            jobs.mkdir()
            (logs / "frontier_val.json").write_text("{}")
            with (
                mock.patch.object(meta_harness, "LOGS_DIR", logs),
                mock.patch.object(meta_harness, "JOBS_DIR", jobs),
                mock.patch.object(meta_harness, "SOLVER", Solver(CLAUDE_MODEL)),
            ):
                meta_harness.record_run_solver()
                with mock.patch.object(meta_harness, "SOLVER", Solver(VULTR_FREE_MODEL)):
                    with self.assertRaisesRegex(ValueError, "Choose a new --run-name"):
                        meta_harness.record_run_solver()

    def test_subset_run_requires_same_task_count_on_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            with (
                mock.patch.object(meta_harness, "LOGS_DIR", run_dir),
                mock.patch.object(meta_harness, "JOBS_DIR", run_dir),
            ):
                meta_harness.record_run_solver(n_tasks=20)
                meta_harness.record_run_solver(n_tasks=20)
                with self.assertRaisesRegex(ValueError, "different task count"):
                    meta_harness.record_run_solver()


class KiraLoopSignatureTests(unittest.IsolatedAsyncioTestCase):
    async def test_run_agent_loop_accepts_current_signature(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            agent = AgentHarness(
                logs_dir=Path(tmp),
                model_name="openai/gpt-4o-mini",
                max_turns=1,
                enable_summarize=False,
                suppress_max_turns_warning=True,
            )
            agent._context = AgentContext()
            agent._session = SimpleNamespace(
                is_session_alive=AsyncMock(return_value=True)
            )
            chat = SimpleNamespace(
                total_input_tokens=0,
                total_output_tokens=0,
                total_cache_tokens=0,
                total_cost=0,
            )
            agent._handle_llm_interaction = AsyncMock(
                return_value=(
                    [],
                    False,
                    "",
                    "",
                    "",
                    LLMResponse(content=""),
                    None,
                )
            )
            agent._execute_commands = AsyncMock(return_value=(False, ""))
            agent._dump_trajectory = mock.Mock()

            await agent._run_agent_loop("task", chat, original_instruction="task")

            self.assertEqual(agent._n_episodes, 1)
            self.assertEqual(len(agent._trajectory_steps), 1)


if __name__ == "__main__":
    unittest.main()

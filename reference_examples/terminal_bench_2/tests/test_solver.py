import asyncio
import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from litellm import RateLimitError

import solver


class ValidationTimeoutTests(unittest.IsolatedAsyncioTestCase):
    async def test_timeout_is_recorded_and_other_trials_can_finish(self):
        from harbor.trial.trial import Trial

        async def hang():
            await asyncio.Event().wait()

        async def make_trial(hang_phase):
            trial = SimpleNamespace(
                config=SimpleNamespace(trial_name=hang_phase, install_only=False),
                logger=SimpleNamespace(debug=lambda _: None),
                _init_result=lambda: None,
                _emit=AsyncMock(),
                _prepare=AsyncMock(side_effect=hang if hang_phase == "setup" else None),
                _run=AsyncMock(side_effect=hang if hang_phase == "execution" else None),
                _recover_outputs=AsyncMock(),
                _finalize=AsyncMock(),
                _close_logger_handler=lambda: None,
                result=SimpleNamespace(error=None),
            )
            trial._record_exception = lambda error: setattr(trial.result, "error", error)
            return trial

        create = solver.with_validation_timeout(make_trial, 0.01)
        setup, execution, fast = [
            await create(phase) for phase in ("setup", "execution", "fast")
        ]
        await asyncio.gather(*(Trial.run(trial) for trial in (setup, execution, fast)))
        for trial in (setup, execution):
            self.assertIsInstance(trial.result.error, solver.ValidationTaskTimeoutError)
            trial._recover_outputs.assert_awaited_once()
        self.assertIsNone(fast.result.error)
        for trial in (setup, execution, fast):
            trial._finalize.assert_awaited_once()


class SolverSelectionTests(unittest.TestCase):
    def test_default_and_explicit_claude(self):
        with patch.dict(os.environ, {}, clear=True):
            default = solver.selected_solver()
            self.assertEqual(default.model, solver.VULTR_FREE_MODEL)
            self.assertEqual(default.concurrency, 4)
            self.assertEqual(default.harbor_model, "openai/qwen3.8-flash-next:free")
            with self.assertRaisesRegex(ValueError, "Set VULTR_INFERENCE_API_KEY"):
                default.api_key()
            os.environ["HARBOR_MODEL"] = solver.CLAUDE_MODEL
            claude = solver.selected_solver()
            self.assertEqual(claude.harbor_flags(), ["-m", solver.CLAUDE_MODEL])
            self.assertEqual(claude.concurrency, 50)
            self.assertIsNone(claude.api_key())

    def test_harbor_launch_keeps_vultr_key_out_of_arguments(self):
        with (
            patch.dict(os.environ, {"VULTR_INFERENCE_API_KEY": "example-secret"}, clear=True),
            patch.object(sys, "argv", ["solver", "", "-i", "extract-elf"]),
            patch("harbor.cli.main.app") as app,
            patch("litellm.acompletion", new_callable=AsyncMock),
        ):
            self.assertEqual(solver.main(), 0)

        args = app.call_args.kwargs["args"]
        self.assertIn("openai/qwen3.8-flash-next:free", args)
        self.assertIn(f"api_base={solver.VULTR_API_BASE}", args)
        self.assertEqual(args[args.index("-n") + 1], "4")
        self.assertNotIn("example-secret", " ".join(args))


class VultrCompletionTests(unittest.IsolatedAsyncioTestCase):
    async def test_text_tool_and_image_calls_share_route_and_spacing(self):
        loop = asyncio.get_running_loop()
        starts = []

        async def send(*args, **kwargs):
            starts.append(loop.time())

        provider = AsyncMock(side_effect=send)
        vultr = solver.Solver(solver.VULTR_FREE_MODEL)
        with patch.object(solver, "FREE_REQUEST_INTERVAL", 0.02):
            complete = solver.vultr_completion(provider, vultr, "vultr-key")
            await asyncio.gather(
                complete(model=vultr.harbor_model, messages=[{"content": "Hello"}]),
                complete(model=vultr.harbor_model, tools=[{"type": "function"}]),
                complete(
                    model=vultr.harbor_model,
                    messages=[{"content": [{"type": "image_url"}]}],
                ),
            )

        self.assertEqual(len(starts), 3)
        for first, second in zip(starts, starts[1:]):
            self.assertGreaterEqual(second - first, 0.019)
        for call in provider.await_args_list:
            self.assertEqual(call.kwargs["api_base"], solver.VULTR_API_BASE)
            self.assertEqual(call.kwargs["api_key"], "vultr-key")
            self.assertEqual(call.kwargs["max_retries"], 0)
            self.assertEqual(call.kwargs["num_retries"], 0)
        await complete(model=solver.CLAUDE_MODEL)
        provider.assert_awaited_with(solver.CLAUDE_MODEL)

    async def test_cap_and_release_after_cancellation(self):
        four_started = asyncio.Event()
        fifth_started = asyncio.Event()
        starts = 0

        async def send(*args, **kwargs):
            nonlocal starts
            starts += 1
            if starts == 4:
                four_started.set()
            if starts == 5:
                fifth_started.set()
            await asyncio.Event().wait()

        vultr = solver.Solver(solver.VULTR_FREE_MODEL)
        with patch.object(solver, "FREE_REQUEST_INTERVAL", 0):
            complete = solver.vultr_completion(send, vultr, "vultr-key")
            tasks = [asyncio.create_task(complete(vultr.harbor_model)) for _ in range(5)]
            try:
                await asyncio.wait_for(four_started.wait(), 1)
                self.assertEqual(starts, 4)
                tasks[0].cancel()
                await asyncio.wait_for(fifth_started.wait(), 1)
            finally:
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)

    async def test_retry_after_delays_other_requests(self):
        vultr = solver.Solver(solver.VULTR_FREE_MODEL)
        error = RateLimitError("Try again", llm_provider="openai", model=vultr.harbor_model)
        error.response.headers["Retry-After"] = "0.05"
        provider = AsyncMock(side_effect=[error, "second request", "retry"])
        with patch.object(solver, "FREE_REQUEST_INTERVAL", 0):
            complete = solver.vultr_completion(provider, vultr, "vultr-key")
            now = asyncio.get_running_loop().time
            start = now()
            with self.assertRaises(RateLimitError):
                await complete(vultr.harbor_model)
            self.assertEqual(await complete(vultr.harbor_model), "second request")
            self.assertGreaterEqual(now() - start, 0.049)
            self.assertEqual(await complete(vultr.harbor_model), "retry")

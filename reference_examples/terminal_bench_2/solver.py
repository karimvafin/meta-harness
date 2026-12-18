"""Solver selection and Vultr request pacing for a Harbor invocation."""

import asyncio
import json
import math
import os
import sys
from dataclasses import dataclass
from functools import wraps


VULTR_FREE_MODEL = "vultr/qwen3.8-flash-next:free"
CLAUDE_MODEL = "anthropic/claude-opus-4-6"
VULTR_API_BASE = "https://api.vultrinference.com/v1"
FREE_CONCURRENCY = 4
FREE_REQUEST_INTERVAL = 2.1


class SolverConfigurationError(ValueError):
    """A solver setting needs to be corrected before launch."""


@dataclass(frozen=True)
class Solver:
    model: str

    @property
    def api_base(self):
        return VULTR_API_BASE if self.model.startswith("vultr/") else None

    @property
    def harbor_model(self):
        if self.api_base:
            return "openai/" + self.model.removeprefix("vultr/")
        return self.model

    @property
    def concurrency(self):
        return FREE_CONCURRENCY if self.model == VULTR_FREE_MODEL else 50

    def api_key(self):
        if self.api_base:
            key = os.environ.get("VULTR_INFERENCE_API_KEY", "").strip()
            if not key:
                raise SolverConfigurationError(
                    "Set VULTR_INFERENCE_API_KEY to use Vultr Inference."
                )
            return key
        return None

    def harbor_flags(self):
        flags = ["-m", self.harbor_model]
        if self.api_base:
            flags += ["--ak", f"api_base={self.api_base}"]
        if self.model == VULTR_FREE_MODEL:
            info = {
                "litellm_provider": "openai",
                "mode": "chat",
                "max_input_tokens": 262144,
                "max_output_tokens": 262144,
                "supports_function_calling": True,
                "supports_vision": True,
                "input_cost_per_token": 0,
                "output_cost_per_token": 0,
            }
            flags += ["--ak", f"model_info={json.dumps(info)}"]
        return flags


def selected_solver():
    return Solver(os.environ.get("HARBOR_MODEL") or VULTR_FREE_MODEL)


class VultrRequestLimiter:
    def __init__(self):
        self.slots = asyncio.Semaphore(FREE_CONCURRENCY)
        self.schedule = asyncio.Lock()
        self.next_start = 0.0

    async def wait_for_start(self):
        loop = asyncio.get_running_loop()
        while True:
            async with self.schedule:
                now = loop.time()
                delay = self.next_start - now
                if delay <= 0:
                    self.next_start = now + FREE_REQUEST_INTERVAL
                    return
            await asyncio.sleep(delay)

    async def defer(self, error):
        response = getattr(error, "response", None)
        headers = getattr(response, "headers", {})
        retry_after = headers.get("Retry-After")
        if retry_after is None:
            headers = getattr(error.__context__, "headers", None) or {}
            retry_after = headers.get("Retry-After")
        try:
            seconds = float(retry_after)
        except (TypeError, ValueError):
            return
        if math.isfinite(seconds) and seconds > 0:
            deadline = asyncio.get_running_loop().time() + seconds
            async with self.schedule:
                self.next_start = max(self.next_start, deadline)


def vultr_completion(completion, solver, api_key):
    from litellm import RateLimitError

    limiter = VultrRequestLimiter() if solver.model == VULTR_FREE_MODEL else None

    @wraps(completion)
    async def complete(model, *args, **kwargs):
        if model != solver.harbor_model:
            return await completion(model, *args, **kwargs)

        kwargs.pop("base_url", None)
        kwargs.update(api_key=api_key, api_base=solver.api_base)
        if limiter is None:
            return await completion(model, *args, **kwargs)

        # Harbor and KIRA retry outside this call, so each attempt gets a slot.
        kwargs.update(max_retries=0, num_retries=0)
        async with limiter.slots:
            await limiter.wait_for_start()
            try:
                return await completion(model, *args, **kwargs)
            except RateLimitError as error:
                await limiter.defer(error)
                raise

    return complete


def main():
    concurrency, *harbor_args = sys.argv[1:]
    solver = selected_solver()
    try:
        api_key = solver.api_key()
    except SolverConfigurationError as error:
        print(error, file=sys.stderr)
        return 1

    concurrency = concurrency or str(solver.concurrency)
    print(f"model:       {solver.model}", flush=True)
    print(f"concurrent:  {concurrency}", flush=True)
    args = ["run", *solver.harbor_flags(), "-n", concurrency, *harbor_args]

    if solver.api_base:
        import litellm

        litellm.acompletion = vultr_completion(litellm.acompletion, solver, api_key)

    from harbor.cli.main import app

    app(args=args, prog_name="harbor")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

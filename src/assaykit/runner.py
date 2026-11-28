"""Async orchestration: every case x provider x repeat, with bounded concurrency and retries."""

from __future__ import annotations

import asyncio
import random
import time
from collections.abc import Mapping
from dataclasses import dataclass

from assaykit.assertions.registry import evaluate
from assaykit.config import resolve_repeats, resolve_temperature
from assaykit.models import (
    AssertionResult,
    Case,
    CaseResult,
    CompletionRequest,
    CompletionResponse,
    Defaults,
    Message,
    RunSummary,
    Suite,
)
from assaykit.providers.base import Provider, ProviderError, TransientProviderError
from assaykit.providers.registry import parse_provider_id


@dataclass
class RunConfig:
    concurrency: int = 4
    retries: int = 2
    backoff_seconds: float = 1.0
    repeat: int | None = None


def build_messages(case: Case, defaults: Defaults) -> list[Message]:
    """A string input gets the default system prompt; a conversation is sent as written."""
    if not isinstance(case.input, str):
        return list(case.input)
    messages = []
    system = case.system if case.system is not None else defaults.system_prompt
    if system:
        messages.append(Message(role="system", content=system))
    messages.append(Message(role="user", content=case.input))
    return messages


def redact(text: str, secrets: list[str | None]) -> str:
    for secret in secrets:
        if secret:
            text = text.replace(secret, "***")
    return text


class Runner:
    def __init__(
        self,
        providers: Mapping[str, Provider],
        config: RunConfig | None = None,
        *,
        sleep=asyncio.sleep,
    ) -> None:
        self.providers = providers
        self.config = config or RunConfig()
        self._sleep = sleep

    async def run(self, suite: Suite) -> RunSummary:
        started = time.perf_counter()
        repeats = self.config.repeat or resolve_repeats(suite)
        temperature = resolve_temperature(suite)
        semaphore = asyncio.Semaphore(self.config.concurrency)
        secrets = [provider.api_key for provider in self.providers.values()]

        jobs = [
            (case, provider_id, repeat_index)
            for case in suite.cases
            for provider_id in suite.providers
            for repeat_index in range(repeats)
        ]
        results = await asyncio.gather(
            *(
                self._execute(
                    suite, case, provider_id, repeat_index, temperature, semaphore, secrets
                )
                for case, provider_id, repeat_index in jobs
            )
        )
        duration_ms = (time.perf_counter() - started) * 1000
        return RunSummary(suite_name=suite.name, results=list(results), duration_ms=duration_ms)

    async def _execute(
        self,
        suite: Suite,
        case: Case,
        provider_id: str,
        repeat_index: int,
        temperature: float,
        semaphore: asyncio.Semaphore,
        secrets: list[str | None],
    ) -> CaseResult:
        provider = self.providers[provider_id]
        _, model = parse_provider_id(provider_id)
        request = CompletionRequest(
            model=model,
            messages=build_messages(case, suite.defaults),
            temperature=temperature,
            max_tokens=suite.defaults.max_tokens,
        )
        async with semaphore:
            response, error = await self._call_with_retries(provider, request)

        if response is None:
            return CaseResult(
                case_id=case.id,
                provider=provider_id,
                repeat_index=repeat_index,
                passed=False,
                error=redact(error or "unknown error", secrets),
            )
        assertions: list[AssertionResult] = [evaluate(spec, response) for spec in case.assertions]
        return CaseResult(
            case_id=case.id,
            provider=provider_id,
            repeat_index=repeat_index,
            passed=all(item.passed for item in assertions),
            output=response.text,
            latency_ms=response.latency_ms,
            usage=response.usage,
            cost_usd=response.cost_usd,
            assertions=assertions,
        )

    async def _call_with_retries(
        self, provider: Provider, request: CompletionRequest
    ) -> tuple[CompletionResponse | None, str | None]:
        last_error: Exception | None = None
        attempts = self.config.retries + 1
        for attempt in range(attempts):
            try:
                return await provider.complete(request), None
            except TransientProviderError as e:
                last_error = e
            except ProviderError as e:
                return None, str(e)
            if attempt < attempts - 1:
                delay = self.config.backoff_seconds * 2**attempt
                await self._sleep(delay + random.uniform(0, delay / 4))
        attempts_text = "attempt" if attempts == 1 else "attempts"
        return None, f"failed after {attempts} {attempts_text}: {last_error}"

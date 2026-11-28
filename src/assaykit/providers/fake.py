"""A scripted provider for tests and keyless demos. It never touches the network."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import ClassVar

import httpx

from assaykit.models import CompletionRequest, Usage
from assaykit.providers.base import Provider, TransientProviderError

Script = Mapping[str, str] | Callable[[CompletionRequest], str]


def _last_user_message(request: CompletionRequest) -> str:
    for message in reversed(request.messages):
        if message.role == "user":
            return message.content
    return ""


class FakeProvider(Provider):
    """Echoes the last user message, unless a script answers it first.

    script: a mapping from user input to output, or a function producing the output.
    failures: how many calls fail with a transient error before succeeding.
    """

    name: ClassVar[str] = "fake"

    def __init__(
        self,
        *,
        script: Script | None = None,
        failures: int = 0,
        model_cost: tuple[float, float] | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = 60.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        super().__init__(api_key=api_key, base_url=base_url, timeout=timeout, transport=transport)
        self.model_cost = model_cost
        self.script = script
        self.failures_left = failures
        self.calls = 0

    async def _call(self, request: CompletionRequest) -> tuple[str, Usage]:
        self.calls += 1
        if self.failures_left > 0:
            self.failures_left -= 1
            raise TransientProviderError("fake provider: transient failure")
        text = self._answer(request)
        return text, Usage(
            input_tokens=len(_last_user_message(request)) // 4, output_tokens=len(text) // 4
        )

    def _answer(self, request: CompletionRequest) -> str:
        prompt = _last_user_message(request)
        if isinstance(self.script, Mapping):
            if prompt in self.script:
                return self.script[prompt]
        elif callable(self.script):
            return self.script(request)
        return f"{request.model} says: {prompt}"

    def estimate_cost(self, model: str, usage: Usage) -> float:
        if self.model_cost is None:
            return 0.0
        return (
            usage.input_tokens * self.model_cost[0] + usage.output_tokens * self.model_cost[1]
        ) / 1_000_000

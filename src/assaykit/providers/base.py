"""Provider interface shared by every model adapter."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import ClassVar

import httpx

from assaykit.models import CompletionRequest, CompletionResponse, Usage
from assaykit.pricing import price

RETRYABLE_STATUS = {408, 409, 429}


class ProviderError(Exception):
    """A provider call failed and retrying will not help (bad key, bad request, ...)."""


class TransientProviderError(ProviderError):
    """A provider call failed in a way that may succeed on retry."""


class Provider(ABC):
    name: ClassVar[str] = ""
    default_base_url: ClassVar[str] = ""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = 60.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.api_key = api_key
        self._client = httpx.AsyncClient(
            base_url=base_url or self.default_base_url, timeout=timeout, transport=transport
        )

    async def complete(self, request: CompletionRequest) -> CompletionResponse:
        started = time.perf_counter()
        text, usage = await self._call(request)
        latency_ms = (time.perf_counter() - started) * 1000
        return CompletionResponse(
            text=text,
            usage=usage,
            latency_ms=latency_ms,
            cost_usd=self.estimate_cost(request.model, usage),
        )

    @abstractmethod
    async def _call(self, request: CompletionRequest) -> tuple[str, Usage]: ...

    def estimate_cost(self, model: str, usage: Usage) -> float:
        rates = price(self.name, model)
        if rates is None:
            return 0.0
        return (usage.input_tokens * rates[0] + usage.output_tokens * rates[1]) / 1_000_000

    def _headers(self) -> Mapping[str, str]:
        return {}

    async def _post(self, path: str, payload: Mapping[str, object]) -> httpx.Response:
        try:
            response = await self._client.post(path, json=payload, headers=self._headers())
        except httpx.TimeoutException as e:
            raise TransientProviderError(f"{self.name} request timed out") from e
        except httpx.HTTPError as e:
            raise TransientProviderError(f"{self.name} network error: {type(e).__name__}") from e
        _raise_for_status(self.name, response)
        return response

    async def aclose(self) -> None:
        await self._client.aclose()


def _raise_for_status(name: str, response: httpx.Response) -> None:
    status = response.status_code
    if status < 400:
        return
    message = f"{name} API returned HTTP {status}: {response.text.strip()[:300]}"
    if status in RETRYABLE_STATUS or status >= 500:
        raise TransientProviderError(message)
    raise ProviderError(message)

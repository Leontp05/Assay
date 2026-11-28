"""Anthropic messages API."""

from __future__ import annotations

import httpx

from assaykit.models import CompletionRequest, Usage
from assaykit.providers.base import Provider, ProviderError

DEFAULT_MAX_TOKENS = 1024


class AnthropicProvider(Provider):
    name = "anthropic"
    default_base_url = "https://api.anthropic.com"
    api_version = "2023-06-01"

    def _headers(self) -> dict[str, str]:
        return {"x-api-key": self.api_key or "", "anthropic-version": self.api_version}

    async def _call(self, request: CompletionRequest) -> tuple[str, Usage]:
        system = "\n\n".join(m.content for m in request.messages if m.role == "system")
        payload: dict[str, object] = {
            "model": request.model,
            # Anthropic requires max_tokens; OpenAI-style providers treat it as optional.
            "max_tokens": request.max_tokens or DEFAULT_MAX_TOKENS,
            "temperature": request.temperature,
            "messages": [m.model_dump() for m in request.messages if m.role != "system"],
        }
        if system:
            payload["system"] = system
        response = await self._post("/v1/messages", payload)
        return self._parse(response)

    def _parse(self, response: httpx.Response) -> tuple[str, Usage]:
        try:
            data = response.json()
            text = data["content"][0]["text"]
            usage = data.get("usage") or {}
        except (ValueError, KeyError, IndexError, TypeError) as e:
            raise ProviderError(
                f"{self.name} returned an unexpected response: {response.text.strip()[:300]}"
            ) from e
        return text or "", Usage(
            input_tokens=usage.get("input_tokens", 0), output_tokens=usage.get("output_tokens", 0)
        )

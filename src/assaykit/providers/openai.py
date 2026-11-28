"""OpenAI chat completions, and anything that speaks the same API."""

from __future__ import annotations

import httpx

from assaykit.models import CompletionRequest, Usage
from assaykit.providers.base import Provider, ProviderError


class OpenAIProvider(Provider):
    name = "openai"
    default_base_url = "https://api.openai.com/v1"

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}

    async def _call(self, request: CompletionRequest) -> tuple[str, Usage]:
        payload: dict[str, object] = {
            "model": request.model,
            "messages": [message.model_dump() for message in request.messages],
            "temperature": request.temperature,
        }
        if request.max_tokens is not None:
            payload["max_tokens"] = request.max_tokens
        response = await self._post("/chat/completions", payload)
        return self._parse(response)

    def _parse(self, response: httpx.Response) -> tuple[str, Usage]:
        try:
            data = response.json()
            text = data["choices"][0]["message"]["content"]
            usage = data.get("usage") or {}
        except (ValueError, KeyError, IndexError, TypeError) as e:
            raise ProviderError(
                f"{self.name} returned an unexpected response: {response.text.strip()[:300]}"
            ) from e
        return text or "", Usage(
            input_tokens=usage.get("prompt_tokens", 0),
            output_tokens=usage.get("completion_tokens", 0),
        )

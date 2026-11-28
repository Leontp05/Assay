"""Turn `provider:model` ids into ready-to-use adapters."""

from __future__ import annotations

import os
from collections.abc import Mapping

import httpx

from assaykit.providers.anthropic import AnthropicProvider
from assaykit.providers.base import Provider, ProviderError
from assaykit.providers.fake import FakeProvider
from assaykit.providers.ollama import OllamaProvider
from assaykit.providers.openai import OpenAIProvider

# provider name -> (class, environment variable holding its key, optional base-url variable)
BUILTINS: dict[str, tuple[type[Provider], str | None, str | None]] = {
    "openai": (OpenAIProvider, "OPENAI_API_KEY", "OPENAI_BASE_URL"),
    "anthropic": (AnthropicProvider, "ANTHROPIC_API_KEY", "ANTHROPIC_BASE_URL"),
    "ollama": (OllamaProvider, None, "OLLAMA_BASE_URL"),
    "fake": (FakeProvider, None, None),
}


def parse_provider_id(provider_id: str) -> tuple[str, str]:
    """Split "openai:gpt-4o-mini" into ("openai", "gpt-4o-mini")."""
    name, separator, model = provider_id.partition(":")
    if not separator or not name.strip() or not model.strip():
        raise ProviderError(
            f"invalid provider id {provider_id!r}; expected the form provider:model "
            f"(one of: {', '.join(sorted(BUILTINS))})"
        )
    return name.strip(), model.strip()


def create_provider(
    provider_id: str,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
    env: Mapping[str, str] | None = None,
    timeout: float = 60.0,
) -> Provider:
    env = os.environ if env is None else env
    name, _ = parse_provider_id(provider_id)
    if name not in BUILTINS:
        raise ProviderError(
            f"unknown provider {name!r}; known providers: {', '.join(sorted(BUILTINS))}"
        )
    provider_class, key_env, base_url_env = BUILTINS[name]

    api_key = env.get(key_env) if key_env else None
    if key_env and not api_key:
        raise ProviderError(f"{key_env} is not set; it is required for provider {name!r}")

    # base_url or transport of None mean "use the provider's default" in Provider.__init__.
    base_url = env.get(base_url_env) if base_url_env else None
    return provider_class(api_key=api_key, base_url=base_url, timeout=timeout, transport=transport)

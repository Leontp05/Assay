from __future__ import annotations

import json

import httpx
import pytest

from assaykit.models import CompletionRequest, Message, Usage
from assaykit.providers.anthropic import DEFAULT_MAX_TOKENS, AnthropicProvider
from assaykit.providers.base import ProviderError, TransientProviderError
from assaykit.providers.fake import FakeProvider
from assaykit.providers.ollama import OllamaProvider
from assaykit.providers.openai import OpenAIProvider
from assaykit.providers.registry import create_provider, parse_provider_id


def request() -> CompletionRequest:
    return CompletionRequest(
        model="m",
        messages=[Message(role="system", content="Be terse."), Message(role="user", content="hi")],
        temperature=0.2,
        max_tokens=50,
    )


def client_with(handler) -> httpx.MockTransport:
    return httpx.MockTransport(handler)


async def test_openai_request_shape_and_parsing() -> None:
    seen: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "Hello!"}}],
                "usage": {"prompt_tokens": 1000, "completion_tokens": 500},
            },
        )

    provider = OpenAIProvider(api_key="sk-test", transport=client_with(handler))
    response = await provider.complete(request())
    await provider.aclose()

    assert response.text == "Hello!"
    assert response.usage == Usage(input_tokens=1000, output_tokens=500)
    assert seen[0].url.path == "/v1/chat/completions"
    assert seen[0].headers["authorization"] == "Bearer sk-test"
    body = json.loads(seen[0].content)
    assert body["model"] == "m"
    assert body["temperature"] == 0.2
    assert body["max_tokens"] == 50
    assert body["messages"][0] == {"role": "system", "content": "Be terse."}


async def test_openai_cost_uses_the_price_table() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "x"}}],
                "usage": {"prompt_tokens": 1_000_000, "completion_tokens": 1_000_000},
            },
        )

    provider = OpenAIProvider(api_key="k", transport=client_with(handler))
    response = await provider.complete(request().model_copy(update={"model": "gpt-4o-mini"}))
    await provider.aclose()
    assert response.cost_usd == pytest.approx(0.75)


async def test_unpriced_model_costs_zero() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "x"}}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 5},
            },
        )

    provider = OpenAIProvider(api_key="k", transport=client_with(handler))
    response = await provider.complete(request())
    await provider.aclose()
    assert response.cost_usd == 0.0


async def test_anthropic_request_shape_and_parsing() -> None:
    seen: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return httpx.Response(
            200,
            json={
                "content": [{"type": "text", "text": "Hi."}],
                "usage": {"input_tokens": 12, "output_tokens": 3},
            },
        )

    provider = AnthropicProvider(api_key="ak-test", transport=client_with(handler))
    response = await provider.complete(request())
    await provider.aclose()

    assert response.text == "Hi."
    assert response.usage == Usage(input_tokens=12, output_tokens=3)
    assert seen[0].url.path == "/v1/messages"
    assert seen[0].headers["x-api-key"] == "ak-test"
    assert seen[0].headers["anthropic-version"] == "2023-06-01"
    body = json.loads(seen[0].content)
    assert body["system"] == "Be terse."
    assert body["messages"] == [{"role": "user", "content": "hi"}]
    assert body["max_tokens"] == 50


async def test_anthropic_supplies_max_tokens_when_unset() -> None:
    bodies: list[dict] = []

    def handler(req: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(req.content))
        return httpx.Response(200, json={"content": [{"text": "x"}], "usage": {}})

    provider = AnthropicProvider(api_key="k", transport=client_with(handler))
    await provider.complete(request().model_copy(update={"max_tokens": None}))
    await provider.aclose()
    assert bodies[0]["max_tokens"] == DEFAULT_MAX_TOKENS


@pytest.mark.parametrize("status", [429, 500, 503, 408])
async def test_retryable_statuses_raise_transient_errors(status: int) -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(status, json={"error": "busy"})

    provider = OpenAIProvider(api_key="k", transport=client_with(handler))
    with pytest.raises(TransientProviderError):
        await provider.complete(request())
    await provider.aclose()


@pytest.mark.parametrize("status", [400, 401, 403, 404])
async def test_permanent_statuses_raise_provider_errors(status: int) -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(status, json={"error": "nope"})

    provider = OpenAIProvider(api_key="k", transport=client_with(handler))
    with pytest.raises(ProviderError) as info:
        await provider.complete(request())
    await provider.aclose()
    assert not isinstance(info.value, TransientProviderError)


async def test_malformed_response_is_a_permanent_error() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="<html>not json</html>")

    provider = OpenAIProvider(api_key="k", transport=client_with(handler))
    with pytest.raises(ProviderError, match="unexpected response"):
        await provider.complete(request())
    await provider.aclose()


async def test_ollama_needs_no_key_and_targets_localhost() -> None:
    seen: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    provider = OllamaProvider(transport=client_with(handler))
    await provider.complete(request())
    await provider.aclose()
    assert seen[0].url.host == "localhost"
    assert "authorization" not in seen[0].headers


def test_ollama_provider_cost_is_zero() -> None:
    assert (
        OllamaProvider().estimate_cost("llama3.1", Usage(input_tokens=10, output_tokens=10)) == 0.0
    )


def test_parse_provider_id() -> None:
    assert parse_provider_id("openai:gpt-4o-mini") == ("openai", "gpt-4o-mini")
    for bad in ["gpt-4o-mini", "openai:", ":model", "openai"]:
        with pytest.raises(ProviderError):
            parse_provider_id(bad)


def test_registry_builds_the_right_provider_and_reads_its_key() -> None:
    openai = create_provider(
        "openai:x", env={"OPENAI_API_KEY": "sk-1", "OPENAI_BASE_URL": "https://gw.example/v1"}
    )
    assert isinstance(openai, OpenAIProvider)
    assert openai.api_key == "sk-1"
    assert str(openai._client.base_url).rstrip("/") == "https://gw.example/v1"

    anthropic = create_provider("anthropic:y", env={"ANTHROPIC_API_KEY": "ak-1"})
    assert isinstance(anthropic, AnthropicProvider)
    assert str(anthropic._client.base_url).rstrip("/") == "https://api.anthropic.com"

    ollama = create_provider("ollama:llama3.1", env={})
    assert isinstance(ollama, OllamaProvider)

    fake = create_provider("fake:echo", env={})
    assert isinstance(fake, FakeProvider)


def test_registry_refuses_to_build_a_provider_without_its_key() -> None:
    with pytest.raises(ProviderError, match="OPENAI_API_KEY"):
        create_provider("openai:gpt-4o-mini", env={})


def test_registry_rejects_unknown_providers() -> None:
    with pytest.raises(ProviderError, match="unknown provider"):
        create_provider("nope:m", env={})


async def test_fake_provider_scripts_and_failures() -> None:
    provider = FakeProvider(script={"hi": "scripted"}, failures=1)
    with pytest.raises(TransientProviderError):
        await provider.complete(request())
    assert (await provider.complete(request())).text == "scripted"
    other = request().model_copy(update={"messages": [Message(role="user", content="other")]})
    assert (await provider.complete(other)).text == "m says: other"

"""Ollama: local models through its OpenAI-compatible endpoint. Needs no API key."""

from __future__ import annotations

from assaykit.providers.openai import OpenAIProvider


class OllamaProvider(OpenAIProvider):
    name = "ollama"
    default_base_url = "http://localhost:11434/v1"

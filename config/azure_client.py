# config/azure_client.py
"""
Azure AI Foundry client wrapper.
Reads credentials from config/config.yaml and exposes a single `chat()` helper.
"""

from __future__ import annotations
import os
import yaml
from pathlib import Path
from openai import AzureOpenAI
from tenacity import retry, wait_exponential, stop_after_attempt

_CONFIG_PATH = Path(__file__).parent / "config.yaml"
_client: AzureOpenAI | None = None
_config: dict | None = None


def load_config() -> dict:
    global _config
    if _config is None:
        if not _CONFIG_PATH.exists():
            raise FileNotFoundError(
                f"Config file not found: {_CONFIG_PATH}\n"
                "Copy config/config.example.yaml to config/config.yaml and fill in your credentials."
            )
        with open(_CONFIG_PATH) as f:
            _config = yaml.safe_load(f)
    return _config


def get_client() -> AzureOpenAI:
    global _client
    if _client is None:
        cfg = load_config()["azure"]
        _client = AzureOpenAI(
            azure_endpoint=cfg["endpoint"],
            api_key=cfg.get("api_key") or os.environ.get("AZURE_OPENAI_API_KEY", ""),
            api_version=cfg.get("api_version", "2024-12-01-preview"),
        )
    return _client


@retry(wait=wait_exponential(multiplier=1, min=2, max=20), stop=stop_after_attempt(4))
def chat(
    deployment: str,
    messages: list[dict],
    temperature: float = 0.2,
    max_tokens: int = 1024,
    response_format: dict | None = None,
) -> str:
    """
    Send a chat completion request to Azure AI Foundry.
    Returns the assistant message content as a string.
    """
    kwargs: dict = dict(
        model=deployment,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    if response_format:
        kwargs["response_format"] = response_format
    resp = get_client().chat.completions.create(**kwargs)
    return resp.choices[0].message.content or ""

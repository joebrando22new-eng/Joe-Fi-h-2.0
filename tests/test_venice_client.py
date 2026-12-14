"""Unit tests for the OpenAI-compatible Venice AI client."""

from __future__ import annotations

import io
import json
from pathlib import Path
from unittest import mock

import pytest

from tools.venice_client import (
    DEFAULT_VENICE_BASE_URL,
    DEFAULT_VENICE_MODEL,
    VeniceClient,
    load_dotenv,
)


def test_load_dotenv_reads_values_without_overwriting_existing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        '# comment\nVENICE_API_KEY="test_key_from_file"\nVENICE_MODEL=zai-org-glm-5-2\n',
        encoding="utf-8",
    )
    monkeypatch.delenv("VENICE_API_KEY", raising=False)
    monkeypatch.setenv("VENICE_MODEL", "preexisting-model")

    loaded = load_dotenv(env_file)
    assert loaded == env_file

    client = VeniceClient(env_path=env_file)
    assert client.base_url == DEFAULT_VENICE_BASE_URL
    assert client.model == "preexisting-model"
    assert "test_key_from_file" not in repr(client)


def test_client_fails_closed_when_api_key_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VENICE_API_KEY", raising=False)
    empty_env = tmp_path / ".env"
    empty_env.write_text("", encoding="utf-8")

    with pytest.raises(ValueError, match="VENICE_API_KEY"):
        VeniceClient(env_path=empty_env)


def test_chat_completions_sends_openai_compatible_request(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VENICE_API_KEY", raising=False)
    monkeypatch.delenv("VENICE_BASE_URL", raising=False)
    monkeypatch.delenv("VENICE_MODEL", raising=False)

    env_file = tmp_path / ".env"
    env_file.write_text(
        "VENICE_API_KEY=dummy_test_key\n"
        "VENICE_BASE_URL=https://api.venice.ai/api/v1\n"
        "VENICE_MODEL=zai-org-glm-5-2\n",
        encoding="utf-8",
    )

    captured: dict[str, object] = {}

    class _FakeResponse:
        def __init__(self, payload: dict[str, object]) -> None:
            self._buf = io.BytesIO(json.dumps(payload).encode("utf-8"))

        def read(self) -> bytes:
            return self._buf.read()

        def __enter__(self) -> _FakeResponse:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    def _fake_urlopen(req, timeout=None):
        captured["url"] = req.full_url
        captured["auth"] = req.get_header("Authorization")
        captured["body"] = json.loads(req.data.decode("utf-8"))
        captured["timeout"] = timeout
        return _FakeResponse(
            {
                "id": "chatcmpl-test",
                "choices": [{"message": {"role": "assistant", "content": "Venice API connected."}}],
            }
        )

    client = VeniceClient(env_path=env_file)
    with mock.patch("urllib.request.urlopen", side_effect=_fake_urlopen):
        reply = client.chat("Ping")

    assert reply == "Venice API connected."
    assert captured["url"] == f"{DEFAULT_VENICE_BASE_URL}/chat/completions"
    assert captured["auth"] == "Bearer dummy_test_key"
    assert captured["body"]["model"] == DEFAULT_VENICE_MODEL
    assert captured["body"]["messages"] == [{"role": "user", "content": "Ping"}]

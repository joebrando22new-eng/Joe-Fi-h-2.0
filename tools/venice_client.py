"""OpenAI-compatible Venice AI API client and CLI smoke test.

Reads ``VENICE_API_KEY`` (and optional ``VENICE_BASE_URL`` / ``VENICE_MODEL``)
from the environment or a local gitignored ``.env`` file without requiring
third-party packages.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

DEFAULT_VENICE_BASE_URL = "https://api.venice.ai/api/v1"
DEFAULT_VENICE_MODEL = "zai-org-glm-5-2"
REPO_ROOT = Path(__file__).resolve().parent.parent


def load_dotenv(env_path: Path | str | None = None, *, override: bool = False) -> Path | None:
    """Load KEY=VALUE pairs from a ``.env`` file into ``os.environ``.

    Existing environment variables are preserved unless ``override=True``.
    Returns the loaded path if the file existed, otherwise ``None``.
    """
    candidate = Path(env_path) if env_path is not None else REPO_ROOT / ".env"
    if not candidate.is_file():
        return None

    for raw_line in candidate.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key:
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if override or key not in os.environ or not os.environ[key].strip():
            os.environ[key] = value
    return candidate


class VeniceClient:
    """Minimal OpenAI-compatible HTTP client targeting the Venice AI API."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        timeout: float = 30.0,
        env_path: Path | str | None = None,
    ) -> None:
        if api_key is None or base_url is None or model is None:
            load_dotenv(env_path)

        resolved_key = (api_key if api_key is not None else os.environ.get("VENICE_API_KEY", "")).strip()
        if not resolved_key:
            raise ValueError(
                "VENICE_API_KEY is not set. Add it to your gitignored .env file or export it in the environment."
            )

        resolved_base = (
            base_url
            if base_url is not None
            else os.environ.get("VENICE_BASE_URL", DEFAULT_VENICE_BASE_URL)
        ).strip()
        resolved_model = (
            model
            if model is not None
            else os.environ.get("VENICE_MODEL", DEFAULT_VENICE_MODEL)
        ).strip()

        self._api_key = resolved_key
        self.base_url = (resolved_base or DEFAULT_VENICE_BASE_URL).rstrip("/")
        self.model = resolved_model or DEFAULT_VENICE_MODEL
        self.timeout = timeout

    def __repr__(self) -> str:
        return f"VeniceClient(base_url={self.base_url!r}, model={self.model!r}, api_key='***')"

    def chat_completions(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Call the OpenAI-compatible ``POST /chat/completions`` endpoint."""
        payload: dict[str, Any] = {
            "model": (model or self.model).strip(),
            "messages": messages,
        }
        if temperature is not None:
            payload["temperature"] = temperature
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if extra_body:
            payload.update(extra_body)

        url = f"{self.base_url}/chat/completions"
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
                "User-Agent": "JoeFish-VeniceClient/1.0",
            },
            method="POST",
        )

        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                body = resp.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"Venice API HTTP {exc.code} at {url}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Failed to reach Venice API at {url}: {exc.reason}") from exc

        return json.loads(body)

    def chat(
        self,
        prompt: str,
        *,
        system: str | None = None,
        model: str | None = None,
        temperature: float | None = 0.2,
        max_tokens: int | None = 128,
    ) -> str:
        """Send a single user prompt and return the assistant's text reply."""
        messages: list[dict[str, Any]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        response = self.chat_completions(
            messages,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        choices = response.get("choices") or []
        if not choices:
            raise RuntimeError(f"Venice API returned no choices: {response}")
        message = choices[0].get("message") or {}
        content = message.get("content")
        return content.strip() if isinstance(content, str) else ""


def create_openai_client(
    *,
    api_key: str | None = None,
    base_url: str | None = None,
    env_path: Path | str | None = None,
) -> Any:
    """Optionally construct an ``openai.OpenAI`` client pointed at Venice AI.

    Requires the optional ``openai`` package to be installed.
    """
    load_dotenv(env_path)
    resolved_key = (api_key if api_key is not None else os.environ.get("VENICE_API_KEY", "")).strip()
    if not resolved_key:
        raise ValueError("VENICE_API_KEY is not set.")
    resolved_base = (
        base_url if base_url is not None else os.environ.get("VENICE_BASE_URL", DEFAULT_VENICE_BASE_URL)
    ).strip()

    from openai import OpenAI  # type: ignore[import-not-found]

    return OpenAI(api_key=resolved_key, base_url=resolved_base or DEFAULT_VENICE_BASE_URL)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run a Venice AI /chat/completions smoke test.")
    parser.add_argument(
        "--prompt",
        default="Reply with a short confirmation that the Venice AI API is connected.",
        help="User prompt to send to /chat/completions.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help=f"Venice model ID override (default: VENICE_MODEL or {DEFAULT_VENICE_MODEL}).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=64,
        help="Maximum tokens to request.",
    )
    args = parser.parse_args(argv)

    client = VeniceClient(model=args.model)
    reply = client.chat(args.prompt, max_tokens=args.max_tokens)
    print(f"Model: {client.model}")
    print(f"Base URL: {client.base_url}")
    print(f"Reply: {reply}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Example HTTP client for `prose serve`."""

from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path


def check_health(base_url: str) -> str:
    """Query `/health` on a `prose serve` server."""
    with urllib.request.urlopen(f"{base_url}/health", timeout=2.0) as resp:
        return str(resp.read().decode("utf-8"))


def format_via_http(
    base_url: str,
    text: str,
    *,
    file_type: str | None = None,
    algorithm: str = "optimal",
    min_tokens_per_line: int | None = None,
    max_tokens_per_line: int | None = None,
) -> str:
    """Send a formatting request to `POST /format` and return formatted text."""
    payload = {
        "text": text,
        "file_type": file_type,
        "algorithm": algorithm,
        "min_tokens_per_line": min_tokens_per_line,
        "max_tokens_per_line": max_tokens_per_line,
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/format",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30.0) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return str(body["text"])


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the HTTP client example."""
    parser = argparse.ArgumentParser(description="Format text using a `prose serve` HTTP server.")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--file", type=Path, default=None, help="Input file to format.")
    parser.add_argument("--type", dest="file_type", type=str, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Check server health and print formatted text from `POST /format`."""
    args = parse_args(argv)
    base_url = f"http://{args.host}:{args.port}"
    status = check_health(base_url)
    print(f"Server health ({base_url}): {status}")

    if args.file is not None:
        text = args.file.read_text(encoding="utf-8")
        file_type = args.file_type or args.file.suffix.lstrip(".") or None
    else:
        text = "First clause here. Second clause here."
        file_type = args.file_type

    print(format_via_http(base_url, text, file_type=file_type))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

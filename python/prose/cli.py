"""Console entry point for the `prose` CLI."""

from __future__ import annotations

import sys

from ._native import run_cli


def main(argv: list[str] | None = None) -> int:
    """Run the `prose` CLI."""
    args = ["prose", *(sys.argv[1:] if argv is None else argv)]
    return run_cli(args)


if __name__ == "__main__":
    sys.exit(main())

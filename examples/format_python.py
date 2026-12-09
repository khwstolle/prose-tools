"""Format text or files via `prose.Formatter`."""

from __future__ import annotations

import argparse
from pathlib import Path

from prose import Formatter


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the formatting example."""
    parser = argparse.ArgumentParser(description="Format text or a file using prose.Formatter.")
    parser.add_argument("--file", type=Path, default=None, help="Document to format.")
    parser.add_argument("--type", dest="file_type", type=str, default=None, help="Override document type.")
    parser.add_argument("--model", type=str, default="small", help="Model path, alias, or Hugging Face ID.")
    parser.add_argument("--algorithm", type=str, default="optimal", help="Break algorithm (optimal/argmax).")
    parser.add_argument("--min-tokens", type=int, default=8, help="Target minimum tokens per line.")
    parser.add_argument("--max-tokens", type=int, default=10, help="Target maximum tokens per line.")
    parser.add_argument(
        "--inspect",
        action="store_true",
        help="Print token-level predictions for a sample sentence.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Load a formatting model and format a file or a sample paragraph."""
    args = parse_args(argv)
    formatter = Formatter(model=args.model)
    print(f"Loaded model architecture: {formatter.architecture}")

    if args.file is not None:
        formatted = formatter.format_file(
            str(args.file),
            file_type=args.file_type,
            algorithm=args.algorithm,
            min_tokens=args.min_tokens,
            max_tokens=args.max_tokens,
        )
    else:
        sample = (
            "The present book is intended, as far as possible, to give an exact insight into "
            "the theory of Relativity to those readers who are interested in the theory."
        )
        formatted = formatter.format_text(
            sample,
            file_type=args.file_type or "plaintext",
            algorithm=args.algorithm,
            min_tokens=args.min_tokens,
            max_tokens=args.max_tokens,
        )

    print(formatted)

    if args.inspect:
        print("\nToken predictions:")
        for pred in formatter.predict_tokens("First clause here, and second clause there."):
            print(f"  {pred.token:<14} {pred.label:<10} (id={pred.class_id})")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Module entry point for `python -m prose.train`."""

import sys

from .trainer import cli_main

if __name__ == "__main__":
    sys.exit(cli_main())

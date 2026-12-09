"""Format prose, predict line breaks, and train formatting models."""

from ._native import (
    Formatter,
    TokenPrediction,
    __version__,
    format_text,
    predict_tokens,
    resolve_model_dir,
    run_cli,
    serve,
)

__all__ = [
    "Formatter",
    "TokenPrediction",
    "__version__",
    "format_text",
    "predict_tokens",
    "resolve_model_dir",
    "run_cli",
    "serve",
]

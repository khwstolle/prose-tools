"""Training, evaluation, and model export utilities for `prose`."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS = {
    "DataCollatorForTokenClassificationWithTruncation": ".trainer",
    "ProseToolsDataBuilder": ".databuilder",
    "TrainingPreprocessor": ".preprocessing",
    "binary_metrics": ".metrics",
    "chunk_examples": ".dataset",
    "compute_metrics": ".metrics",
    "export_model": ".export",
    "init_dataset": ".trainer",
    "init_model": ".trainer",
    "parse_args": ".trainer",
    "process_dataset": ".dataset",
    "train": ".trainer",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = import_module(module_name, __name__)
    return getattr(module, name)

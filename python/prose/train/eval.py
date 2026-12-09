"""Evaluate trained checkpoints against reference line breaks."""

from __future__ import annotations

import argparse
import difflib
import glob
from pathlib import Path
from typing import Any

from .._native import Formatter
from .metrics import binary_metrics


def discover_checkpoints(pattern: str = "checkpoints/*/checkpoint-*") -> list[str]:
    """Return sorted checkpoint directories matching `pattern`."""
    return sorted(glob.glob(pattern))


def reconstruct_reference_and_input(
    item: dict[str, Any],
    mode_names: list[str] | None = None,
) -> tuple[str, str]:
    """Reconstruct reference line-broken text and unformatted input text from a dataset record."""
    names = mode_names or ["off", "space", "nospace"]
    flat = str(item["flat_lines"])
    ref_parts: list[str] = []
    in_parts: list[str] = []

    for (start, end), mode_val in zip(item["mode_offsets"], item["modes"], strict=True):
        mode = names[mode_val] if isinstance(mode_val, int) else str(mode_val)
        chunk = flat[start:end]
        if mode == "space":
            ref_parts.append(chunk.rstrip(" ") + "\n")
            in_parts.append(chunk)
        elif mode == "nospace":
            ref_parts.append(chunk + "\n")
            in_parts.append(chunk)
        else:
            stripped = chunk.removesuffix("[newline]")
            ref_parts.append(stripped)
            in_parts.append(stripped)

    reference = "".join(ref_parts).replace("[percent]", "\\%")
    plain_input = "".join(in_parts).replace("[percent]", "\\%")
    return reference, plain_input


def extract_word_breaks(text: str) -> tuple[list[str], set[int]]:
    """Split text into words and return word-boundary indices where line breaks occur."""
    words: list[str] = []
    breaks: set[int] = set()
    for line in text.splitlines():
        line_words = line.split()
        if not line_words:
            continue
        if words:
            breaks.add(len(words) - 1)
        words.extend(line_words)
    return words, breaks


def _score_word_breaks(
    ref_words: list[str],
    ref_breaks: set[int],
    pred_words: list[str],
    pred_breaks: set[int],
) -> tuple[int, int, int, int, bool]:
    if pred_words == ref_words:
        num_boundaries = max(0, len(ref_words) - 1)
        tp = len(pred_breaks & ref_breaks)
        fp = len(pred_breaks - ref_breaks)
        fn = len(ref_breaks - pred_breaks)
        tn = max(0, num_boundaries - tp - fp - fn)
        return tp, fp, fn, tn, True

    matcher = difflib.SequenceMatcher(a=ref_words, b=pred_words, autojunk=False)
    pred_to_ref: dict[int, int] = {}
    for ref_idx, pred_idx, size in matcher.get_matching_blocks():
        for offset in range(size):
            pred_to_ref[pred_idx + offset] = ref_idx + offset

    aligned_pred_breaks: set[int] = set()
    unaligned_fp = 0
    for pb in pred_breaks:
        ref_left = pred_to_ref.get(pb)
        ref_right = pred_to_ref.get(pb + 1)
        if ref_left is not None and ref_right == ref_left + 1:
            aligned_pred_breaks.add(ref_left)
        else:
            unaligned_fp += 1

    tp = len(aligned_pred_breaks & ref_breaks)
    fp = len(aligned_pred_breaks - ref_breaks) + unaligned_fp
    fn = len(ref_breaks - aligned_pred_breaks)
    return tp, fp, fn, 0, False


def eval_checkpoint(
    dataset: Any,
    model_or_formatter: Any,
    *,
    file_type: str = "latex",
    algorithm: str = "optimal",
) -> dict[str, float]:
    """Format `dataset["test"]` records and score predicted breaks against reference breaks."""
    formatter = (
        Formatter(model=str(model_or_formatter))
        if isinstance(model_or_formatter, str | Path)
        else model_or_formatter
    )
    test_split = dataset["test"]
    mode_names: list[str] | None = None
    features = getattr(test_split, "features", None)
    if features and "modes" in features and hasattr(features["modes"].feature, "names"):
        mode_names = list(features["modes"].feature.names)

    tp = fp = fn = tn = 0
    exact_matches = 0
    word_preserved = 0
    total = 0

    for item in test_split:
        reference, plain_input = reconstruct_reference_and_input(item, mode_names)
        prediction = formatter.format_text(plain_input, file_type=file_type, algorithm=algorithm)

        ref_words, ref_breaks = extract_word_breaks(reference)
        pred_words, pred_breaks = extract_word_breaks(prediction)

        total += 1
        if prediction.strip() == reference.strip():
            exact_matches += 1

        item_tp, item_fp, item_fn, item_tn, preserved = _score_word_breaks(
            ref_words, ref_breaks, pred_words, pred_breaks
        )
        if preserved:
            word_preserved += 1

        tp += item_tp
        fp += item_fp
        fn += item_fn
        tn += item_tn

    metrics = binary_metrics(fp, tp, fn, tn)
    metrics["exact_match"] = exact_matches / total if total else 0.0
    metrics["word_preservation"] = word_preserved / total if total else 0.0
    return metrics


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for checkpoint evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate prose-tools checkpoints.")
    parser.add_argument("-d", "--dataset-path", type=str, default="./data/prose-tools")
    parser.add_argument("-c", "--checkpoints-glob", type=str, default="checkpoints/*/checkpoint-*")
    parser.add_argument("-t", "--file-type", type=str, default="latex")
    parser.add_argument("-a", "--algorithm", type=str, default="optimal")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Evaluate matching checkpoints against a dataset."""
    import datasets

    args = parse_args(argv)
    dataset_path = Path(args.dataset_path)
    if dataset_path.exists():
        dataset = datasets.load_from_disk(str(dataset_path))
    else:
        dataset = datasets.load_dataset(args.dataset_path)
    for checkpoint in discover_checkpoints(args.checkpoints_glob):
        scores = eval_checkpoint(
            dataset,
            checkpoint,
            file_type=args.file_type,
            algorithm=args.algorithm,
        )
        print(f"{checkpoint=}, {scores=}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

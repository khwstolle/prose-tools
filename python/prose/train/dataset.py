"""Dataset tokenization, chunking, disk export, and Hugging Face Hub upload."""

from __future__ import annotations

import argparse
import functools
from pathlib import Path
from typing import Any


def _process_examples(
    examples: dict[str, list[Any]],
    preprocessor: Any,
    tokenizer: Any,
    mode_names: list[str],
    max_indent: int,
    label2id: dict[str, int],
) -> dict[str, list[Any]]:
    examples["modes"] = [[mode_names[i] for i in bm] for bm in examples["modes"]]
    transposed = [dict(zip(examples, col, strict=False)) for col in zip(*examples.values(), strict=False)]
    results = preprocessor.tokenize_with_modes(tokenizer, transposed)
    for item in results:
        labels: list[int] = []
        for mode, indent in zip(item.pop("modes"), item.pop("indents"), strict=True):
            clamped = min(indent, max_indent)
            label = "off" if mode == "off" else f"{mode}-{clamped}"
            labels.append(label2id[label])
        item["labels"] = labels
        item.pop("base_indent")
    return {k: [d[k] for d in results] for k in ("input_ids", "labels")}


def chunk_examples(
    examples: dict[str, list[Any]],
    max_length: int = 512,
    overlap_divisor: int = 10,
) -> dict[str, list[Any]]:
    """Split tokenized sequences into overlapping windows of at most `max_length`.

    Args:
        examples: Mapping with `input_ids` and `labels` sequences.
        max_length: Maximum window length in tokens.
        overlap_divisor: Stride divisor (`max_length // overlap_divisor`).

    Returns:
        Chunked `input_ids` and `labels`.
    """
    id_chunks: list[list[int]] = []
    label_chunks: list[list[int]] = []
    stride = max(1, max_length // overlap_divisor)
    for ids, labels in zip(examples.pop("input_ids"), examples.pop("labels"), strict=True):
        id_chunks.extend(ids[i : i + max_length] for i in range(0, len(ids), stride))
        label_chunks.extend(labels[i : i + max_length] for i in range(0, len(labels), stride))
    return {"input_ids": id_chunks, "labels": label_chunks}


def process_dataset(
    dataset: Any,
    preprocessor: Any,
    tokenizer: Any,
    max_indent: int,
    label2id: dict[str, int],
    max_length: int = 512,
) -> Any:
    """Tokenize, label, and chunk a dataset for token classification."""
    mode_names = dataset.features["modes"].feature.names
    removed_columns = ["flat_lines", "modes", "mode_offsets", "indents", "base_indent"]
    fn = functools.partial(
        _process_examples,
        preprocessor=preprocessor,
        tokenizer=tokenizer,
        mode_names=mode_names,
        max_indent=max_indent,
        label2id=label2id,
    )
    dataset = dataset.map(fn, batched=True, remove_columns=removed_columns)
    return dataset.map(functools.partial(chunk_examples, max_length=max_length), batched=True)


def init_dataset(data_dir: str | None = None) -> Any:
    """Build a raw dataset from `train/` and `test/` subdirectories under `data_dir`."""
    import datasets

    from .databuilder import build_dataset_features, iter_split_examples
    from .preprocessing import TrainingPreprocessor

    root = Path(data_dir or "./data/raw")
    features = build_dataset_features()
    preprocessor = TrainingPreprocessor()

    splits: dict[str, Any] = {}
    for split_name in ("train", "test"):
        rows = list(iter_split_examples(root / split_name, preprocessor))
        if rows:
            splits[split_name] = datasets.Dataset.from_list(rows, features=features)
        else:
            empty = {k: [] for k in features}
            splits[split_name] = datasets.Dataset.from_dict(empty, features=features)
    return datasets.DatasetDict(splits)


def push_to_hub(dataset: Any, hub_user: str, dataset_name: str, private: bool) -> None:
    """Upload `dataset` to `{hub_user}/{dataset_name}` on Hugging Face Hub."""
    hub_path = f"{hub_user}/{dataset_name}"
    print(f"Pushing dataset to {hub_path}...")
    dataset.push_to_hub(hub_path, private=private)


def save_to_disk(dataset: Any, save_dir: str, dataset_name: str) -> None:
    """Save `dataset` under `{save_dir}/{dataset_name}`."""
    save_path = str(Path(save_dir) / dataset_name)
    print(f"Saving dataset to {save_path}...")
    dataset.save_to_disk(save_path)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for dataset generation."""
    parser = argparse.ArgumentParser(description="Build prose-tools training dataset.")
    parser.add_argument("-d", "--data-dir", type=str, default="./data/raw")
    parser.add_argument("-n", "--dataset-name", type=str, default="prose-tools")
    parser.add_argument("-s", "--save-dir", type=str, default="data")
    parser.add_argument("-u", "--hub-user", type=str, default=None)
    parser.add_argument("-p", "--private", action="store_true")
    return parser.parse_args(argv)


def main(args: argparse.Namespace | None = None) -> None:
    """Build the dataset and save or upload it according to `args`."""
    if args is None:
        args = parse_args()
    dataset = init_dataset(args.data_dir)
    if args.save_dir is not None:
        save_to_disk(dataset, args.save_dir, args.dataset_name)
    if args.hub_user is not None:
        push_to_hub(dataset, args.hub_user, args.dataset_name, args.private)


if __name__ == "__main__":
    main()

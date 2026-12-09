"""Training pipeline for line-breaking token classification models."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from .preprocessing import TrainingPreprocessor


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for model training."""
    parser = argparse.ArgumentParser(description="Train a line-breaking token classifier.")
    parser.add_argument("model", type=str, help="Base Hugging Face model ID or local checkpoint path")
    parser.add_argument(
        "-dn",
        "--dataset-name",
        type=str,
        required=True,
        help="Hugging Face dataset ID or local dataset directory",
    )
    parser.add_argument("-o", "--output-dir", type=str, default=None)
    parser.add_argument("-lr", "--learning-rate", type=float, default=1e-5)
    parser.add_argument("-tb", "--train-batch-size", type=int, default=64)
    parser.add_argument("-eb", "--eval-batch-size", type=int, default=128)
    parser.add_argument("-mi", "--max-indent", type=int, default=3)
    parser.add_argument("-hu", "--hub-user", type=str, default=None)
    parser.add_argument("-ms", "--max-steps", type=int, default=5000)
    parser.add_argument("-es", "--eval-steps", type=int, default=50)
    parser.add_argument("-ss", "--save-steps", type=int, default=100)
    parser.add_argument("-rt", "--report-to", type=str, default="none")
    return parser.parse_args(argv)


class DataCollatorForTokenClassificationWithTruncation:
    """Truncate token-classification features to `max_length` before collation."""

    def __init__(self, tokenizer: Any, max_length: int = 512, **kwargs: Any) -> None:
        """Initialize the collator.

        Args:
            tokenizer: Tokenizer used for padding.
            max_length: Maximum sequence length before collation.
            **kwargs: Extra arguments forwarded to `DataCollatorForTokenClassification`.
        """
        from transformers import DataCollatorForTokenClassification

        self.collator = DataCollatorForTokenClassification(tokenizer, **kwargs)
        self.max_length = max_length

    def __call__(self, features: list[dict[str, Any]], return_tensors: Any = None) -> Any:
        """Truncate feature sequences and collate the batch.

        Args:
            features: Feature records in the batch.
            return_tensors: Tensor framework identifier.

        Returns:
            Collated batch.
        """
        truncated = [{k: v[: self.max_length] for k, v in feat.items()} for feat in features]
        return self.collator(truncated, return_tensors)


def init_dataset(
    args: argparse.Namespace,
    label2id: dict[str, int],
    max_length: int,
) -> tuple[Any, Any, Any, Any]:
    """Load, preprocess, and tokenize train and test splits.

    Args:
        args: CLI training configuration.
        label2id: Mapping from class names to label IDs.
        max_length: Model context limit in tokens.

    Returns:
        `(train_dataset, test_dataset, tokenizer, collator)`.
    """
    import datasets
    from transformers import AutoTokenizer

    from .dataset import process_dataset

    dataset_path = Path(args.dataset_name)
    if dataset_path.exists():
        dataset = datasets.load_from_disk(str(dataset_path))
    else:
        dataset = datasets.load_dataset(args.dataset_name)

    preprocessor = TrainingPreprocessor()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    preprocessor.prepare_tokenizer(tokenizer)

    train_dataset = process_dataset(
        dataset["train"], preprocessor, tokenizer, args.max_indent, label2id, max_length=max_length
    )
    test_dataset = process_dataset(
        dataset["test"], preprocessor, tokenizer, args.max_indent, label2id, max_length=max_length
    )
    print(f"{len(train_dataset)=}, {len(test_dataset)=}")
    collator = DataCollatorForTokenClassificationWithTruncation(
        tokenizer, padding="max_length", max_length=max_length
    )
    return train_dataset, test_dataset, tokenizer, collator


def init_model(model_name: str, max_indent: int) -> Any:
    """Initialize a token-classification backbone with line-break and indent labels.

    Args:
        model_name: Hugging Face model ID or local checkpoint directory.
        max_indent: Maximum indentation depth in the label set.

    Returns:
        Configured `AutoModelForTokenClassification` model.
    """
    from transformers import AutoModelForTokenClassification

    label_names = ["off"] + [
        f"{mode}-{indent}" for mode in ("space", "nospace") for indent in range(max_indent + 1)
    ]
    id2label = {i: label for i, label in enumerate(label_names)}
    label2id = {label: i for i, label in enumerate(label_names)}
    return AutoModelForTokenClassification.from_pretrained(
        model_name,
        ignore_mismatched_sizes=True,
        num_labels=len(id2label),
        id2label=id2label,
        label2id=label2id,
    )


def effective_max_length(config: Any) -> int:
    """Compute the effective sequence length for `config`, reserving two tokens for RoBERTa variants."""
    raw = int(getattr(config, "max_position_embeddings", 512) or 512)
    model_type = str(getattr(config, "model_type", "") or "").lower()
    if model_type in {"xlm-roberta", "xlm_roberta", "roberta"}:
        return max(16, raw - 2)
    return max(16, raw)


def train(args: argparse.Namespace) -> None:
    """Fine-tune the model and optionally upload SafeTensors weights to Hugging Face Hub.

    Args:
        args: CLI training configuration.
    """
    from transformers import Trainer, TrainingArguments

    from .metrics import compute_metrics

    model = init_model(args.model, args.max_indent)
    max_length = effective_max_length(model.config)
    train_dataset, test_dataset, tokenizer, collator = init_dataset(args, model.config.label2id, max_length)
    model.config.max_indent = args.max_indent
    model.resize_token_embeddings(len(tokenizer))

    base_name = args.model.rstrip("/").split("/")[-1]
    run_name = f"prose-format-{base_name}"
    output_dir = args.output_dir or f"checkpoints/{run_name}"

    training_args = TrainingArguments(
        output_dir=output_dir,
        run_name=run_name,
        report_to=args.report_to,
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",
        per_device_train_batch_size=args.train_batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        weight_decay=1e-5,
        eval_strategy="steps",
        max_steps=args.max_steps,
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=1,
        save_safetensors=True,
        metric_for_best_model="f1",
        load_best_model_at_end=True,
        logging_steps=1,
        push_to_hub=args.hub_user is not None,
        hub_strategy="end",
        hub_model_id=f"{args.hub_user}/{run_name}" if args.hub_user else None,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        processing_class=tokenizer,
        data_collator=collator,
        compute_metrics=compute_metrics,
    )
    trainer.train()
    if args.hub_user is not None:
        trainer.push_to_hub()


def cli_main(argv: list[str] | None = None) -> int:
    """Run `prose-train` from CLI arguments."""
    train(parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(cli_main())

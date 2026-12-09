"""Package SafeTensors checkpoints and generate model cards."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any


def generate_model_card(model_name: str, config: dict[str, Any]) -> str:
    """Generate a Markdown model card with Hugging Face YAML frontmatter."""
    num_layers = config.get("num_hidden_layers", config.get("n_layers", "N/A"))
    hidden_size = config.get("hidden_size", config.get("dim", "N/A"))
    num_heads = config.get("num_attention_heads", config.get("n_heads", "N/A"))
    max_pos = config.get("max_position_embeddings", 512)
    num_classes = len(config.get("id2label") or {})
    arch = (config.get("architectures") or ["BertForTokenClassification"])[0]

    return f"""---
language:
- en
license: mit
tags:
- token-classification
- prose-tools
- prose-formatting
- safetensors
- transformers
pipeline_tag: token-classification
---

# {model_name}

This model predicts token-level line breaks for formatting prose
with `prose-tools`.

## Architecture

| Field | Value |
|---|---|
| Base architecture | `{arch}` |
| Hidden dimensions | {hidden_size} |
| Hidden layers | {num_layers} |
| Attention heads | {num_heads} |
| Maximum sequence length | {max_pos} tokens |
| Output classes | {num_classes} |

## Usage with `prose-tools`

```bash
prose format --model {model_name} document.tex
```

```python
from prose import Formatter

formatter = Formatter("{model_name}")
formatted = formatter.format_text("A first sentence. A second sentence.", file_type="latex")
```
"""


def export_model(
    model_dir: str | Path,
    output_dir: str | Path | None = None,
    *,
    model_id: str | None = None,
) -> Path:
    """Copy required SafeTensors files and a model card into an output directory.

    Copies `config.json`, `tokenizer.json`, and `model.safetensors`, omitting legacy
    tokenizer files and PyTorch `.bin` duplicates.

    Args:
        model_dir: Source checkpoint directory.
        output_dir: Destination directory; defaults to `{model_dir}-export`.
        model_id: Hugging Face repository ID for the model card.

    Returns:
        Destination directory path.

    Raises:
        FileNotFoundError: If the source directory or a required model file is missing.
    """
    model_dir_path = Path(model_dir).resolve()
    if not model_dir_path.is_dir():
        raise FileNotFoundError(f"Model directory does not exist: {model_dir_path}")

    target_dir = (
        Path(output_dir).resolve()
        if output_dir
        else model_dir_path.with_name(f"{model_dir_path.name}-export")
    )
    target_dir.mkdir(parents=True, exist_ok=True)

    config_file = model_dir_path / "config.json"
    tokenizer_file = model_dir_path / "tokenizer.json"
    weights_file = model_dir_path / "model.safetensors"

    for required in (config_file, tokenizer_file, weights_file):
        if not required.is_file():
            raise FileNotFoundError(f"Missing required model asset: {required}")

    shutil.copy2(config_file, target_dir / "config.json")
    shutil.copy2(tokenizer_file, target_dir / "tokenizer.json")
    shutil.copy2(weights_file, target_dir / "model.safetensors")

    config_dict = json.loads(config_file.read_text(encoding="utf-8"))
    resolved_model_id = model_id or model_dir_path.name
    (target_dir / "README.md").write_text(
        generate_model_card(resolved_model_id, config_dict),
        encoding="utf-8",
    )
    return target_dir


def main(argv: list[str] | None = None) -> int:
    """Run the checkpoint export CLI."""
    parser = argparse.ArgumentParser(
        prog="python -m prose.train.export",
        description="Package required SafeTensors files and a model card for Hugging Face upload.",
    )
    parser.add_argument("model_dir", type=str, help="Path to source checkpoint directory")
    parser.add_argument("-o", "--output-dir", type=str, default=None)
    parser.add_argument("-m", "--model-id", type=str, default=None)
    args = parser.parse_args(argv)

    try:
        out = export_model(args.model_dir, args.output_dir, model_id=args.model_id)
        print(f"Exported model repository to: {out}", file=sys.stderr)
        return 0
    except (OSError, ValueError, json.JSONDecodeError) as e:
        print(f"Export failed: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

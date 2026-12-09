"""Build labeled token-classification examples from text files."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import datasets

from .preprocessing import TrainingPreprocessor

logger = datasets.logging.get_logger(__name__)

MAX_INDENT = 10


def build_dataset_features() -> datasets.Features:
    """Return the Hugging Face `Features` schema for raw prose-tools datasets."""
    modes = ["off", "space", "nospace"]
    indents = [str(i) for i in range(MAX_INDENT + 1)]
    return datasets.Features(
        {
            "flat_lines": datasets.Value("string"),
            "modes": datasets.Sequence(datasets.features.ClassLabel(names=modes)),
            "mode_offsets": datasets.Sequence(datasets.Sequence(datasets.Value("int32"))),
            "indents": datasets.Sequence(datasets.features.ClassLabel(names=indents)),
            "base_indent": datasets.Value("int32"),
        }
    )


def iter_split_examples(
    root: str | Path,
    preprocessor: TrainingPreprocessor,
) -> Iterator[dict[str, Any]]:
    """Yield parsed paragraph records from regular files in `root`."""
    root_path = Path(root)
    if not root_path.is_dir():
        return
    for path in sorted(p for p in root_path.iterdir() if p.is_file() and not p.name.startswith(".")):
        logger.info("Generating examples from %r...", str(path))
        text = path.read_text(encoding="utf-8")
        for paragraph in preprocessor.parse_text(text):
            paragraph["indents"] = [min(indent, MAX_INDENT) for indent in paragraph["indents"]]
            yield paragraph


class ProseToolsDataBuilder(datasets.GeneratorBasedBuilder):
    """Generate labeled line-break examples from text and LaTeX files."""

    BUILDER_CONFIGS = [
        datasets.BuilderConfig(
            name="prose-tools",
            version=datasets.Version("1.0.0"),
            description="Line-breaking token classification dataset",
        ),
    ]

    def __init__(self, data_dir: str | None = None, **kwargs: Any) -> None:
        """Initialize the builder with a `TrainingPreprocessor`.

        Args:
            data_dir: Root directory containing `train/` and `test/` subdirectories.
            **kwargs: Keyword arguments forwarded to `datasets.GeneratorBasedBuilder`.
        """
        super().__init__(data_dir=data_dir, **kwargs)
        self.preprocessor = TrainingPreprocessor()

    def _info(self) -> datasets.DatasetInfo:
        return datasets.DatasetInfo(features=build_dataset_features())

    def _split_generators(self, dl_manager: Any) -> list[datasets.SplitGenerator]:
        root = Path(self.config.data_dir or "./data/raw")
        return [
            datasets.SplitGenerator(
                name=datasets.Split.TRAIN,
                gen_kwargs={"root": str(root / "train")},
            ),
            datasets.SplitGenerator(
                name=datasets.Split.TEST,
                gen_kwargs={"root": str(root / "test")},
            ),
        ]

    def _generate_examples(self, root: str) -> Iterator[tuple[int, dict[str, Any]]]:
        yield from enumerate(iter_split_examples(root, self.preprocessor))

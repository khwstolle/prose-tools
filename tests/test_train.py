from types import SimpleNamespace

import numpy as np
import pytest
from prose.train.dataset import chunk_examples, init_dataset
from prose.train.eval import eval_checkpoint
from prose.train.export import export_model
from prose.train.metrics import binary_metrics
from prose.train.preprocessing import TrainingPreprocessor
from prose.train.trainer import effective_max_length


class _MockEncoding:
    def __init__(self, input_ids, offset_mapping):
        self.input_ids = input_ids
        self.offset_mapping = offset_mapping


class _WhitespaceTokenizer:
    def __init__(self):
        self.added_tokens = []

    def add_tokens(self, tokens):
        self.added_tokens.extend(tokens)
        return len(tokens)

    def __call__(self, text, return_offsets_mapping=True):
        ids = []
        offsets = []
        idx = 0
        for token in text.split(" "):
            if not token:
                idx += 1
                continue
            start = text.find(token, idx)
            end = start + len(token)
            ids.append(len(ids) + 1)
            offsets.append((start, end))
            idx = end
        return _MockEncoding(ids, offsets)


def test_preprocessor_emits_break_modes_at_line_boundaries():
    text = "First line here.\nSecond line here.\nThird line."
    prep = TrainingPreprocessor()
    parsed = prep.parse_text(text)
    assert len(parsed) == 1

    tok = _WhitespaceTokenizer()
    tokenized = prep.tokenize_with_modes(tok, parsed)
    assert "[percent]" in tok.added_tokens
    assert "[newline]" in tok.added_tokens

    modes = tokenized[0]["modes"]
    assert "space" in modes
    assert modes.count("space") == 2


def test_preprocessor_handles_latex_percent_nospace():
    text = "First%\nSecond line."
    prep = TrainingPreprocessor()
    parsed = prep.parse_text(text)
    tok = _WhitespaceTokenizer()
    tokenized = prep.tokenize_with_modes(tok, parsed)
    assert "nospace" in tokenized[0]["modes"]


def test_chunk_examples_respects_max_length():
    batch = {
        "input_ids": [list(range(25))],
        "labels": [[0] * 25],
    }
    chunked = chunk_examples(batch, max_length=10, overlap_divisor=2)
    assert len(chunked["input_ids"]) == 5
    assert all(len(c) <= 10 for c in chunked["input_ids"])


def test_binary_metrics():
    metrics = binary_metrics(fp=1, tp=3, fn=1, tn=5)
    assert metrics["precision"] == pytest.approx(0.75)
    assert metrics["recall"] == pytest.approx(0.75)
    assert metrics["f1"] == pytest.approx(0.75)
    assert metrics["accuracy"] == pytest.approx(0.8)
    assert np.isfinite(metrics["iou"])


def test_export_model_creates_slim_dir_and_model_card(tmp_path):
    src = tmp_path / "ckpt"
    src.mkdir()
    (src / "config.json").write_text(
        '{"architectures":["BertForTokenClassification"],"hidden_size":256,"id2label":{"0":"off","1":"space-0"}}',
        encoding="utf-8",
    )
    (src / "tokenizer.json").write_text("{}", encoding="utf-8")
    (src / "model.safetensors").write_bytes(b"weights")
    (src / "vocab.txt").write_text("unused", encoding="utf-8")

    out = export_model(src, tmp_path / "exported", model_id="khwstolle/prose-format-bert-mini")
    assert (out / "config.json").is_file()
    assert (out / "tokenizer.json").is_file()
    assert (out / "model.safetensors").is_file()
    assert not (out / "vocab.txt").exists()

    card = (out / "README.md").read_text(encoding="utf-8")
    assert "khwstolle/prose-format-bert-mini" in card
    assert "from prose import Formatter" in card


def test_eval_checkpoint_computes_break_metrics():
    class _MockFormatter:
        def format_text(self, text, file_type="latex", algorithm="optimal"):
            return text.replace("here. ", "here.\n")

    prep = TrainingPreprocessor()
    parsed = prep.parse_text("First line here.\nSecond line here.\nThird line.")
    dataset = {
        "test": [
            {"flat_lines": r["flat_lines"], "modes": r["modes"], "mode_offsets": r["mode_offsets"]}
            for r in parsed
        ]
    }
    scores = eval_checkpoint(dataset, _MockFormatter())

    assert scores["f1"] == pytest.approx(1.0)
    assert scores["exact_match"] == pytest.approx(1.0)
    assert scores["word_preservation"] == pytest.approx(1.0)


def test_eval_checkpoint_aligns_shifted_words():
    class _ShiftedFormatter:
        def format_text(self, text, file_type="latex", algorithm="optimal"):
            return "Extra " + text.replace("here. ", "here.\n")

    prep = TrainingPreprocessor()
    parsed = prep.parse_text("First line here.\nSecond line here.\nThird line.")
    dataset = {
        "test": [
            {"flat_lines": r["flat_lines"], "modes": r["modes"], "mode_offsets": r["mode_offsets"]}
            for r in parsed
        ]
    }
    scores = eval_checkpoint(dataset, _ShiftedFormatter())

    assert scores["word_preservation"] == pytest.approx(0.0)
    assert scores["f1"] == pytest.approx(1.0)


def test_effective_max_length_matches_architecture():
    assert effective_max_length(SimpleNamespace(model_type="bert", max_position_embeddings=512)) == 512
    assert effective_max_length(SimpleNamespace(model_type="xlm-roberta", max_position_embeddings=514)) == 512
    assert effective_max_length(SimpleNamespace(model_type="roberta", max_position_embeddings=512)) == 510
    assert effective_max_length(SimpleNamespace(model_type="bert", max_position_embeddings=4)) == 16


def test_iter_split_examples_clamps_indents(tmp_path):
    pytest.importorskip("datasets")
    from prose.train.databuilder import MAX_INDENT, iter_split_examples

    split_dir = tmp_path / "train"
    split_dir.mkdir()
    deep_indent = " " * (4 * (MAX_INDENT + 4))
    (split_dir / "doc.tex").write_text(f"First line.\n{deep_indent}Indented line.\n", encoding="utf-8")

    rows = list(iter_split_examples(split_dir, TrainingPreprocessor(spaces=4)))
    assert len(rows) == 1
    assert max(rows[0]["indents"]) == MAX_INDENT


def test_init_dataset_builds_splits_without_script_loader(tmp_path):
    pytest.importorskip("datasets")
    (tmp_path / "train").mkdir()
    (tmp_path / "test").mkdir()
    (tmp_path / "train" / "sample.tex").write_text("First line.\nSecond line.\n", encoding="utf-8")
    (tmp_path / "test" / "sample.tex").write_text("Test line.\n", encoding="utf-8")

    dataset = init_dataset(str(tmp_path))
    assert set(dataset.keys()) == {"train", "test"}
    assert len(dataset["train"]) == 1
    assert len(dataset["test"]) == 1
    assert dataset["train"].features["modes"].feature.names == ["off", "space", "nospace"]

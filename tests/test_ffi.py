import os
import subprocess
import sys
from pathlib import Path

import prose
import pytest


def _find_cached_mini_model() -> str | None:
    if override := os.environ.get("PROSE_TEST_MODEL_DIR"):
        return override
    if os.environ.get("PROSE_RUN_MODEL_TESTS") == "1":
        return "mini"
    cache_home = Path(os.environ.get("XDG_CACHE_HOME") or (Path.home() / ".cache"))
    cached = cache_home / "prose" / "models" / "khwstolle--prose-format-bert-mini"
    if (cached / "model.safetensors").is_file():
        return str(cached)
    return None


CACHED_MINI_MODEL = _find_cached_mini_model()


def test_exports_and_version():
    assert prose.__version__ == "2.0.0"
    assert hasattr(prose, "Formatter")
    assert hasattr(prose, "TokenPrediction")
    assert hasattr(prose, "format_text")
    assert hasattr(prose, "predict_tokens")
    assert hasattr(prose, "resolve_model_dir")
    assert hasattr(prose, "serve")
    assert hasattr(prose, "run_cli")


def test_run_cli_version_and_help():
    assert prose.run_cli(["prose", "--version"]) == 0
    assert prose.run_cli(["prose", "--help"]) == 0
    assert prose.run_cli(["prose", "format", "--use-server=false", "--help"]) == 0
    assert prose.run_cli(["prose", "check", "--diff=false", "--help"]) == 0
    assert prose.run_cli(["prose", "models", "list"]) == 0


def test_python_module_cli_version():
    proc = subprocess.run(
        [sys.executable, "-m", "prose", "--version"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.strip() == "prose 2.0.0"


def test_python_module_cli_error_has_no_traceback(tmp_path):
    doc = tmp_path / "sample.md"
    doc.write_text("Hello world.\n", encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, "-m", "prose", "check", "--model", "/nonexistent/model", str(doc)],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 1
    assert "Error:" in proc.stderr
    assert "Traceback" not in proc.stderr


def test_formatter_raises_on_missing_model():
    with pytest.raises(RuntimeError, match="not found"):
        prose.Formatter("/nonexistent/prose/model/path")


def test_malformed_prose_config_raises(tmp_path, monkeypatch):
    bad_cfg = tmp_path / "bad.toml"
    bad_cfg.write_text("[model\nname = unclosed", encoding="utf-8")
    monkeypatch.setenv("PROSE_CONFIG", str(bad_cfg))

    with pytest.raises(RuntimeError, match="Failed to parse config file"):
        prose.Formatter("mini")


@pytest.mark.skipif(
    CACHED_MINI_MODEL is None,
    reason="Cached mini model not present (set PROSE_RUN_MODEL_TESTS=1 or PROSE_TEST_MODEL_DIR)",
)
def test_formatter_end_to_end_and_error_cases(tmp_path):
    formatter = prose.Formatter(CACHED_MINI_MODEL)
    assert formatter.architecture == "bert"
    assert formatter.id2label[0] == "off"

    latex_text = (
        "If a body takes up an amount of energy, its inertial mass increases according to "
        "$E = mc^2$ and the Lorentz transformation~\\cite{einstein1905}."
    )
    formatted_latex = formatter.format_text(latex_text, file_type="latex")
    assert "$E = mc^2$" in formatted_latex
    assert "~\\cite{einstein1905}" in formatted_latex

    md_text = "First clause in a paragraph, followed by a second clause that wraps cleanly."
    assert formatter.format_text(md_text, file_type="markdown")
    assert formatter.format_text(md_text, file_type="plaintext")

    preds = formatter.predict_tokens("First clause here. Second clause here.")
    assert len(preds) > 0
    assert all(isinstance(p, prose.TokenPrediction) for p in preds)

    sample_file = tmp_path / "note.md"
    sample_file.write_text(md_text + "\n", encoding="utf-8")
    preview = formatter.format_file(str(sample_file), write=False)
    assert sample_file.read_text(encoding="utf-8") == md_text + "\n"
    written = formatter.format_file(str(sample_file), write=True)
    assert written == preview
    assert sample_file.read_text(encoding="utf-8") == written

    fixtures_dir = Path(__file__).resolve().parent.parent / "tests" / "fixtures"
    tex_fixture = fixtures_dir / "latex_sections_and_math.tex"
    tex_before = tex_fixture.read_text(encoding="utf-8")
    tex_formatted = formatter.format_file(str(tex_fixture), write=False)
    assert "~\\cite{lorentz1904,einstein1905}" in tex_formatted
    assert "$(x' - ct') = \\lambda (x - ct)$" in tex_formatted
    assert tex_fixture.read_text(encoding="utf-8") == tex_before

    txt_fixture = fixtures_dir / "plaintext_paragraphs.txt"
    txt_before = txt_fixture.read_text(encoding="utf-8")
    txt_formatted = formatter.format_file(str(txt_fixture), write=False)
    assert txt_formatted.split() == txt_before.split()
    assert txt_fixture.read_text(encoding="utf-8") == txt_before

    with pytest.raises(RuntimeError, match="Unsupported line-breaking algorithm"):
        formatter.format_text(md_text, algorithm="beam-search")

    with pytest.raises(RuntimeError, match="Unsupported document type"):
        formatter.format_text(md_text, file_type="rst")

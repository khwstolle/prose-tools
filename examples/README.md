# Examples

- [`config.toml`](config.toml): sample configuration file.
- [`sample_paper.tex`](sample_paper.tex): sample LaTeX document.
- [`sample_notes.md`](sample_notes.md): sample Markdown document.
- [`format_python.py`](format_python.py): Python script using `prose.Formatter` for formatting and token inspection.
- [`http_client.py`](http_client.py): HTTP client for `prose serve`.

```bash
prose format examples/sample_paper.tex
python examples/format_python.py --file examples/sample_notes.md --model small
```

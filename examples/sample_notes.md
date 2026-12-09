# Project Notes

Line-break formatting places each clause or phrase boundary on its own line so diffs remain localized when editing prose.

## Design Goals

- Keep headings, fenced code blocks, and tables untouched while rewrapping narrative paragraphs.
- Preserve nested list indentation and blockquote prefixes across continuation lines.

> Nested blockquotes can span multiple clauses, and formatting should carry the quote marker onto every wrapped continuation line.

```python
def greet(name: str) -> str:
    return f"Hello, {name}"
```

See [the configuration guide](../docs/configuration.md) before changing defaults.

| Format | Target | Isolation |
|---|---|---|
| LaTeX | Academic papers | Math, preamble, captions |
| Markdown | Documentation | Code blocks, HTML, headings |

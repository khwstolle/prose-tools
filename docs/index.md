---
description: Formatter for plain text, LaTeX, and Markdown that breaks lines between chunks of information.
---

# Prose Tools

A formatting tool for written language.
The `prose` CLI wraps lines after each chunk of information
while preserving markup, indentation, equations, and code blocks.
It supports plain text, LaTeX, and Markdown.

Wrapping prose this way keeps diffs small when a sentence is revised.
Given this paragraph,

```markdown
A prose formatter reflows awkward column breaks into readable
lines without altering Markdown structure. Repeated edits then
touch only the modified clause instead of the entire paragraph.
```

`prose format` returns

```markdown
A prose formatter
reflows awkward column breaks into readable lines
without altering Markdown structure.
Repeated edits then touch only the modified clause
instead of the entire paragraph.
```

## Installation

Install the CLI from crates.io:

```bash
cargo install prose-tools
```

Or install the Python package, which has the `prose` module and the CLI:

```bash
pip install prose-tools
```

Or run it with Nix:

```bash
nix run github:khwstolle/prose-tools -- --help
```

`prose` downloads and caches model weights from Hugging Face on demand.

## Usage

```bash
# Format a file to stdout or in place
prose format document.tex
prose format -w document.md

# Check formatting without modifying files
prose check document.tex

# Inspect token-level break predictions
prose inspect "First clause here. Second clause here."
```

From Python, use a `Formatter`:

```python
from prose import Formatter

formatter = Formatter("small")
formatted = formatter.format_text(
    "First clause here. Second clause here.",
    file_type="markdown",
)
```

## Guides

- [Configuration](/configuration): the config file, the models, and the Home Manager module.
- [HTTP server and MCP](/server): keep a model loaded between requests.
- [Training and export](/training): fine-tune a model and package it.

# Prose Tools

A formatting tool for written language.
The `prose` CLI wraps lines after each chunk of information
while preserving markup, indentation, equations, and code blocks.
Supports plain text, LaTeX, and Markdown.

<table>
<tr><th>Before</th></tr>
<tr><td><samp>Wrapping prose after each clause keeps diffs small when revising a sentence. Headings, equations, and code blocks stay untouched.</samp></td></tr>
<tr><th>After</th></tr>
<tr><td><samp>Wrapping prose after each clause keeps diffs small<br>
when revising a sentence.<br>
Headings, equations, and code blocks stay untouched.</samp></td></tr>
</table>

## Installation

```bash
# CLI binary
cargo install prose-tools

# Python package (`prose` module and CLI)
pip install prose-tools

# Optional training extras
pip install "prose-tools[train]"

# Nix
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

# List and inspect available models
prose models list
prose models info small

# Start the HTTP or MCP server
prose serve --port 8765
prose serve --mcp

# Module invocation
python -m prose --help
```

## Python API

```python
from prose import Formatter

formatter = Formatter("small")
formatted = formatter.format_text(
    "A light-signal proceeds along the positive axis of $x$. The same signal propagates with velocity $c$ in the moving frame.",
    file_type="latex",
)
```

## Examples

### Markdown

**Before**

````markdown
### Formatting Documentation

A prose formatter reflows awkward column breaks into readable
lines without altering Markdown structure. Repeated edits then
touch only the modified clause instead of the entire paragraph.

- Keep [configuration options](docs/configuration.md) and `prose check`
  aligned across branches.

```bash
prose format -w docs/
```
````

**After**

````markdown
### Formatting Documentation

A prose formatter
reflows awkward column breaks into readable lines
without altering Markdown structure.
Repeated edits then touch only the modified clause
instead of the entire paragraph.

- Keep [configuration options](docs/configuration.md)
  and `prose check` aligned across branches.

```bash
prose format -w docs/
```
````

### LaTeX

**Before**

```latex
\section{Formatting LaTeX}

Formatting prose after each chunk of information makes LaTeX drafts
easier to read and review in version control. The formatter reflows
narrative paragraphs around inline expressions like $x_i \in \mathbb{R}^d$
and citations~\cite{lamport1994} while leaving equations untouched.

\begin{equation}
  x' = \frac{x - v t}{\sqrt{1 - v^2 / c^2}}
\end{equation}
```

**After**

```latex
\section{Formatting LaTeX}

Formatting prose
after each chunk of information
makes LaTeX drafts easier to read and review in version control.
The formatter reflows narrative paragraphs around inline expressions
like $x_i \in \mathbb{R}^d$
and citations~\cite{lamport1994}
while leaving equations untouched.

\begin{equation}
  x' = \frac{x - v t}{\sqrt{1 - v^2 / c^2}}
\end{equation}
```

See [examples/](examples/README.md)
for runnable files and scripts.

## Guides

The documentation is published at <https://docs.khws.io/prose-tools/>.

- [Configuration](docs/configuration.md)
- [HTTP server and MCP](docs/server.md)
- [Training and export](docs/training.md)

Licensed under the MIT License.

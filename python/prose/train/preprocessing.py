"""Preprocessing and boundary-aligned tokenization for model training."""

from __future__ import annotations

import re
from math import gcd
from typing import Any


class TrainingPreprocessor:
    """Convert raw prose and LaTeX paragraphs into token-aligned break and indent labels."""

    SPECIAL_TOKENS: tuple[str, ...] = ("[percent]", "[newline]")
    REPLACE_TOKENS: dict[str, str] = {
        "\\%": "[percent]",
    }

    def __init__(self, spaces: int | str = "auto", indent_type: str = "auto") -> None:
        """Initialize the training preprocessor.

        Args:
            spaces: Spaces per indentation level or `'auto'` to detect from the input text.
            indent_type: Indentation unit (`'space'`, `'tab'`, or `'auto'`).
        """
        if isinstance(spaces, str):
            if spaces != "auto":
                raise ValueError('spaces must be a positive integer or "auto".')
        elif spaces < 1:
            raise ValueError("spaces must be positive.")
        if indent_type not in {"space", "tab", "auto"}:
            raise ValueError('indent_type must be "space", "tab", or "auto".')
        self.spaces = spaces
        self.indent_type = indent_type

    def prepare_tokenizer(self, tokenizer: Any) -> None:
        """Register replacement tokens on a tokenizer.

        Args:
            tokenizer: Tokenizer supporting `add_tokens`.
        """
        tokenizer.add_tokens(list(self.SPECIAL_TOKENS))

    def _detect_spaces(self, text: str) -> int:
        counts = []
        for line in text.splitlines():
            count = 0
            for ch in line:
                if ch == " ":
                    count += 1
                elif ch == "\t":
                    count = 0
                    break
                else:
                    break
            if count:
                counts.append(count)
        if not counts:
            return 4
        detected = counts[0]
        for count in counts[1:]:
            detected = gcd(detected, count)
        for candidate in (8, 4, 2):
            if detected >= candidate and detected % candidate == 0:
                return candidate
        return 4

    def _detect_indent_type(self, text: str) -> str:
        space_lines = 0
        tab_lines = 0
        for line in text.splitlines():
            if line.startswith("\t"):
                tab_lines += 1
            elif line.startswith(" "):
                space_lines += 1
        return "tab" if tab_lines > space_lines else "space"

    def _resolve_indent(self, text: str) -> tuple[str, int]:
        resolved_type = self._detect_indent_type(text) if self.indent_type == "auto" else self.indent_type
        resolved_spaces = self._detect_spaces(text) if isinstance(self.spaces, str) else int(self.spaces)
        return resolved_type, resolved_spaces

    def _split_indent(self, line: str, indent_type: str, spaces: int) -> tuple[int, str]:
        if indent_type == "tab":
            indent_level = 0
            for ch in line:
                if ch != "\t":
                    break
                indent_level += 1
            return indent_level, line[indent_level:].rstrip()

        columns = 0
        prefix_end = 0
        for ch in line:
            if ch == " ":
                columns += 1
            elif ch == "\t":
                columns += spaces
            else:
                break
            prefix_end += 1

        indent_level = columns // spaces
        columns_to_remove = indent_level * spaces
        removed = 0
        content_start = 0
        for ch in line[:prefix_end]:
            width = spaces if ch == "\t" else 1
            if removed + width > columns_to_remove:
                break
            removed += width
            content_start += 1
        return indent_level, line[content_start:].rstrip()

    def _process_specials(self, lines: list[str]) -> list[str]:
        for src, dst in self.REPLACE_TOKENS.items():
            lines = [line.replace(src, dst) for line in lines]
        return lines

    def _process_comments(self, lines: list[str], indents: list[int]) -> tuple[list[str], list[int]]:
        out_lines: list[str] = []
        out_indents: list[int] = []
        for line, indent in zip(lines, indents, strict=True):
            if "%" in line:
                normal, *rest = line.split("%")
                comment = "%".join(rest).strip()
                if normal.strip():
                    if comment:
                        out_lines.extend([normal, f"%{comment}"])
                        out_indents.extend([indent, indent])
                        continue
                    line = f"{normal}%"
            out_lines.append(line)
            out_indents.append(indent)
        return out_lines, out_indents

    def _process_modes(self, lines: list[str]) -> tuple[list[str], list[str]]:
        new_lines: list[str] = []
        modes: list[str] = []
        prev_status = "start"
        for line in lines:
            if line.startswith("%"):
                status = "comment"
            elif line.endswith("%"):
                status = "percent"
                line = line.rstrip("%")
            else:
                status = "normal"

            match (prev_status, status):
                case ("start", _):
                    pass
                case ("normal", _):
                    modes.append("space")
                case ("percent", _):
                    modes.append("nospace")
                case ("comment", "normal") | ("comment", "percent"):
                    modes.append("break")
                case ("comment", "comment") | (_, "comment"):
                    modes.append("comment")
                case _:
                    raise ValueError(f"Unknown status transition: {prev_status} -> {status}.")
            new_lines.append(line)
            prev_status = status

        modes.append("break")
        return new_lines, modes

    def _flatten_with_modes(
        self, lines: list[str], modes: list[str]
    ) -> tuple[str, list[str], list[tuple[int, int]]]:
        in_comment = 0
        flat_lines: list[str] = []
        flat_modes: list[str] = []
        offsets: list[tuple[int, int]] = []
        flat_len = 0

        for line, mode in zip(lines, modes, strict=True):
            if in_comment >= 1:
                line = re.sub(r"^\s*%", "", line)
            if mode == "break":
                in_comment = 0
                line = f"{line}[newline]"
                mode = "off"
            elif mode == "comment":
                in_comment += 1
                mode = "space"
            elif mode == "space":
                line = f"{line} "
            elif mode == "nospace":
                pass
            else:
                raise ValueError(f"Unknown mode: {mode}.")

            flat_lines.append(line)
            flat_modes.append(mode)
            prev_len = flat_len
            flat_len += len(line)
            offsets.append((prev_len, flat_len))

        return "".join(flat_lines), flat_modes, offsets

    def _process_paragraph(self, paragraph: str, indent_type: str, spaces: int) -> dict[str, Any]:
        lines = self._process_specials(paragraph.split("\n"))
        dedented: list[str] = []
        indents: list[int] = []
        for line in lines:
            level, stripped = self._split_indent(line, indent_type, spaces)
            dedented.append(stripped)
            indents.append(level)

        base_indent = min(indents) if indents else 0
        rel_indents = [level - base_indent for level in indents]
        dedented, rel_indents = self._process_comments(dedented, rel_indents)
        dedented, modes = self._process_modes(dedented)
        flat_lines, flat_modes, mode_offsets = self._flatten_with_modes(dedented, modes)
        return {
            "flat_lines": flat_lines,
            "modes": flat_modes,
            "mode_offsets": mode_offsets,
            "indents": rel_indents,
            "base_indent": base_indent,
        }

    def parse_text(self, text: str, split: bool = True) -> list[dict[str, Any]]:
        """Parse raw document text into flattened paragraphs with line-break metadata.

        Args:
            text: Input document text.
            split: Split text on blank lines into paragraphs.

        Returns:
            Parsed paragraph records.
        """
        indent_type, spaces = self._resolve_indent(text)
        normalized = text if indent_type == "tab" else text.replace("\t", " " * spaces)
        chunks = re.split(r"\n(?:\s*\n)+", normalized) if split else [normalized]
        return [self._process_paragraph(chunk, indent_type, spaces) for chunk in chunks if chunk.strip()]

    def _tokenize_paragraph(
        self,
        tokenizer: Any,
        text: str,
        line_modes: list[str],
        line_mode_offsets: list[tuple[int, int]],
        line_indents: list[int],
    ) -> tuple[list[int], list[str], list[str], list[int]]:
        enc = tokenizer(text, return_offsets_mapping=True)
        offset_mapping: list[tuple[int, int]] = []
        pos = 0
        for start, end in enc.offset_mapping:
            offset_mapping.append((min(start, pos), end))
            pos = end

        pos = 0
        mode_idx = 0
        input_ids: list[int] = []
        words: list[str] = []
        modes: list[str] = []
        indents: list[int] = []

        for tid, (_start, end) in zip(enc.input_ids, offset_mapping, strict=False):
            if pos >= len(text) or mode_idx >= len(line_mode_offsets):
                break
            mode_offset = line_mode_offsets[mode_idx][1]
            word = text[pos:end]
            input_ids.append(tid)
            words.append(word)
            indents.append(line_indents[mode_idx])
            pos = max(pos, end)

            if mode_offset >= end:
                modes.append("off")
                continue

            modes.append(line_modes[mode_idx])
            mode_idx += 1
            if mode_idx < len(line_indents):
                indents[-1] = line_indents[mode_idx]

        return input_ids, words, modes, indents

    def tokenize_with_modes(self, tokenizer: Any, results: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Tokenize parsed paragraphs, aligning break modes and indent levels to each token.

        Args:
            tokenizer: Tokenizer supporting `return_offsets_mapping=True`.
            results: Parsed paragraph records from `parse_text` or a dataset batch.

        Returns:
            Tokenized records containing aligned `input_ids`, `words`, `modes`,
            `indents`, and `base_indent`.
        """
        self.prepare_tokenizer(tokenizer)
        tokenized_results: list[dict[str, Any]] = []

        for item in results:
            input_ids, words, modes, indents = self._tokenize_paragraph(
                tokenizer,
                item["flat_lines"],
                item["modes"],
                item["mode_offsets"],
                item["indents"],
            )
            tokenized = {
                "input_ids": input_ids,
                "words": words,
                "modes": modes,
                "indents": indents,
                "base_indent": item["base_indent"],
            }
            lengths = {len(tokenized[k]) for k in ("input_ids", "words", "modes", "indents")}
            if len(lengths) != 1:
                len_map = {k: len(tokenized[k]) for k in ("input_ids", "words", "modes", "indents")}
                raise ValueError(f"Tokenized sequence lengths do not match: {len_map}")
            tokenized_results.append(tokenized)

        return tokenized_results

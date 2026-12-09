use crate::processors::base::{ContentRegion, DocumentProcessor};
use anyhow::Result;
use tree_sitter::{Node, Parser};

pub struct LatexProcessor {
    parser: Parser,
}

const SKIPPED_ENVIRONMENTS: &[&str] = &[
    "equation",
    "equation*",
    "align",
    "align*",
    "gather",
    "gather*",
    "multline",
    "multline*",
    "flalign",
    "flalign*",
    "eqnarray",
    "eqnarray*",
    "tabular",
    "tabular*",
    "tabularx",
    "table",
    "table*",
    "lstlisting",
    "verbatim",
    "minted",
    "tikzpicture",
    "algorithm",
    "algorithmic",
    "thebibliography",
    "filecontents",
    "comment",
    "pycode",
    "luacode",
    "luacode*",
    "asy",
    "asydef",
    "sagesilent",
    "sageblock",
];

const BLOCK_BARRIER_KINDS: &[&str] = &[
    "preamble",
    "class_include",
    "package_include",
    "bibstyle_include",
    "biblatex_include",
    "bibtex_include",
    "graphics_include",
    "latex_include",
    "import_include",
    "tikz_library_include",
    "new_command_definition",
    "old_command_definition",
    "let_command_definition",
    "environment_definition",
    "math_environment",
    "displayed_equation",
    "verbatim_environment",
    "listing_environment",
    "minted_environment",
    "comment_environment",
    "asy_environment",
    "asydef_environment",
    "pycode_environment",
    "luacode_environment",
    "sageblock_environment",
    "sagesilent_environment",
    "line_comment",
    "block_comment",
    "label_definition",
    "title_declaration",
    "author_declaration",
    "date_declaration",
    "glossary_entry_definition",
    "acronym_definition",
    "color_definition",
    "color_set_definition",
    "verbatim_include",
];

const SECTION_CONTAINER_KINDS: &[&str] = &[
    "part",
    "chapter",
    "section",
    "subsection",
    "subsubsection",
    "paragraph",
    "subparagraph",
];

const STANDALONE_BLOCK_COMMANDS: &[&str] = &[
    "\\centering",
    "\\hfill",
    "\\vfill",
    "\\vspace",
    "\\vspace*",
    "\\hspace",
    "\\hspace*",
    "\\noindent",
    "\\clearpage",
    "\\cleardoublepage",
    "\\newpage",
    "\\pagebreak",
    "\\medskip",
    "\\bigskip",
    "\\smallskip",
    "\\maketitle",
    "\\tableofcontents",
    "\\appendix",
    "\\input",
    "\\include",
    "\\includegraphics",
    "\\label",
    "\\pagestyle",
    "\\thispagestyle",
    "\\bibliographystyle",
    "\\bibliography",
    "\\hypersetup",
    "\\setcounter",
    "\\addtocounter",
    "\\setlength",
    "\\renewcommand",
    "\\newcommand",
    "\\DeclareMathOperator",
    "\\def",
    "\\raggedright",
    "\\raggedleft",
];

const UNBREAKABLE_INLINE_KINDS: &[&str] = &[
    "inline_formula",
    "citation",
    "label_definition",
    "label_reference",
    "label_reference_range",
];

impl LatexProcessor {
    pub fn new() -> Result<Self> {
        let mut parser = Parser::new();
        let language = codebook_tree_sitter_latex::LANGUAGE;
        parser.set_language(&language.into())?;
        Ok(Self { parser })
    }

    fn environment_name<'a>(node: Node, bytes: &'a [u8]) -> Option<&'a str> {
        let begin = node.child_by_field_name("begin")?;
        let name_node = begin.child_by_field_name("name")?;
        let raw = std::str::from_utf8(&bytes[name_node.start_byte()..name_node.end_byte()]).ok()?;
        Some(raw.trim_matches(|c| c == '{' || c == '}').trim())
    }

    fn is_standalone_block_command(node: Node, bytes: &[u8]) -> bool {
        if node.kind() != "generic_command" {
            return false;
        }
        let Some(cmd_node) = node.child_by_field_name("command") else {
            return false;
        };
        let Ok(cmd) = std::str::from_utf8(&bytes[cmd_node.start_byte()..cmd_node.end_byte()])
        else {
            return false;
        };
        STANDALONE_BLOCK_COMMANDS.contains(&cmd)
    }

    fn has_blank_line_between(bytes: &[u8], prev_end: usize, next_start: usize) -> bool {
        if prev_end >= next_start || next_start > bytes.len() {
            return false;
        }
        let Ok(gap) = std::str::from_utf8(&bytes[prev_end..next_start]) else {
            return false;
        };
        let mut newline_count = 0usize;
        for ch in gap.chars() {
            if ch == '\n' {
                newline_count += 1;
                if newline_count >= 2 {
                    return true;
                }
            } else if ch != ' ' && ch != '\t' && ch != '\r' {
                newline_count = 0;
            }
        }
        false
    }

    fn collect_unbreakable_spans(
        node: Node,
        bytes: &[u8],
        region_start: usize,
        region_end: usize,
        spans: &mut Vec<(usize, usize)>,
    ) {
        if node.end_byte() <= region_start || node.start_byte() >= region_end {
            return;
        }

        if UNBREAKABLE_INLINE_KINDS.contains(&node.kind()) {
            let mut s = node.start_byte().max(region_start);
            let e = node.end_byte().min(region_end);
            // Include an immediately preceding non-breaking space tie (~)
            if s > region_start && bytes[s - 1] == b'~' {
                s -= 1;
            }
            if s < e {
                spans.push((s - region_start, e - region_start));
            }
            return;
        }

        let mut cursor = node.walk();
        for child in node.children(&mut cursor) {
            Self::collect_unbreakable_spans(child, bytes, region_start, region_end, spans);
        }
    }

    fn infer_continuation_indent(bytes: &[u8], start_byte: usize, end_byte: usize) -> String {
        // Check whether the region starts immediately after leading whitespace on its opening line.
        let mut line_start = start_byte;
        while line_start > 0 && bytes[line_start - 1] != b'\n' {
            line_start -= 1;
        }
        let prefix = &bytes[line_start..start_byte];
        if !prefix.is_empty()
            && prefix.iter().all(|&b| b == b' ' || b == b'\t')
            && let Ok(s) = std::str::from_utf8(prefix)
        {
            return s.to_string();
        }

        // If the region begins mid-line (e.g., inside `\caption[...]{...}`), inspect
        // the leading whitespace of the first continuation line inside the region.
        if let Ok(region_str) = std::str::from_utf8(&bytes[start_byte..end_byte]) {
            for line in region_str.lines().skip(1) {
                if line.trim().is_empty() {
                    continue;
                }
                let indent: String = line
                    .chars()
                    .take_while(|&c| c == ' ' || c == '\t')
                    .collect();
                if !indent.is_empty() {
                    return indent;
                }
                break;
            }
        }

        // Fall back to the opening line's leading indentation, if any.
        let mut ws_end = line_start;
        while ws_end < start_byte && (bytes[ws_end] == b' ' || bytes[ws_end] == b'\t') {
            ws_end += 1;
        }
        std::str::from_utf8(&bytes[line_start..ws_end])
            .unwrap_or("")
            .to_string()
    }

    /// Split `[start_byte..end_byte]` on blank lines (`\n[ \t\r]*\n`) to preserve
    /// paragraph boundaries inside a single tree-sitter `text` node.
    fn split_on_blank_lines(
        bytes: &[u8],
        start_byte: usize,
        end_byte: usize,
    ) -> Vec<(usize, usize)> {
        let mut ranges = Vec::new();
        let mut cur_start = start_byte;
        let mut i = start_byte;

        while i < end_byte {
            if bytes[i] == b'\n' {
                let mut j = i + 1;
                while j < end_byte && (bytes[j] == b' ' || bytes[j] == b'\t' || bytes[j] == b'\r') {
                    j += 1;
                }
                if j < end_byte && bytes[j] == b'\n' {
                    // Found a blank line starting at `i`. Emit [cur_start..i].
                    if cur_start < i {
                        ranges.push((cur_start, i));
                    }
                    // Advance past all consecutive blank lines and leading indent on next paragraph.
                    let mut k = j + 1;
                    while k < end_byte {
                        while k < end_byte
                            && (bytes[k] == b' ' || bytes[k] == b'\t' || bytes[k] == b'\r')
                        {
                            k += 1;
                        }
                        if k < end_byte && bytes[k] == b'\n' {
                            k += 1;
                        } else {
                            // `k` now points to the first non-whitespace byte of the next paragraph
                            // (keeping its leading indent outside the region so line 1 indent stays intact).
                            cur_start = k;
                            break;
                        }
                    }
                    if k >= end_byte {
                        cur_start = end_byte;
                    }
                    i = cur_start;
                    continue;
                }
            }
            i += 1;
        }

        if cur_start < end_byte {
            ranges.push((cur_start, end_byte));
        }
        ranges
    }

    fn flush_prose_run(run_nodes: &mut Vec<Node>, bytes: &[u8], regions: &mut Vec<ContentRegion>) {
        if run_nodes.is_empty() {
            return;
        }

        let start_byte = run_nodes.first().unwrap().start_byte();
        let end_byte = run_nodes.last().unwrap().end_byte();

        for (sub_start, sub_end) in Self::split_on_blank_lines(bytes, start_byte, end_byte) {
            if let Ok(slice) = std::str::from_utf8(&bytes[sub_start..sub_end])
                && !slice.trim().is_empty()
            {
                let mut unbreakable_spans = Vec::new();
                for &n in run_nodes.iter() {
                    Self::collect_unbreakable_spans(
                        n,
                        bytes,
                        sub_start,
                        sub_end,
                        &mut unbreakable_spans,
                    );
                }
                let continuation_indent =
                    Self::infer_continuation_indent(bytes, sub_start, sub_end);

                regions.push(ContentRegion {
                    text: slice.to_string(),
                    start_byte: sub_start,
                    end_byte: sub_end,
                    continuation_prefix: String::new(),
                    continuation_indent,
                    unbreakable_spans,
                    latex_mode: true,
                });
            }
        }

        run_nodes.clear();
    }

    fn process_caption(node: Node, bytes: &[u8], regions: &mut Vec<ContentRegion>) {
        let Some(long_group) = node.child_by_field_name("long") else {
            return;
        };
        let g_start = long_group.start_byte();
        let g_end = long_group.end_byte();
        if g_end <= g_start + 2 || bytes[g_start] != b'{' || bytes[g_end - 1] != b'}' {
            return;
        }

        let inner_start = g_start + 1;
        let inner_end = g_end - 1;
        let Ok(slice) = std::str::from_utf8(&bytes[inner_start..inner_end]) else {
            return;
        };
        if slice.trim().is_empty() {
            return;
        }

        let mut unbreakable_spans = Vec::new();
        Self::collect_unbreakable_spans(
            long_group,
            bytes,
            inner_start,
            inner_end,
            &mut unbreakable_spans,
        );
        let continuation_indent = Self::infer_continuation_indent(bytes, inner_start, inner_end);

        regions.push(ContentRegion {
            text: slice.to_string(),
            start_byte: inner_start,
            end_byte: inner_end,
            continuation_prefix: String::new(),
            continuation_indent,
            unbreakable_spans,
            latex_mode: true,
        });
    }

    fn is_inline_continuation_percent(child: Node, bytes: &[u8], prose_run: &[Node]) -> bool {
        if child.kind() != "line_comment" || prose_run.is_empty() {
            return false;
        }
        let Ok(comment_text) = std::str::from_utf8(&bytes[child.start_byte()..child.end_byte()])
        else {
            return false;
        };
        if comment_text.trim() != "%" {
            return false;
        }
        let prev_end = prose_run.last().unwrap().end_byte();
        prev_end <= child.start_byte() && !bytes[prev_end..child.start_byte()].contains(&b'\n')
    }

    fn walk_container(node: Node, bytes: &[u8], regions: &mut Vec<ContentRegion>) {
        // For sectioning nodes, skip the heading fields (`command`, `toc`, `text`).
        let skip_ids: Vec<usize> = if SECTION_CONTAINER_KINDS.contains(&node.kind()) {
            ["command", "toc", "text"]
                .iter()
                .filter_map(|f| node.child_by_field_name(f).map(|n| n.id()))
                .collect()
        } else if node.kind() == "enum_item" {
            ["command", "label"]
                .iter()
                .filter_map(|f| node.child_by_field_name(f).map(|n| n.id()))
                .collect()
        } else if node.kind() == "generic_environment" {
            ["begin", "end"]
                .iter()
                .filter_map(|f| node.child_by_field_name(f).map(|n| n.id()))
                .collect()
        } else {
            Vec::new()
        };

        let mut prose_run: Vec<Node> = Vec::new();
        let mut cursor = node.walk();

        for child in node.children(&mut cursor) {
            if skip_ids.contains(&child.id()) {
                Self::flush_prose_run(&mut prose_run, bytes, regions);
                continue;
            }

            let kind = child.kind();

            if !Self::is_inline_continuation_percent(child, bytes, &prose_run)
                && (BLOCK_BARRIER_KINDS.contains(&kind)
                    || Self::is_standalone_block_command(child, bytes))
            {
                Self::flush_prose_run(&mut prose_run, bytes, regions);
                continue;
            }

            if kind == "caption" {
                Self::flush_prose_run(&mut prose_run, bytes, regions);
                Self::process_caption(child, bytes, regions);
                continue;
            }

            if SECTION_CONTAINER_KINDS.contains(&kind) || kind == "enum_item" {
                Self::flush_prose_run(&mut prose_run, bytes, regions);
                Self::walk_container(child, bytes, regions);
                continue;
            }

            if kind == "generic_environment" {
                Self::flush_prose_run(&mut prose_run, bytes, regions);
                if let Some(env_name) = Self::environment_name(child, bytes)
                    && SKIPPED_ENVIRONMENTS.contains(&env_name)
                {
                    continue;
                }
                Self::walk_container(child, bytes, regions);
                continue;
            }

            if kind == "text" {
                let mut text_cursor = child.walk();
                let has_comment = child
                    .children(&mut text_cursor)
                    .any(|c| c.kind() == "line_comment");
                if has_comment {
                    let mut inner_cursor = child.walk();
                    for inner in child.children(&mut inner_cursor) {
                        let inner_kind = inner.kind();
                        if !Self::is_inline_continuation_percent(inner, bytes, &prose_run)
                            && BLOCK_BARRIER_KINDS.contains(&inner_kind)
                        {
                            Self::flush_prose_run(&mut prose_run, bytes, regions);
                            continue;
                        }
                        if let Some(prev) = prose_run.last()
                            && Self::has_blank_line_between(
                                bytes,
                                prev.end_byte(),
                                inner.start_byte(),
                            )
                        {
                            Self::flush_prose_run(&mut prose_run, bytes, regions);
                        }
                        prose_run.push(inner);
                    }
                    continue;
                }
            }

            if let Some(prev) = prose_run.last()
                && Self::has_blank_line_between(bytes, prev.end_byte(), child.start_byte())
            {
                Self::flush_prose_run(&mut prose_run, bytes, regions);
            }
            prose_run.push(child);
        }

        Self::flush_prose_run(&mut prose_run, bytes, regions);
    }
}

impl DocumentProcessor for LatexProcessor {
    fn identify_content_regions(&mut self, text: &str) -> Result<Vec<ContentRegion>> {
        let bytes = text.as_bytes();
        let tree = match self.parser.parse(bytes, None) {
            Some(t) => t,
            None => anyhow::bail!("Tree-sitter failed to parse LaTeX document"),
        };

        let mut regions = Vec::new();
        Self::walk_container(tree.root_node(), bytes, &mut regions);
        Ok(regions)
    }
}

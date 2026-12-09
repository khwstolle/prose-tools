use crate::processors::base::{ContentRegion, DocumentProcessor};
use anyhow::Result;
use tree_sitter::{Node, Parser, Range};

pub struct MarkdownProcessor {
    block_parser: Parser,
    inline_parser: Parser,
}

const SKIPPED_BLOCK_KINDS: &[&str] = &[
    "atx_heading",
    "setext_heading",
    "fenced_code_block",
    "indented_code_block",
    "html_block",
    "pipe_table",
    "minus_metadata",
    "plus_metadata",
    "link_reference_definition",
    "thematic_break",
];

const UNBREAKABLE_INLINE_KINDS: &[&str] = &[
    "code_span",
    "inline_link",
    "full_reference_link",
    "collapsed_reference_link",
    "image",
    "uri_autolink",
    "email_autolink",
    "html_tag",
    "latex_block",
];

impl MarkdownProcessor {
    pub fn new() -> Result<Self> {
        let mut block_parser = Parser::new();
        block_parser.set_language(&tree_sitter_md::LANGUAGE.into())?;

        let mut inline_parser = Parser::new();
        inline_parser.set_language(&tree_sitter_md::INLINE_LANGUAGE.into())?;

        Ok(Self {
            block_parser,
            inline_parser,
        })
    }

    fn compute_continuation(
        paragraph_node: Node,
        bytes: &[u8],
        line_start: usize,
        start_byte: usize,
    ) -> (String, String) {
        let mut prefix_end = start_byte;

        if let Some(parent) = paragraph_node.parent()
            && parent.kind() == "list_item"
        {
            let mut has_task_marker = false;
            let mut list_marker_end = None;
            let mut cursor = parent.walk();
            for child in parent.children(&mut cursor) {
                match child.kind() {
                    "task_list_marker_checked" | "task_list_marker_unchecked" => {
                        has_task_marker = true;
                    }
                    "list_marker_minus"
                    | "list_marker_plus"
                    | "list_marker_star"
                    | "list_marker_dot"
                    | "list_marker_parenthesis"
                        if child.start_byte() >= line_start && child.end_byte() <= start_byte =>
                    {
                        list_marker_end = Some(child.end_byte());
                    }
                    _ => {}
                }
            }
            if has_task_marker && let Some(marker_end) = list_marker_end {
                prefix_end = marker_end;
            }
        }

        let mapped: String = std::str::from_utf8(&bytes[line_start..prefix_end])
            .unwrap_or("")
            .chars()
            .map(|ch| match ch {
                '>' | ' ' | '\t' => ch,
                _ => ' ',
            })
            .collect();

        if let Some(last_gt) = mapped.rfind('>') {
            let mut split_at = last_gt + 1;
            if mapped[split_at..].starts_with(' ') {
                split_at += 1;
            }
            (
                mapped[..split_at].to_string(),
                mapped[split_at..].to_string(),
            )
        } else {
            (String::new(), mapped)
        }
    }

    fn inline_ranges(inline_node: Node) -> Vec<Range> {
        let mut current = inline_node.range();
        let mut ranges = Vec::new();
        let mut cursor = inline_node.walk();

        if cursor.goto_first_child() {
            loop {
                let child = cursor.node();
                if child.is_named() {
                    let child_range = child.range();
                    if current.start_byte < child_range.start_byte {
                        ranges.push(Range {
                            start_byte: current.start_byte,
                            start_point: current.start_point,
                            end_byte: child_range.start_byte,
                            end_point: child_range.start_point,
                        });
                    }
                    current.start_byte = child_range.end_byte;
                    current.start_point = child_range.end_point;
                }
                if !cursor.goto_next_sibling() {
                    break;
                }
            }
        }

        if current.start_byte < current.end_byte {
            ranges.push(current);
        }
        ranges
    }

    fn collect_inline_features(
        node: Node,
        region_start: usize,
        region_end: usize,
        unbreakable_spans: &mut Vec<(usize, usize)>,
        hard_breaks: &mut Vec<(usize, usize)>,
    ) {
        if node.end_byte() <= region_start || node.start_byte() >= region_end {
            return;
        }

        let kind = node.kind();
        if kind == "hard_line_break" {
            let s = node.start_byte().max(region_start);
            let e = node.end_byte().min(region_end);
            if s < e {
                hard_breaks.push((s, e));
            }
            return;
        }

        if UNBREAKABLE_INLINE_KINDS.contains(&kind) {
            let s = node.start_byte().max(region_start);
            let e = node.end_byte().min(region_end);
            if s < e {
                unbreakable_spans.push((s, e));
            }
            return;
        }

        let mut cursor = node.walk();
        for child in node.children(&mut cursor) {
            Self::collect_inline_features(
                child,
                region_start,
                region_end,
                unbreakable_spans,
                hard_breaks,
            );
        }
    }

    fn emit_paragraph_regions(
        &mut self,
        paragraph_node: Node,
        bytes: &[u8],
        regions: &mut Vec<ContentRegion>,
    ) {
        let mut cursor = paragraph_node.walk();
        let Some(inline_node) = paragraph_node
            .children(&mut cursor)
            .find(|c| c.kind() == "inline")
        else {
            return;
        };

        let start_byte = inline_node.start_byte();
        let mut end_byte = inline_node.end_byte();
        while end_byte > start_byte
            && (bytes[end_byte - 1] == b'\n' || bytes[end_byte - 1] == b'\r')
        {
            end_byte -= 1;
        }
        if start_byte >= end_byte {
            return;
        }
        let Ok(full_text) = std::str::from_utf8(&bytes[start_byte..end_byte]) else {
            return;
        };
        if full_text.trim().is_empty() {
            return;
        }

        let mut line_start = start_byte;
        while line_start > 0 && bytes[line_start - 1] != b'\n' {
            line_start -= 1;
        }
        let (continuation_prefix, continuation_indent) =
            Self::compute_continuation(paragraph_node, bytes, line_start, start_byte);

        let mut raw_unbreakable = Vec::new();
        let mut hard_breaks = Vec::new();
        let included_ranges = Self::inline_ranges(inline_node);
        if !included_ranges.is_empty()
            && self
                .inline_parser
                .set_included_ranges(&included_ranges)
                .is_ok()
            && let Some(inline_tree) = self.inline_parser.parse(bytes, None)
        {
            Self::collect_inline_features(
                inline_tree.root_node(),
                start_byte,
                end_byte,
                &mut raw_unbreakable,
                &mut hard_breaks,
            );
        }

        if hard_breaks.is_empty() {
            let unbreakable_spans = raw_unbreakable
                .into_iter()
                .map(|(s, e)| (s - start_byte, e - start_byte))
                .collect();
            regions.push(ContentRegion {
                text: full_text.to_string(),
                start_byte,
                end_byte,
                continuation_prefix,
                continuation_indent,
                unbreakable_spans,
                latex_mode: false,
            });
            return;
        }

        hard_breaks.sort_unstable();
        let has_blockquote = continuation_prefix.contains('>');
        let mut seg_start = start_byte;

        for (hb_start, hb_end) in hard_breaks {
            let mut seg_end = hb_start.min(end_byte);
            while seg_end > seg_start
                && (bytes[seg_end - 1] == b'\n' || bytes[seg_end - 1] == b'\r')
            {
                seg_end -= 1;
            }
            if seg_start < seg_end
                && let Ok(slice) = std::str::from_utf8(&bytes[seg_start..seg_end])
                && !slice.trim().is_empty()
            {
                let spans = raw_unbreakable
                    .iter()
                    .filter(|&&(s, e)| s >= seg_start && e <= seg_end)
                    .map(|&(s, e)| (s - seg_start, e - seg_start))
                    .collect();
                regions.push(ContentRegion {
                    text: slice.to_string(),
                    start_byte: seg_start,
                    end_byte: seg_end,
                    continuation_prefix: continuation_prefix.clone(),
                    continuation_indent: continuation_indent.clone(),
                    unbreakable_spans: spans,
                    latex_mode: false,
                });
            }

            let mut next = hb_end.min(end_byte);
            while next < end_byte {
                if bytes[next] == b' '
                    || bytes[next] == b'\t'
                    || (has_blockquote && bytes[next] == b'>')
                {
                    next += 1;
                } else {
                    break;
                }
            }
            seg_start = next;
        }

        if seg_start < end_byte
            && let Ok(slice) = std::str::from_utf8(&bytes[seg_start..end_byte])
            && !slice.trim().is_empty()
        {
            let spans = raw_unbreakable
                .iter()
                .filter(|&&(s, e)| s >= seg_start && e <= end_byte)
                .map(|&(s, e)| (s - seg_start, e - seg_start))
                .collect();
            regions.push(ContentRegion {
                text: slice.to_string(),
                start_byte: seg_start,
                end_byte,
                continuation_prefix,
                continuation_indent,
                unbreakable_spans: spans,
                latex_mode: false,
            });
        }
    }

    fn walk_blocks(&mut self, node: Node, bytes: &[u8], regions: &mut Vec<ContentRegion>) {
        let kind = node.kind();

        if SKIPPED_BLOCK_KINDS.contains(&kind) {
            return;
        }

        if kind == "paragraph" {
            self.emit_paragraph_regions(node, bytes, regions);
            return;
        }

        let mut cursor = node.walk();
        for child in node.children(&mut cursor) {
            self.walk_blocks(child, bytes, regions);
        }
    }
}

impl DocumentProcessor for MarkdownProcessor {
    fn identify_content_regions(&mut self, text: &str) -> Result<Vec<ContentRegion>> {
        let bytes = text.as_bytes();
        let tree = match self.block_parser.parse(bytes, None) {
            Some(t) => t,
            None => anyhow::bail!("Tree-sitter failed to parse markdown"),
        };

        let mut regions = Vec::new();
        self.walk_blocks(tree.root_node(), bytes, &mut regions);
        Ok(regions)
    }
}

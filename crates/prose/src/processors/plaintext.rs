use crate::processors::base::{ContentRegion, DocumentProcessor};
use anyhow::Result;

#[derive(Default)]
pub struct PlaintextProcessor;

impl PlaintextProcessor {
    pub fn new() -> Self {
        Self
    }
}

impl DocumentProcessor for PlaintextProcessor {
    fn identify_content_regions(&mut self, text: &str) -> Result<Vec<ContentRegion>> {
        let bytes = text.as_bytes();
        let mut regions = Vec::new();
        let mut pos = 0usize;
        let mut para_start: Option<usize> = None;
        let mut para_end = 0usize;

        while pos < bytes.len() {
            let line_start = pos;
            let mut line_end = pos;
            while line_end < bytes.len() && bytes[line_end] != b'\n' {
                line_end += 1;
            }
            let content_end = if line_end > line_start && bytes[line_end - 1] == b'\r' {
                line_end - 1
            } else {
                line_end
            };

            let is_blank = bytes[line_start..content_end]
                .iter()
                .all(|&b| b == b' ' || b == b'\t' || b == b'\r');

            if is_blank {
                if let Some(start) = para_start.take()
                    && start < para_end
                {
                    regions.push(ContentRegion {
                        text: text[start..para_end].to_string(),
                        start_byte: start,
                        end_byte: para_end,
                        continuation_prefix: String::new(),
                        continuation_indent: String::new(),
                        unbreakable_spans: Vec::new(),
                        latex_mode: false,
                    });
                }
            } else {
                if para_start.is_none() {
                    para_start = Some(line_start);
                }
                para_end = content_end;
            }

            pos = if line_end < bytes.len() {
                line_end + 1
            } else {
                bytes.len()
            };
        }

        if let Some(start) = para_start
            && start < para_end
        {
            regions.push(ContentRegion {
                text: text[start..para_end].to_string(),
                start_byte: start,
                end_byte: para_end,
                continuation_prefix: String::new(),
                continuation_indent: String::new(),
                unbreakable_spans: Vec::new(),
                latex_mode: false,
            });
        }

        Ok(regions)
    }
}

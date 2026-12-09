use anyhow::Result;

pub struct ContentRegion {
    pub text: String,
    pub start_byte: usize,
    pub end_byte: usize,
    pub continuation_prefix: String,
    pub continuation_indent: String,
    pub unbreakable_spans: Vec<(usize, usize)>,
    pub latex_mode: bool,
}

pub trait DocumentProcessor {
    fn identify_content_regions(&mut self, text: &str) -> Result<Vec<ContentRegion>>;

    fn process_regions(
        &mut self,
        text: &str,
        format_fn: &mut dyn FnMut(&ContentRegion) -> Result<String>,
    ) -> Result<String> {
        let regions = self.identify_content_regions(text)?;
        if regions.is_empty() {
            return Ok(text.to_string());
        }

        let mut output = String::with_capacity(text.len());
        let mut last_end = 0;

        for region in regions {
            if region.start_byte > last_end {
                output.push_str(&text[last_end..region.start_byte]);
            }

            let formatted = format_fn(&region)?;
            output.push_str(&formatted);
            last_end = region.end_byte;
        }

        if last_end < text.len() {
            output.push_str(&text[last_end..]);
        }

        Ok(output)
    }

    fn process_text(
        &mut self,
        text: &str,
        format_fn: &mut dyn FnMut(&str, &str, &str) -> Result<String>,
    ) -> Result<String> {
        self.process_regions(text, &mut |region| {
            format_fn(
                &region.text,
                &region.continuation_prefix,
                &region.continuation_indent,
            )
        })
    }
}

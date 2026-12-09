pub mod base;
pub mod latex;
pub mod markdown;
pub mod plaintext;

pub use base::DocumentProcessor;
pub use latex::LatexProcessor;
pub use markdown::MarkdownProcessor;
pub use plaintext::PlaintextProcessor;

/// Resolve a normalized document format (`"latex"`, `"markdown"`, or `"plaintext"`)
/// from an explicit override or a file path extension.
pub fn infer_file_type(
    file_type: Option<&str>,
    path_hint: Option<&std::path::Path>,
) -> Option<&'static str> {
    if let Some(ft) = file_type {
        return match ft.to_ascii_lowercase().as_str() {
            "latex" | "tex" => Some("latex"),
            "markdown" | "md" => Some("markdown"),
            "plaintext" | "txt" => Some("plaintext"),
            _ => None,
        };
    }

    if let Some(ext) = path_hint
        .and_then(|p| p.extension())
        .and_then(|e| e.to_str())
    {
        return match ext.to_ascii_lowercase().as_str() {
            "tex" | "latex" => Some("latex"),
            "md" | "markdown" => Some("markdown"),
            "txt" => Some("plaintext"),
            _ => None,
        };
    }

    None
}

pub fn validate_file_type(file_type: &str) -> anyhow::Result<&'static str> {
    infer_file_type(Some(file_type), None).ok_or_else(|| {
        anyhow::anyhow!(
            "Unsupported document type: {:?} (expected \"latex\", \"markdown\", or \"plaintext\")",
            file_type
        )
    })
}

pub fn get_processor(
    file_type: Option<&str>,
    path_hint: Option<&std::path::Path>,
) -> anyhow::Result<Box<dyn DocumentProcessor>> {
    let resolved = match file_type {
        Some(ft) => Some(validate_file_type(ft)?),
        None => infer_file_type(None, path_hint),
    };

    match resolved {
        Some("latex") => Ok(Box::new(LatexProcessor::new()?)),
        Some("markdown") => Ok(Box::new(MarkdownProcessor::new()?)),
        Some("plaintext") | None => Ok(Box::new(PlaintextProcessor::new())),
        Some(other) => anyhow::bail!("Unsupported document type: {:?}", other),
    }
}

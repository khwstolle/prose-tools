use prose::processors::{DocumentProcessor, LatexProcessor, MarkdownProcessor};
use std::fs;
use std::path::Path;

fn in_workspace() -> bool {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../Cargo.toml")
        .is_file()
}

#[test]
fn test_example_latex_document_isolation_and_identity() {
    if !in_workspace() {
        return;
    }
    let sample_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/sample_paper.tex");
    assert!(
        sample_path.is_file(),
        "Missing example file: {}",
        sample_path.display()
    );
    let content =
        fs::read_to_string(&sample_path).expect("Failed to read examples/sample_paper.tex");

    let mut processor = LatexProcessor::new().expect("Failed to initialize LaTeX processor");
    let regions = processor
        .identify_content_regions(&content)
        .expect("Failed to identify LaTeX regions");

    assert!(
        !regions.is_empty(),
        "Expected prose regions in sample_paper.tex"
    );
    for r in &regions {
        assert!(!r.text.contains("\\documentclass"));
        assert!(!r.text.contains("\\lambda (x - c t)"));
        assert!(!r.text.contains("\\sqrt{1 - v^2 / c^2}"));
    }

    let has_unbreakable = regions.iter().any(|r| !r.unbreakable_spans.is_empty());
    assert!(
        has_unbreakable,
        "Expected inline math or citation spans in sample_paper.tex"
    );

    let identity = processor
        .process_text(&content, &mut |chunk, _, _| Ok(chunk.to_string()))
        .expect("Failed identity LaTeX pass");
    assert_eq!(content, identity);
}

#[test]
fn test_example_markdown_document_isolation_and_identity() {
    if !in_workspace() {
        return;
    }
    let sample_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/sample_notes.md");
    assert!(
        sample_path.is_file(),
        "Missing example file: {}",
        sample_path.display()
    );
    let content =
        fs::read_to_string(&sample_path).expect("Failed to read examples/sample_notes.md");

    let mut processor = MarkdownProcessor::new().expect("Failed to initialize Markdown processor");
    let regions = processor
        .identify_content_regions(&content)
        .expect("Failed to identify Markdown regions");

    assert!(
        !regions.is_empty(),
        "Expected prose regions in sample_notes.md"
    );
    for r in &regions {
        assert!(!r.text.contains("def greet("));
    }

    let identity = processor
        .process_text(&content, &mut |chunk, _, _| Ok(chunk.to_string()))
        .expect("Failed identity Markdown pass");
    assert_eq!(content, identity);
}

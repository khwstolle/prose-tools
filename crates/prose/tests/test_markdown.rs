use prose::algorithms::OptimizationParams;
use prose::commands::collect_target_files;
use prose::formatter::format_document;
use prose::model::{load_model, resolve_model_dir};
use prose::processors::{
    DocumentProcessor, MarkdownProcessor, PlaintextProcessor, get_processor, infer_file_type,
};
use std::fs;
use std::path::{Path, PathBuf};

#[test]
fn test_markdown_code_block_isolation() {
    let mut processor = MarkdownProcessor::new().expect("Failed to initialize markdown processor");
    let input = "# Title\n\n```python\ndef foo():\n    return 42\n```\n\nParagraph text here.\n";

    let regions = processor
        .identify_content_regions(input)
        .expect("Failed to identify regions");

    assert_eq!(regions.len(), 1);
    assert_eq!(regions[0].text, "Paragraph text here.");
    for r in &regions {
        assert!(!r.text.contains("def foo()"));
        assert!(!r.text.contains("return 42"));
    }
}

#[test]
fn test_markdown_fixtures_preservation() {
    if !Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../Cargo.toml")
        .is_file()
    {
        return;
    }
    let fixtures_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
    assert!(
        fixtures_dir.is_dir(),
        "Missing fixtures dir: {}",
        fixtures_dir.display()
    );

    let mut md_count = 0usize;
    let entries = fs::read_dir(&fixtures_dir).expect("Failed to read fixtures dir");
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) == Some("md") {
            md_count += 1;
            let content = fs::read_to_string(&path).expect("Failed to read fixture");
            let mut processor =
                get_processor(Some("markdown"), Some(&path)).expect("Failed to create processor");

            let regions = processor
                .identify_content_regions(&content)
                .expect("Failed to identify fixture regions");
            for region in &regions {
                assert!(
                    !region.text.starts_with('\n')
                        && !region.text.starts_with('\r')
                        && !region.text.ends_with('\n')
                        && !region.text.ends_with('\r'),
                    "Region in {} has leading/trailing line break: {:?}",
                    path.display(),
                    region.text
                );
            }

            let processed = processor
                .process_text(&content, &mut |chunk, _, _| Ok(chunk.to_string()))
                .expect("Failed to process text without modifications");

            assert_eq!(
                content,
                processed,
                "Fixture {} failed identity preservation",
                path.display()
            );
        }
    }
    assert!(md_count > 0, "Expected at least one .md fixture");
}

#[test]
fn test_markdown_skips_non_prose_blocks() {
    let mut processor = MarkdownProcessor::new().expect("Failed to initialize markdown processor");
    let input = concat!(
        "---\ntitle: Sample frontmatter\nauthor: Test\n---\n\n",
        "# Long ATX heading that spans well past two tokens and must remain untouched\n\n",
        "Setext heading that also spans multiple words\n==============================================\n\n",
        "| Column 1 | Column 2 with very long text inside table cell |\n",
        "|----------|--------------------------------------------------|\n",
        "| Cell A   | Cell B with more long text inside the table      |\n\n",
        "```rust\nfn example_in_fenced_code() { let x = 1; }\n```\n\n",
        "    indented code line that must remain completely untouched\n\n",
        "<div>\n  Raw HTML block that must remain completely untouched.\n</div>\n\n",
        "---\n\n",
        "[ref]: https://example.com \"Long reference definition title that must stay intact\"\n",
    );

    let regions = processor
        .identify_content_regions(input)
        .expect("Failed to identify regions");
    assert!(
        regions.is_empty(),
        "Expected zero prose regions, found {}: {:?}",
        regions.len(),
        regions.iter().map(|r| &r.text).collect::<Vec<_>>()
    );
}

#[test]
fn test_markdown_continuation_prefix_and_indent() {
    let mut processor = MarkdownProcessor::new().expect("Failed to initialize markdown processor");
    let input = concat!(
        "- Bullet item one.\n",
        "1. Numbered item one.\n",
        "10. Wide ordered item.\n",
        "1. Outer ordered.\n",
        "   - Middle bullet.\n",
        "     1. Deep ordered.\n",
        "- [x] Task item one.\n",
        "  - [ ] Nested task item.\n",
        "> First quote.\n",
        "> > Nested quote.\n",
    );

    let regions = processor
        .identify_content_regions(input)
        .expect("Failed to identify regions");
    let summary: Vec<(&str, &str, &str)> = regions
        .iter()
        .map(|r| {
            (
                r.text.as_str(),
                r.continuation_prefix.as_str(),
                r.continuation_indent.as_str(),
            )
        })
        .collect();

    assert_eq!(
        summary,
        vec![
            ("Bullet item one.", "", "  "),
            ("Numbered item one.", "", "   "),
            ("Wide ordered item.", "", "    "),
            ("Outer ordered.", "", "   "),
            ("Middle bullet.", "", "     "),
            ("Deep ordered.", "", "        "),
            ("Task item one.", "", "  "),
            ("Nested task item.", "", "    "),
            ("First quote.", "> ", ""),
            ("Nested quote.", "> > ", ""),
        ]
    );
}

#[test]
fn test_markdown_unbreakable_code_spans_and_links() {
    let mut processor = MarkdownProcessor::new().expect("Failed to initialize markdown processor");
    let input = "Paragraph with `inline code span` and [inline link](https://example.com/a/b).\n";

    let regions = processor
        .identify_content_regions(input)
        .expect("Failed to identify regions");
    assert_eq!(regions.len(), 1);
    let r = &regions[0];
    let extracted: Vec<&str> = r
        .unbreakable_spans
        .iter()
        .map(|&(s, e)| &r.text[s..e])
        .collect();

    assert!(
        extracted.contains(&"`inline code span`"),
        "Missing code span in {:?}",
        extracted
    );
    assert!(
        extracted.contains(&"[inline link](https://example.com/a/b)"),
        "Missing inline link in {:?}",
        extracted
    );
}

#[test]
fn test_plaintext_preserves_eof_and_blank_lines() {
    let mut processor = PlaintextProcessor::new();
    let input = "First paragraph.\n\n\nSecond paragraph.\n";
    let regions = processor
        .identify_content_regions(input)
        .expect("Failed to identify plaintext regions");
    assert_eq!(regions.len(), 2);
    assert_eq!(regions[0].text, "First paragraph.");
    assert_eq!(regions[1].text, "Second paragraph.");

    let identity = processor
        .process_text(input, &mut |chunk, _, _| Ok(chunk.to_string()))
        .expect("Failed plaintext identity pass");
    assert_eq!(input, identity);
}

#[test]
fn test_plaintext_splits_crlf_paragraphs_and_rejects_unknown_file_type() {
    assert!(get_processor(Some("rst"), None).is_err());

    let mut processor = PlaintextProcessor::new();
    let input = "First paragraph.\r\n\r\nSecond paragraph.\r\n";
    let regions = processor
        .identify_content_regions(input)
        .expect("Failed to identify CRLF plaintext regions");
    assert_eq!(regions.len(), 2);
    assert_eq!(regions[0].text, "First paragraph.");
    assert_eq!(regions[1].text, "Second paragraph.");

    let identity = processor
        .process_text(input, &mut |chunk, _, _| Ok(chunk.to_string()))
        .expect("Failed CRLF plaintext identity pass");
    assert_eq!(input, identity);
}

fn count_list_marker_lines(text: &str) -> usize {
    text.lines()
        .filter(|line| {
            let trimmed = line.trim_start();
            if trimmed.starts_with("- ") || trimmed.starts_with("* ") || trimmed.starts_with("+ ") {
                return true;
            }
            let digits = trimmed.bytes().take_while(|b| b.is_ascii_digit()).count();
            digits > 0
                && (trimmed[digits..].starts_with(". ") || trimmed[digits..].starts_with(") "))
        })
        .count()
}

#[test]
#[ignore = "downloads or uses cached mini model weights (set PROSE_TEST_MODEL_DIR to override)"]
fn test_markdown_end_to_end_formatting_invariants() {
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let model_override = std::env::var("PROSE_TEST_MODEL_DIR").ok();
    let model_dir = resolve_model_dir(Some(model_override.as_deref().unwrap_or("mini")))
        .expect("Failed to resolve mini model");
    let loaded = load_model(&model_dir).expect("Failed to load mini model");

    let mut targets: Vec<PathBuf> = vec![
        repo_root.join("README.md"),
        repo_root.join("examples/README.md"),
        repo_root.join("examples/sample_notes.md"),
    ];
    for dir in [repo_root.join("docs"), repo_root.join("tests/fixtures")] {
        for entry in fs::read_dir(&dir).expect("Failed to read markdown directory") {
            let path = entry.expect("Invalid dir entry").path();
            if path.extension().and_then(|e| e.to_str()) == Some("md") {
                targets.push(path);
            }
        }
    }

    let params = OptimizationParams::default();
    for path in targets {
        let input = fs::read_to_string(&path).expect("Failed to read markdown target");
        let formatted = format_document(&loaded, &input, None, Some(&path), "optimal", &params)
            .expect("Failed to format markdown target");

        assert_eq!(
            input.ends_with('\n'),
            formatted.ends_with('\n'),
            "EOF trailing newline changed in {}",
            path.display()
        );

        let old_blanks = input.lines().filter(|l| l.trim().is_empty()).count();
        let new_blanks = formatted.lines().filter(|l| l.trim().is_empty()).count();
        assert_eq!(
            old_blanks,
            new_blanks,
            "Blank-line count changed in {}:\n{}",
            path.display(),
            formatted
        );

        assert_eq!(
            count_list_marker_lines(&input),
            count_list_marker_lines(&formatted),
            "List items collapsed in {}:\n{}",
            path.display(),
            formatted
        );

        let formatted_twice =
            format_document(&loaded, &formatted, None, Some(&path), "optimal", &params)
                .expect("Failed second formatting pass");
        assert_eq!(
            formatted,
            formatted_twice,
            "Formatting is not idempotent for {}:\n{}",
            path.display(),
            formatted_twice
        );

        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if name == "inline_formatting.md" {
            assert!(
                formatted.contains("`inline code that should not be broken or modified`"),
                "Inline code span was split in {}:\n{}",
                path.display(),
                formatted
            );
            assert!(
                formatted.contains("`inline code that is quite long and should remain unbroken`"),
                "Long inline code span was split in {}:\n{}",
                path.display(),
                formatted
            );
        } else if name == "links.md" {
            assert!(
                formatted.contains("[this is a link with a long title that should not be broken](https://example.com/very/long/url/that/should/remain/intact)"),
                "Long inline link was split in {}:\n{}",
                path.display(),
                formatted
            );
        } else if name == "nested_quotes.md" {
            assert!(
                !formatted.contains("> > >"),
                "Duplicated blockquote markers in {}:\n{}",
                path.display(),
                formatted
            );
        } else if name == "tables.md" {
            assert!(
                formatted.contains("| Cell 1   | Cell 2 with long text that should not be wrapped by prose-tools and should remain on one line  |"),
                "Pipe table row was altered in {}:\n{}",
                path.display(),
                formatted
            );
        } else if name == "headers.md" {
            for heading in [
                "# Headers and Sections Test",
                "# Main Header",
                "## Subsection Header",
                "### Sub-subsection",
                "#### Fourth Level Header",
                "##### Fifth Level Header",
                "###### Sixth Level Header",
                "## Another Section",
            ] {
                assert!(
                    formatted.contains(heading),
                    "Heading {} was altered in {}:\n{}",
                    heading,
                    path.display(),
                    formatted
                );
            }
        }
    }
}

#[test]
fn test_collect_target_files_and_infer_file_type() {
    assert_eq!(
        infer_file_type(None, Some(Path::new("a.md"))),
        Some("markdown")
    );
    assert_eq!(
        infer_file_type(None, Some(Path::new("a.tex"))),
        Some("latex")
    );
    assert_eq!(
        infer_file_type(None, Some(Path::new("a.txt"))),
        Some("plaintext")
    );
    assert_eq!(infer_file_type(Some("md"), None), Some("markdown"));

    let tmp_dir = std::env::temp_dir().join(format!("prose_walk_test_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp_dir);
    fs::create_dir_all(tmp_dir.join("nested")).unwrap();
    fs::create_dir_all(tmp_dir.join(".git")).unwrap();

    fs::write(tmp_dir.join("doc.md"), "# Doc\n").unwrap();
    fs::write(tmp_dir.join("nested").join("paper.tex"), "Hello.\n").unwrap();
    fs::write(tmp_dir.join("ignore.rs"), "fn main() {}\n").unwrap();
    fs::write(tmp_dir.join(".git").join("ignored.md"), "# Hidden\n").unwrap();

    let collected = collect_target_files(std::slice::from_ref(&tmp_dir)).unwrap();
    assert_eq!(
        collected,
        vec![
            tmp_dir.join("doc.md"),
            tmp_dir.join("nested").join("paper.tex"),
        ]
    );

    let missing = tmp_dir.join("does-not-exist.md");
    assert!(collect_target_files(std::slice::from_ref(&missing)).is_err());

    let _ = fs::remove_dir_all(&tmp_dir);
}

#[test]
#[ignore = "downloads or uses cached mini model weights (set PROSE_TEST_MODEL_DIR to override)"]
fn test_markdown_crlf_line_endings_preserved() {
    let model_override = std::env::var("PROSE_TEST_MODEL_DIR").ok();
    let model_dir = resolve_model_dir(Some(model_override.as_deref().unwrap_or("mini")))
        .expect("Failed to resolve mini model");
    let loaded = load_model(&model_dir).expect("Failed to load mini model");

    let input = concat!(
        "# Heading\r\n\r\n",
        "First sentence with enough words to trigger wrapping across multiple lines, ",
        "followed by a second clause that continues the paragraph.\r\n",
    );
    let params = OptimizationParams::default();
    let formatted = format_document(&loaded, input, Some("markdown"), None, "optimal", &params)
        .expect("Failed to format CRLF markdown");

    assert!(formatted.ends_with("\r\n"));
    let without_crlf = formatted.replace("\r\n", "");
    assert!(
        !without_crlf.contains('\n'),
        "Inserted bare LF into CRLF document:\n{:?}",
        formatted
    );
}

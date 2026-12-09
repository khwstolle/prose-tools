use prose::algorithms::OptimizationParams;
use prose::formatter::format_document;
use prose::model::{load_model, resolve_model_dir};
use prose::processors::{DocumentProcessor, PlaintextProcessor, get_processor};
use std::fs;
use std::path::{Path, PathBuf};

fn in_workspace() -> bool {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../Cargo.toml")
        .is_file()
}

#[test]
fn test_plaintext_fixtures_preservation() {
    if !in_workspace() {
        return;
    }
    let fixtures_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
    assert!(
        fixtures_dir.is_dir(),
        "Missing fixtures dir: {}",
        fixtures_dir.display()
    );

    let mut txt_count = 0usize;
    let mut paths: Vec<PathBuf> = fs::read_dir(&fixtures_dir)
        .expect("Failed to read fixtures dir")
        .filter_map(|e| e.ok().map(|entry| entry.path()))
        .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("txt"))
        .collect();
    paths.sort();

    for path in paths {
        txt_count += 1;
        let content = fs::read_to_string(&path).expect("Failed to read plaintext fixture");
        let mut processor = get_processor(Some("plaintext"), Some(&path))
            .expect("Failed to create plaintext processor");

        let regions = processor
            .identify_content_regions(&content)
            .expect("Failed to identify plaintext fixture regions");
        assert!(
            !regions.is_empty(),
            "Expected non-empty regions in {}",
            path.display()
        );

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
            .expect("Failed plaintext fixture identity pass");
        assert_eq!(
            content,
            processed,
            "Fixture {} failed identity preservation",
            path.display()
        );
    }

    assert!(
        txt_count >= 3,
        "Expected at least 3 .txt fixtures, found {}",
        txt_count
    );
}

#[test]
fn test_plaintext_whitespace_blank_lines_and_empty_input() {
    let mut processor = PlaintextProcessor::new();

    let empty_regions = processor
        .identify_content_regions("")
        .expect("Failed on empty plaintext");
    assert!(empty_regions.is_empty());
    assert_eq!(
        processor
            .process_text("", &mut |chunk, _, _| Ok(chunk.to_string()))
            .unwrap(),
        ""
    );

    let ws_blanks = "First paragraph.\n   \n\t\nSecond paragraph.\n";
    let regions = processor
        .identify_content_regions(ws_blanks)
        .expect("Failed on whitespace-only blank lines");
    assert_eq!(regions.len(), 2);
    assert_eq!(regions[0].text, "First paragraph.");
    assert_eq!(regions[1].text, "Second paragraph.");

    let identity = processor
        .process_text(ws_blanks, &mut |chunk, _, _| Ok(chunk.to_string()))
        .expect("Failed identity pass on whitespace-only blank lines");
    assert_eq!(ws_blanks, identity);
}

#[test]
#[ignore = "downloads or uses cached mini model weights (set PROSE_TEST_MODEL_DIR to override)"]
fn test_plaintext_fixtures_end_to_end_formatting_invariants() {
    if !in_workspace() {
        return;
    }
    let fixtures_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
    let model_override = std::env::var("PROSE_TEST_MODEL_DIR").ok();
    let model_dir = resolve_model_dir(Some(model_override.as_deref().unwrap_or("mini")))
        .expect("Failed to resolve mini model");
    let loaded = load_model(&model_dir).expect("Failed to load mini model");

    let mut targets: Vec<PathBuf> = fs::read_dir(&fixtures_dir)
        .expect("Failed to read fixtures dir")
        .filter_map(|e| e.ok().map(|entry| entry.path()))
        .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("txt"))
        .collect();
    targets.sort();
    assert!(targets.len() >= 3);

    let params = OptimizationParams::default();
    for path in targets {
        let input = fs::read_to_string(&path).expect("Failed to read plaintext target");
        let formatted = format_document(&loaded, &input, None, Some(&path), "optimal", &params)
            .expect("Failed to format plaintext target");

        assert_eq!(
            input.ends_with('\n'),
            formatted.ends_with('\n'),
            "EOF trailing newline changed in {}",
            path.display()
        );

        let old_nws: String = input.chars().filter(|c| !c.is_whitespace()).collect();
        let new_nws: String = formatted.chars().filter(|c| !c.is_whitespace()).collect();
        assert_eq!(
            old_nws,
            new_nws,
            "Non-whitespace characters changed in {}",
            path.display()
        );

        let old_words: Vec<&str> = input.split_whitespace().collect();
        let new_words: Vec<&str> = formatted.split_whitespace().collect();
        assert_eq!(
            old_words,
            new_words,
            "Word sequence changed in {}",
            path.display()
        );

        for (idx, line) in formatted.lines().enumerate() {
            assert!(
                !line.ends_with(' ') && !line.ends_with('\t'),
                "Line {} in {} has trailing whitespace: {:?}",
                idx + 1,
                path.display(),
                line
            );
        }

        let old_blanks = input.lines().filter(|l| l.trim().is_empty()).count();
        let new_blanks = formatted.lines().filter(|l| l.trim().is_empty()).count();
        assert_eq!(
            old_blanks,
            new_blanks,
            "Blank-line count changed in {}:\n{}",
            path.display(),
            formatted
        );

        let formatted_twice =
            format_document(&loaded, &formatted, None, Some(&path), "optimal", &params)
                .expect("Failed second plaintext formatting pass");
        assert_eq!(
            formatted,
            formatted_twice,
            "Formatting is not idempotent for {}:\n{}",
            path.display(),
            formatted_twice
        );
    }
}

#[test]
#[ignore = "downloads or uses cached mini model weights (set PROSE_TEST_MODEL_DIR to override)"]
fn test_plaintext_crlf_line_endings_preserved() {
    let model_override = std::env::var("PROSE_TEST_MODEL_DIR").ok();
    let model_dir = resolve_model_dir(Some(model_override.as_deref().unwrap_or("mini")))
        .expect("Failed to resolve mini model");
    let loaded = load_model(&model_dir).expect("Failed to load mini model");

    let input = concat!(
        "The present book is intended, as far as possible, to give an exact insight into the theory of Relativity.\r\n\r\n",
        "When on board H.M.S. Beagle as naturalist, Charles Darwin observed many striking facts in the distribution of organisms across South America.\r\n",
    );
    let params = OptimizationParams::default();
    let formatted = format_document(&loaded, input, Some("plaintext"), None, "optimal", &params)
        .expect("Failed to format CRLF plaintext");

    assert!(formatted.ends_with("\r\n"));
    let without_crlf = formatted.replace("\r\n", "");
    assert!(
        !without_crlf.contains('\n'),
        "Inserted bare LF into CRLF plaintext:\n{:?}",
        formatted
    );

    let old_nws: String = input.chars().filter(|c| !c.is_whitespace()).collect();
    let new_nws: String = formatted.chars().filter(|c| !c.is_whitespace()).collect();
    assert_eq!(old_nws, new_nws);

    let formatted_twice = format_document(
        &loaded,
        &formatted,
        Some("plaintext"),
        None,
        "optimal",
        &params,
    )
    .expect("Failed second CRLF plaintext formatting pass");
    assert_eq!(formatted, formatted_twice);
}

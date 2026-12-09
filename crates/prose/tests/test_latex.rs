use prose::algorithms::OptimizationParams;
use prose::formatter::{format_document, format_region};
use prose::model::{load_model, resolve_model_dir};
use prose::processors::{DocumentProcessor, LatexProcessor, get_processor};
use std::fs;
use std::path::{Path, PathBuf};

fn in_workspace() -> bool {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../Cargo.toml")
        .is_file()
}

#[test]
fn test_latex_math_environment_isolation() {
    let mut processor = LatexProcessor::new().expect("Failed to initialize latex processor");
    let input = r#"
\documentclass{article}
\begin{document}
Here is standard prose before the equation.

\begin{equation}
    E = mc^2 + \int_0^\infty f(x) dx
\end{equation}

\begin{align}
    x' &= \frac{x - vt}{\sqrt{1 - v^2 / c^2}}, \\
    t' &= \frac{t - (v / c^2) x}{\sqrt{1 - v^2 / c^2}}.
\end{align}

Here is standard prose following the equation.
\end{document}
"#;

    let regions = processor
        .identify_content_regions(input)
        .expect("Failed to identify regions");

    assert_eq!(regions.len(), 2, "Expected exactly two prose regions");
    for r in &regions {
        assert!(
            !r.text.contains("E = mc^2"),
            "Equation body was included in format region: {}",
            r.text
        );
        assert!(
            !r.text.contains("\\frac"),
            "Align body was included in format region: {}",
            r.text
        );
        assert!(
            !r.text.contains("\\documentclass"),
            "Preamble was included in format region"
        );
    }

    let processed = processor
        .process_text(input, &mut |chunk, _, _| Ok(chunk.to_string()))
        .expect("Failed to process latex identity");

    assert_eq!(input, processed, "LaTeX identity preservation failed");
}

#[test]
fn test_latex_abstract_indent_and_caption_and_unbreakable_spans() {
    let mut processor = LatexProcessor::new().expect("Failed to initialize latex processor");
    let input = concat!(
        "\\begin{abstract}\n",
        "\tThe present book is intended to give an exact insight into the theory of Relativity.\n",
        "\tA light-signal proceeds along the positive axis of $x$ according to $x = ct$ and the Lorentz relations~\\cite{lorentz1904,einstein1905}.\n",
        "\\end{abstract}\n\n",
        "\\begin{figure}[t]\n",
        "\t\\centering\n",
        "\t\\includegraphics{fig.pdf}\n",
        "\t\\caption[Coordinate frames]{\\textbf{Coordinate frames.}\n",
        "\t\tTwo inertial systems move along the $x$-axis,\n",
        "\t\tat 50\\% of the velocity of light.}\n",
        "\t\\label{fig:frames}\n",
        "\\end{figure}\n\n",
        "\\paragraph{Mass and energy.}\n",
        "If a body takes up energy $E_0$, its inertial mass increases by $E_0 / c^2$~\\cite{einstein1905,minkowski1908}.\n",
    );

    let regions = processor
        .identify_content_regions(input)
        .expect("Failed to identify regions");

    // 1: abstract body, 2: caption long body, 3: body paragraph under \paragraph
    assert_eq!(
        regions.len(),
        3,
        "Expected 3 prose regions, got {}",
        regions.len()
    );
    assert_eq!(regions[0].continuation_indent, "\t");
    assert_eq!(regions[1].continuation_indent, "\t\t");
    assert_eq!(regions[2].continuation_indent, "");

    // Verify inline math and citations are recorded as unbreakable spans
    assert!(
        regions[0].unbreakable_spans.len() >= 2,
        "Expected inline_formula and citation spans in abstract"
    );
    assert!(
        regions[2].unbreakable_spans.len() >= 2,
        "Expected inline_formula and citation spans in paragraph body"
    );
    assert!(
        !regions[2].text.contains("\\paragraph"),
        "Paragraph heading should not be inside body region: {}",
        regions[2].text
    );
}

#[test]
#[ignore = "downloads or uses cached mini model weights (set PROSE_TEST_MODEL_DIR to override)"]
fn test_latex_end_to_end_formatting_invariants() {
    let model_override = std::env::var("PROSE_TEST_MODEL_DIR").ok();
    let model_dir = resolve_model_dir(Some(model_override.as_deref().unwrap_or("mini")))
        .expect("Failed to resolve mini model");
    let loaded = load_model(&model_dir).expect("Failed to load mini model");

    let input = concat!(
        "\\begin{abstract}\n",
        "\tThe present book is intended, as far as possible, to give an exact insight into the theory of Relativity to those readers who, from a general scientific and philosophical point of view, are interested in the theory.\n",
        "\tA light-signal proceeding along the positive axis of $x$ satisfies $x - ct = 0$ in the first frame and $x' - ct' = 0$ in the second frame, so events satisfying the first relation must also satisfy the second.\n",
        "\\end{abstract}\n\n",
        "\\begin{figure}[t]\n",
        "\t\\centering\n",
        "\t\\caption[Short]{\\textbf{Relativity of simultaneity.}\n",
        "\t\tEvents that are simultaneous with reference to the embankment are not simultaneous with respect to the train,\n",
        "\t\teven when the train travels at 50\\% of the velocity of light.}\n",
        "\t\\label{fig:train}\n",
        "\\end{figure}\n\n",
        "\\paragraph{The Lorentz transformation.}\n",
        "In classical mechanics space and time coordinates are related by Galilean transformations, whereas in special relativity both systems are linked by the Lorentz equations~\\cite{lorentz1904,einstein1905} with $(x' - ct') = \\lambda (x - ct)$ for a constant $\\lambda$.\n\n",
        "A second paragraph in the same section must remain separated by a blank line.\n",
    );

    let mut processor = LatexProcessor::new().unwrap();
    let params = OptimizationParams::default();
    let formatted = processor
        .process_regions(input, &mut |region| {
            format_region(&loaded, region, "optimal", &params)
        })
        .unwrap();

    // 1. Non-whitespace characters must be 100% preserved
    let old_nws: String = input.chars().filter(|c| !c.is_whitespace()).collect();
    let new_nws: String = formatted.chars().filter(|c| !c.is_whitespace()).collect();
    assert_eq!(old_nws, new_nws, "Non-whitespace characters changed!");

    // 2. No trailing whitespace on any line
    for (idx, line) in formatted.lines().enumerate() {
        assert!(
            !line.ends_with(' ') && !line.ends_with('\t'),
            "Line {} has trailing whitespace: {:?}",
            idx + 1,
            line
        );
    }

    // 3. Every line inside \begin{abstract}...\end{abstract} must be tab-indented and non-blank
    let abs_start = formatted.find("\\begin{abstract}\n").unwrap() + "\\begin{abstract}\n".len();
    let abs_end = formatted.find("\n\\end{abstract}").unwrap();
    for line in formatted[abs_start..abs_end].lines() {
        assert!(
            line.starts_with('\t') && !line.trim().is_empty(),
            "Abstract line lost tab indentation or is blank: {:?}",
            line
        );
    }

    // 4. Citation and inline math must not be split across lines
    assert!(
        formatted.contains("~\\cite{lorentz1904,einstein1905}"),
        "Citation block was split across lines:\n{}",
        formatted
    );
    assert!(
        formatted.contains("$(x' - ct') = \\lambda (x - ct)$"),
        "Inline math was split across lines:\n{}",
        formatted
    );
    assert!(
        formatted.contains("\\paragraph{The Lorentz transformation.}"),
        "Paragraph heading was altered:\n{}",
        formatted
    );
    assert!(
        formatted.contains("50\\%"),
        "Escaped percent sign was corrupted:\n{}",
        formatted
    );

    // 5. Paragraph blank-line count must be preserved exactly
    let old_blanks = input.lines().filter(|l| l.trim().is_empty()).count();
    let new_blanks = formatted.lines().filter(|l| l.trim().is_empty()).count();
    assert_eq!(old_blanks, new_blanks, "Blank line count changed!");

    // 6. Idempotency: formatting a second time produces identical output
    let formatted_twice = processor
        .process_regions(&formatted, &mut |region| {
            format_region(&loaded, region, "optimal", &params)
        })
        .unwrap();
    assert_eq!(formatted, formatted_twice, "Formatting is not idempotent!");
}

#[test]
fn test_latex_percent_continuation_kept_together() {
    let mut processor = LatexProcessor::new().expect("Failed to initialize latex processor");
    let input = "First %\nsecond.\n% real comment\nThird.\n";
    let regions = processor
        .identify_content_regions(input)
        .expect("Failed to identify regions");

    assert_eq!(
        regions.len(),
        2,
        "Expected 2 regions, got {}: {:?}",
        regions.len(),
        regions.iter().map(|r| &r.text).collect::<Vec<_>>()
    );
    assert_eq!(regions[0].text, "First %\nsecond.");
    assert_eq!(regions[1].text, "Third.");
}

#[test]
fn test_latex_fixtures_preservation() {
    if !in_workspace() {
        return;
    }
    let fixtures_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
    assert!(
        fixtures_dir.is_dir(),
        "Missing fixtures dir: {}",
        fixtures_dir.display()
    );

    let mut tex_count = 0usize;
    let mut paths: Vec<PathBuf> = fs::read_dir(&fixtures_dir)
        .expect("Failed to read fixtures dir")
        .filter_map(|e| e.ok().map(|entry| entry.path()))
        .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("tex"))
        .collect();
    paths.sort();

    for path in paths {
        tex_count += 1;
        let content = fs::read_to_string(&path).expect("Failed to read LaTeX fixture");
        let mut processor =
            get_processor(Some("latex"), Some(&path)).expect("Failed to create LaTeX processor");

        let regions = processor
            .identify_content_regions(&content)
            .expect("Failed to identify LaTeX fixture regions");
        assert!(
            !regions.is_empty(),
            "Expected non-empty prose regions in {}",
            path.display()
        );

        for region in &regions {
            for forbidden in [
                "\\documentclass",
                "\\usepackage",
                "\\newcommand",
                "\\begin{equation}",
                "\\begin{align}",
                "\\begin{tabular}",
                "\\begin{verbatim}",
                "\\begin{lstlisting}",
                "verbatim_block",
                "lorentz_factor",
                "Standalone comment",
            ] {
                assert!(
                    !region.text.contains(forbidden),
                    "Non-prose marker {:?} leaked into region in {}: {:?}",
                    forbidden,
                    path.display(),
                    region.text
                );
            }
        }

        let processed = processor
            .process_text(&content, &mut |chunk, _, _| Ok(chunk.to_string()))
            .expect("Failed LaTeX fixture identity pass");
        assert_eq!(
            content,
            processed,
            "Fixture {} failed identity preservation",
            path.display()
        );
    }

    assert!(
        tex_count >= 3,
        "Expected at least 3 .tex fixtures, found {}",
        tex_count
    );
}

#[test]
#[ignore = "downloads or uses cached mini model weights (set PROSE_TEST_MODEL_DIR to override)"]
fn test_latex_fixtures_end_to_end_formatting_invariants() {
    if !in_workspace() {
        return;
    }
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let model_override = std::env::var("PROSE_TEST_MODEL_DIR").ok();
    let model_dir = resolve_model_dir(Some(model_override.as_deref().unwrap_or("mini")))
        .expect("Failed to resolve mini model");
    let loaded = load_model(&model_dir).expect("Failed to load mini model");

    let mut targets: Vec<PathBuf> = vec![repo_root.join("examples/sample_paper.tex")];
    for entry in
        fs::read_dir(repo_root.join("tests/fixtures")).expect("Failed to read fixtures dir")
    {
        let path = entry.expect("Invalid dir entry").path();
        if path.extension().and_then(|e| e.to_str()) == Some("tex") {
            targets.push(path);
        }
    }
    targets.sort();

    let params = OptimizationParams::default();
    for path in targets {
        let input = fs::read_to_string(&path).expect("Failed to read LaTeX target");
        let formatted = format_document(&loaded, &input, None, Some(&path), "optimal", &params)
            .expect("Failed to format LaTeX target");

        assert_eq!(
            input.ends_with('\n'),
            formatted.ends_with('\n'),
            "EOF trailing newline changed in {}",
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
                .expect("Failed second LaTeX formatting pass");
        assert_eq!(
            formatted,
            formatted_twice,
            "Formatting is not idempotent for {}:\n{}",
            path.display(),
            formatted_twice
        );

        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if name != "latex_captions_and_comments.tex" {
            let old_nws: String = input.chars().filter(|c| !c.is_whitespace()).collect();
            let new_nws: String = formatted.chars().filter(|c| !c.is_whitespace()).collect();
            assert_eq!(
                old_nws,
                new_nws,
                "Non-whitespace characters changed in {}:\n{}",
                path.display(),
                formatted
            );
        }

        if name == "latex_sections_and_math.tex" {
            assert!(formatted.contains("\\section{The Lorentz Transformation}"));
            assert!(formatted.contains("~\\cite{lorentz1904,einstein1905}"));
            assert!(formatted.contains("$(x' - ct') = \\lambda (x - ct)$"));
            assert!(formatted.contains("\\begin{equation}\n\tx - ct = 0\n\\end{equation}"));
            assert!(formatted.contains("\\[\n\tx' + ct' = \\mu (x + ct)\n\\]"));
            assert!(formatted.contains("\\begin{align}"));
        } else if name == "latex_environments_and_lists.tex" {
            let abs_start =
                formatted.find("\\begin{abstract}\n").unwrap() + "\\begin{abstract}\n".len();
            let abs_end = formatted.find("\n\\end{abstract}").unwrap();
            for line in formatted[abs_start..abs_end].lines() {
                assert!(
                    line.starts_with('\t') && !line.trim().is_empty(),
                    "Abstract line lost tab indentation: {:?}",
                    line
                );
            }
            let old_items = input
                .lines()
                .filter(|l| l.trim_start().starts_with("\\item"))
                .count();
            let new_items = formatted
                .lines()
                .filter(|l| l.trim_start().starts_with("\\item"))
                .count();
            assert_eq!(old_items, new_items, "List item count changed!");
            assert!(formatted.contains("\\begin{tabular}{ll}"));
            assert!(formatted.contains("verbatim_block: x' = (x - v*t) / sqrt(1 - v^2 / c^2)"));
            assert!(formatted.contains("fn lorentz_factor(beta: f64) -> f64 {"));
        } else if name == "latex_captions_and_comments.tex" {
            assert!(formatted.contains("% Standalone comment before the figure block."));
            assert!(formatted.contains("% Standalone comment separating prose paragraphs."));
            assert!(formatted.contains("50\\%"));
            assert!(formatted.contains("~\\ref{fig:frames}"));
        }
    }
}

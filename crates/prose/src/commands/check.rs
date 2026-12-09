use anyhow::{Context, Result};
use clap::{ArgAction, Args};
use similar::{ChangeTag, TextDiff};
use std::fs;
use std::path::PathBuf;

use crate::algorithms::validate_optimization_params;
use crate::commands::collect_target_files;
use crate::config::load_config;
use crate::formatter::{format_document, validate_algorithm};
use crate::model::{load_model, resolve_model_dir};
use crate::processors::validate_file_type;

#[derive(Args, Debug)]
pub struct CheckArgs {
    /// Files or directories to check
    #[arg(required = true, value_name = "PATH")]
    pub paths: Vec<PathBuf>,

    /// Print a unified diff for unformatted files (use --diff=false to disable)
    #[arg(
        short,
        long,
        default_value_t = true,
        default_missing_value = "true",
        num_args = 0..=1,
        require_equals = true,
        action = ArgAction::Set
    )]
    pub diff: bool,

    /// Model directory, alias ("mini", "small"), or Hugging Face repo ID
    #[arg(short, long)]
    pub model: Option<String>,

    /// Document type override ("latex", "markdown", "plaintext")
    #[arg(short = 't', long = "type")]
    pub file_type: Option<String>,

    /// Line-breaking algorithm ("optimal", "shortest-path", "argmax")
    #[arg(short = 'a', long = "algorithm")]
    pub algorithm: Option<String>,

    /// Target minimum tokens per formatted line
    #[arg(long)]
    pub min_tokens: Option<usize>,

    /// Target maximum tokens per formatted line
    #[arg(long)]
    pub max_tokens: Option<usize>,
}

pub fn run(args: CheckArgs) -> Result<()> {
    let config = load_config()?;
    let algo = config.algorithm(args.algorithm.as_deref()).to_string();
    validate_algorithm(&algo)?;
    if let Some(ft) = args.file_type.as_deref() {
        validate_file_type(ft)?;
    }

    let params = config.optimization_params(args.min_tokens, args.max_tokens, None);
    validate_optimization_params(&params)?;
    let files = collect_target_files(&args.paths)?;
    if files.is_empty() {
        println!("All files match expected formatting.");
        return Ok(());
    }

    let model_arg = config.model_name(args.model.as_deref());
    let model_dir = resolve_model_dir(model_arg)?;
    let loaded = load_model(&model_dir)?;

    let mut unformatted_count = 0;

    for path in files {
        let content = fs::read_to_string(&path)
            .with_context(|| format!("Failed to read {}", path.display()))?;

        let formatted = format_document(
            &loaded,
            &content,
            args.file_type.as_deref(),
            Some(path.as_path()),
            &algo,
            &params,
        )?;

        if content != formatted {
            unformatted_count += 1;
            println!("Would reformat: {}", path.display());

            if args.diff {
                let diff = TextDiff::from_lines(&content, &formatted);
                for change in diff.iter_all_changes() {
                    let sign = match change.tag() {
                        ChangeTag::Delete => "-",
                        ChangeTag::Insert => "+",
                        ChangeTag::Equal => " ",
                    };
                    print!("{}{}", sign, change);
                }
                println!();
            }
        }
    }

    if unformatted_count == 1 {
        anyhow::bail!("1 file needs reformatting. Run `prose format --write` to format it.");
    } else if unformatted_count > 1 {
        anyhow::bail!(
            "{} files need reformatting. Run `prose format --write` to format them.",
            unformatted_count
        );
    } else {
        println!("All files match expected formatting.");
        Ok(())
    }
}

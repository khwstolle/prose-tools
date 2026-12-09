use anyhow::{Context, Result};
use clap::{ArgAction, Args};
use std::fs;
use std::io::{self, Read, Write};
use std::path::PathBuf;

use crate::algorithms::{OptimizationParams, validate_optimization_params};
use crate::commands::collect_target_files;
use crate::config::load_config;
use crate::formatter::{format_document, validate_algorithm};
use crate::model::{LoadedModel, load_model, resolve_model_dir};
use crate::processors::{infer_file_type, validate_file_type};
use crate::server::FormatRequest;

#[derive(Args, Debug)]
pub struct FormatArgs {
    /// Files or directories to format. Use '-' to read from standard input.
    #[arg(value_name = "PATH")]
    pub paths: Vec<PathBuf>,

    /// Overwrite input files in place
    #[arg(short, long)]
    pub write: bool,

    /// Format a string argument
    #[arg(short = 's', long = "string")]
    pub string: Option<String>,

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

    /// Send requests to a running HTTP server when available (bypassed automatically if --model is set; use --use-server=false to disable)
    #[arg(
        long,
        default_value_t = true,
        default_missing_value = "true",
        num_args = 0..=1,
        require_equals = true,
        action = ArgAction::Set
    )]
    pub use_server: bool,
}

fn try_format_via_server(
    client: &reqwest::blocking::Client,
    text: &str,
    file_type: Option<&str>,
    algorithm: Option<&str>,
    params: &OptimizationParams,
    host: &str,
    port: u16,
) -> Option<String> {
    let url = format!("http://{}:{}/format", host, port);
    let payload = FormatRequest {
        text: text.to_string(),
        file_type: file_type.map(|s| s.to_string()),
        algorithm: algorithm.map(|s| s.to_string()),
        min_tokens_per_line: Some(params.min_tokens_per_line),
        max_tokens_per_line: Some(params.max_tokens_per_line),
    };

    let response = client.post(&url).json(&payload).send().ok()?;
    if response.status().is_success() {
        let resp_json: serde_json::Value = response.json().ok()?;
        resp_json
            .get("text")
            .and_then(|t| t.as_str())
            .map(|s| s.to_string())
    } else {
        None
    }
}

pub fn run(args: FormatArgs) -> Result<()> {
    let config = load_config()?;
    let algo = config.algorithm(args.algorithm.as_deref()).to_string();
    validate_algorithm(&algo)?;
    if let Some(ft) = args.file_type.as_deref() {
        validate_file_type(ft)?;
    }

    let params = config.optimization_params(args.min_tokens, args.max_tokens, None);
    validate_optimization_params(&params)?;
    let mut try_server = args.use_server && args.model.is_none();
    let http_client = if try_server {
        reqwest::blocking::Client::builder()
            .connect_timeout(std::time::Duration::from_millis(250))
            .timeout(std::time::Duration::from_secs(30))
            .build()
            .ok()
    } else {
        None
    };

    let model_arg = config.model_name(args.model.as_deref());
    let mut loaded_model: Option<LoadedModel> = None;

    let mut format_content =
        |text: &str, ftype: Option<&str>, path_hint: Option<&PathBuf>| -> Result<String> {
            let resolved_ftype =
                ftype.or_else(|| infer_file_type(None, path_hint.map(|p| p.as_path())));

            if try_server && let Some(ref client) = http_client {
                if let Some(server_res) = try_format_via_server(
                    client,
                    text,
                    resolved_ftype,
                    Some(&algo),
                    &params,
                    &config.server.host,
                    config.server.port,
                ) {
                    return Ok(server_res);
                }
                try_server = false;
            }

            if loaded_model.is_none() {
                let model_dir = resolve_model_dir(model_arg)?;
                loaded_model = Some(load_model(&model_dir)?);
            }
            let loaded = loaded_model.as_ref().expect("model loaded above");

            format_document(
                loaded,
                text,
                ftype,
                path_hint.map(|p| p.as_path()),
                &algo,
                &params,
            )
        };

    if let Some(text) = args.string {
        let formatted = format_content(&text, args.file_type.as_deref(), None)?;
        println!("{}", formatted);
        return Ok(());
    }

    let is_stdin = args.paths.is_empty() || args.paths.iter().any(|p| p.to_str() == Some("-"));

    if is_stdin {
        let mut buffer = String::new();
        io::stdin()
            .read_to_string(&mut buffer)
            .context("Failed to read from standard input")?;

        let formatted = format_content(&buffer, args.file_type.as_deref(), None)?;
        print!("{}", formatted);
        return Ok(());
    }

    for path in collect_target_files(&args.paths)? {
        let content = fs::read_to_string(&path)
            .with_context(|| format!("Failed to read {}", path.display()))?;

        let formatted = format_content(&content, args.file_type.as_deref(), Some(&path))?;

        if args.write {
            fs::write(&path, &formatted)
                .with_context(|| format!("Failed to write {}", path.display()))?;
            println!("Formatted {}", path.display());
        } else {
            io::stdout().write_all(formatted.as_bytes())?;
        }
    }

    Ok(())
}

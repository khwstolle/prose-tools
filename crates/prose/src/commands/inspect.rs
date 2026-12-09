use anyhow::Result;
use clap::Args;
use std::fs;
use std::path::PathBuf;

use crate::config::load_config;
use crate::formatter::predict_tokens;
use crate::model::{load_model, resolve_model_dir};

#[derive(Args, Debug)]
pub struct InspectArgs {
    /// Text to inspect
    pub text: Option<String>,

    /// Read input text from a file
    #[arg(short, long)]
    pub file: Option<PathBuf>,

    /// Model directory, alias ("mini", "small"), or Hugging Face repo ID
    #[arg(short, long)]
    pub model: Option<String>,
}

pub fn run(args: InspectArgs) -> Result<()> {
    let text = match (args.text, args.file) {
        (Some(t), _) => t,
        (None, Some(p)) => fs::read_to_string(&p)?,
        (None, None) => {
            "This is a first sentence. This is a second sentence that should be split.".to_string()
        }
    };

    let config = load_config()?;
    let model_arg = config.model_name(args.model.as_deref());
    let model_dir = resolve_model_dir(model_arg)?;
    let loaded = load_model(&model_dir)?;

    println!("Model: {}", model_dir.display());
    println!("Input: \"{}\"\n", text);

    let predictions = predict_tokens(&loaded, &text)?;

    println!("{:<20} {:<14} {:<8}", "Token", "Label", "Class ID");
    println!("{:-<20} {:-<14} {:-<8}", "", "", "");

    for p in &predictions {
        println!("{:<20} {:<14} {:<8}", p.token, p.label, p.class_id);
    }

    Ok(())
}

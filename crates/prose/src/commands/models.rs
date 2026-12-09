use anyhow::Result;
use clap::Subcommand;

use crate::model::{
    HF_MODEL_MINI, HF_MODEL_SMALL, ModelConfig, hf_model_cache_dir, read_model_config,
};

#[derive(Subcommand, Debug)]
pub enum ModelsCommand {
    /// List available Hugging Face models and their cache status
    List,
    /// Inspect a model's metadata and configuration
    Info {
        /// Model directory, alias ("mini", "small"), or Hugging Face repo ID
        name: String,
    },
}

pub fn run(cmd: ModelsCommand) -> Result<()> {
    match cmd {
        ModelsCommand::List => {
            println!("{:<38} {:<14} {:<12}", "Model", "Status", "Weights");
            println!("{:-<38} {:-<14} {:-<12}", "", "", "");

            for repo_id in [HF_MODEL_MINI, HF_MODEL_SMALL] {
                let cached = hf_model_cache_dir(repo_id)
                    .join("model.safetensors")
                    .exists();
                let status = if cached { "Cached (HF)" } else { "Remote (HF)" };
                println!("{:<38} {:<14} {:<12}", repo_id, status, "safetensors");
            }
        }
        ModelsCommand::Info { name } => {
            let model_dir = crate::model::resolve_model_dir(Some(&name))?;
            let config_str = read_model_config(&model_dir)?;
            let config: ModelConfig = serde_json::from_str(&config_str)?;
            let resolved_arch = config
                .resolve_architecture()
                .map(|a| a.as_str().to_string())
                .unwrap_or_else(|_| "unsupported".to_string());

            println!("Model Directory: {}", model_dir.display());
            println!(
                "Model Type:      {}",
                config.model_type.as_deref().unwrap_or("unspecified")
            );
            if let Some(archs) = &config.architectures {
                println!("Architectures:   {}", archs.join(", "));
            }
            println!("Resolved Runner: {}", resolved_arch);
            if let Some(hidden) = config.resolved_hidden_size() {
                println!("Hidden Size:     {}", hidden);
            }
            if let Some(layers) = config.resolved_num_layers() {
                println!("Num Layers:      {}", layers);
            }
            if let Some(heads) = config.resolved_num_heads() {
                println!("Attention Heads: {}", heads);
            }
            if let Some(vocab) = config.vocab_size {
                println!("Vocab Size:      {}", vocab);
            }
            if let Some(max_pos) = config.max_position_embeddings {
                println!("Max Positions:   {}", max_pos);
            }
            println!("Num Labels:      {}", config.id2label.len());
            println!("\nLabels:");
            let mut sorted_labels: Vec<_> = config.id2label.iter().collect();
            sorted_labels.sort_by_key(|(k, _)| k.parse::<usize>().unwrap_or(0));
            for (id, label) in sorted_labels {
                println!("  {:>2} -> {}", id, label);
            }
        }
    }

    Ok(())
}

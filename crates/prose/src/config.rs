use anyhow::{Context, Result};
use directories::{BaseDirs, ProjectDirs};
use serde::{Deserialize, Serialize};
use std::env;
use std::fs;
use std::path::PathBuf;

use crate::algorithms::OptimizationParams;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Config {
    #[serde(default)]
    pub model: ModelSection,
    #[serde(default)]
    pub formatting: FormattingSection,
    #[serde(default)]
    pub server: ServerSection,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelSection {
    pub name: Option<String>,
}

impl Default for ModelSection {
    fn default() -> Self {
        Self {
            name: Some(crate::model::DEFAULT_HF_MODEL.to_string()),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FormattingSection {
    pub min_tokens_per_line: Option<usize>,
    pub max_tokens_per_line: Option<usize>,
    #[serde(default = "default_algorithm")]
    pub algorithm: String,
}

fn default_algorithm() -> String {
    "optimal".to_string()
}

impl Default for FormattingSection {
    fn default() -> Self {
        Self {
            min_tokens_per_line: None,
            max_tokens_per_line: None,
            algorithm: default_algorithm(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ServerSection {
    #[serde(default = "default_host")]
    pub host: String,
    #[serde(default = "default_port")]
    pub port: u16,
}

fn default_host() -> String {
    "127.0.0.1".to_string()
}

fn default_port() -> u16 {
    8765
}

impl Default for ServerSection {
    fn default() -> Self {
        Self {
            host: default_host(),
            port: default_port(),
        }
    }
}

fn expand_tilde(raw: &str) -> PathBuf {
    if raw == "~" {
        if let Some(base_dirs) = BaseDirs::new() {
            return base_dirs.home_dir().to_path_buf();
        }
    } else if let Some(rest) = raw.strip_prefix("~/")
        && let Some(base_dirs) = BaseDirs::new()
    {
        return base_dirs.home_dir().join(rest);
    }
    PathBuf::from(raw)
}

/// Resolve the active configuration file path using `PROSE_CONFIG`,
/// `PROSE_CONFIG_DIR`, or `$XDG_CONFIG_HOME/prose/config.toml`.
pub fn resolve_config_path() -> Option<PathBuf> {
    if let Ok(raw) = env::var("PROSE_CONFIG") {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            let expanded = expand_tilde(trimmed);
            if expanded.is_dir() {
                return Some(expanded.join("config.toml"));
            }
            return Some(expanded);
        }
    }

    if let Ok(raw) = env::var("PROSE_CONFIG_DIR") {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            return Some(expand_tilde(trimmed).join("config.toml"));
        }
    }

    ProjectDirs::from("io", "khws", "prose").map(|dirs| dirs.config_dir().join("config.toml"))
}

pub fn get_config_path() -> Option<PathBuf> {
    resolve_config_path().filter(|path| path.is_file())
}

impl Config {
    pub fn optimization_params(
        &self,
        min_tokens: Option<usize>,
        max_tokens: Option<usize>,
        length_penalty_weight: Option<f32>,
    ) -> OptimizationParams {
        let mut params = OptimizationParams::default();
        if let Some(min) = min_tokens.or(self.formatting.min_tokens_per_line) {
            params.min_tokens_per_line = min;
        }
        if let Some(max) = max_tokens.or(self.formatting.max_tokens_per_line) {
            params.max_tokens_per_line = max;
        }
        if let Some(weight) = length_penalty_weight {
            params.length_penalty_weight = weight;
        }
        params
    }

    pub fn algorithm<'a>(&'a self, override_algo: Option<&'a str>) -> &'a str {
        override_algo.unwrap_or(&self.formatting.algorithm)
    }

    pub fn model_name<'a>(&'a self, override_model: Option<&'a str>) -> Option<&'a str> {
        override_model.or(self.model.name.as_deref())
    }
}

pub fn load_config() -> Result<Config> {
    if let Some(path) = get_config_path() {
        let content = fs::read_to_string(&path)
            .with_context(|| format!("Failed to read config file {}", path.display()))?;
        let cfg: Config = toml::from_str(&content)
            .with_context(|| format!("Failed to parse config file {}", path.display()))?;
        Ok(cfg)
    } else {
        Ok(Config::default())
    }
}

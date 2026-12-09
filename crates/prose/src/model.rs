use anyhow::{Context, Result};
use candle_core::{DType, Device, Tensor};
use candle_nn::{Linear, Module, VarBuilder};
use candle_transformers::models::{
    bert::{BertModel, Config as BertConfig},
    debertav2::{Config as DebertaV2Config, DebertaV2Model},
    distilbert::{Config as DistilBertConfig, DistilBertModel},
    xlm_roberta::{Config as XLMRobertaConfig, XLMRobertaModel},
};
use directories::ProjectDirs;
use serde::Deserialize;
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use tokenizers::Tokenizer;

pub const DEFAULT_HF_MODEL: &str = "khwstolle/prose-format-bert-small";
pub const HF_MODEL_MINI: &str = "khwstolle/prose-format-bert-mini";
pub const HF_MODEL_SMALL: &str = "khwstolle/prose-format-bert-small";

#[derive(Debug, Clone, Deserialize)]
pub struct ModelConfig {
    pub model_type: Option<String>,
    pub architectures: Option<Vec<String>>,
    #[serde(default)]
    pub id2label: HashMap<String, String>,
    pub hidden_size: Option<usize>,
    pub dim: Option<usize>,
    pub num_hidden_layers: Option<usize>,
    pub n_layers: Option<usize>,
    pub num_attention_heads: Option<usize>,
    pub n_heads: Option<usize>,
    pub vocab_size: Option<usize>,
    pub max_position_embeddings: Option<usize>,
}

impl ModelConfig {
    pub fn resolved_hidden_size(&self) -> Option<usize> {
        self.hidden_size.or(self.dim)
    }

    pub fn resolved_num_layers(&self) -> Option<usize> {
        self.num_hidden_layers.or(self.n_layers)
    }

    pub fn resolved_num_heads(&self) -> Option<usize> {
        self.num_attention_heads.or(self.n_heads)
    }

    pub fn resolve_architecture(&self) -> Result<ModelArchitecture> {
        if let Some(model_type) = self.model_type.as_deref() {
            if let Some(arch) = ModelArchitecture::from_model_type(model_type) {
                return Ok(arch);
            }
            anyhow::bail!("Unsupported model_type in config: {}", model_type);
        }

        if let Some(architectures) = &self.architectures {
            for arch_name in architectures {
                if let Some(arch) = ModelArchitecture::from_architecture_name(arch_name) {
                    return Ok(arch);
                }
            }
            anyhow::bail!(
                "Unsupported architectures in config: {}",
                architectures.join(", ")
            );
        }

        anyhow::bail!("Model config missing both 'model_type' and 'architectures'")
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelArchitecture {
    Bert,
    DistilBert,
    DebertaV2,
    XLMRoberta,
}

impl ModelArchitecture {
    pub fn from_model_type(model_type: &str) -> Option<Self> {
        match model_type.to_ascii_lowercase().as_str() {
            "bert" => Some(Self::Bert),
            "distilbert" => Some(Self::DistilBert),
            "deberta-v2" | "deberta_v2" => Some(Self::DebertaV2),
            "xlm-roberta" | "xlm_roberta" | "roberta" => Some(Self::XLMRoberta),
            _ => None,
        }
    }

    pub fn from_architecture_name(name: &str) -> Option<Self> {
        match name {
            "BertForTokenClassification" => Some(Self::Bert),
            "DistilBertForTokenClassification" => Some(Self::DistilBert),
            "DebertaV2ForTokenClassification" => Some(Self::DebertaV2),
            "XLMRobertaForTokenClassification" | "RobertaForTokenClassification" => {
                Some(Self::XLMRoberta)
            }
            _ => None,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Bert => "bert",
            Self::DistilBert => "distilbert",
            Self::DebertaV2 => "deberta-v2",
            Self::XLMRoberta => "xlm-roberta",
        }
    }
}

pub struct BertForTokenClassification {
    bert: BertModel,
    classifier: Linear,
}

impl BertForTokenClassification {
    pub fn load(vb: VarBuilder, config: &BertConfig, num_labels: usize) -> Result<Self> {
        let bert = BertModel::load(vb.pp("bert"), config)
            .context("Failed to load BERT backbone weights")?;
        let classifier = candle_nn::linear(config.hidden_size, num_labels, vb.pp("classifier"))
            .context("Failed to load classifier linear head weights")?;
        Ok(Self { bert, classifier })
    }

    pub fn forward(&self, input_ids: &Tensor, token_type_ids: &Tensor) -> Result<Tensor> {
        let sequence_output = self.bert.forward(input_ids, token_type_ids, None)?;
        let logits = self.classifier.forward(&sequence_output)?;
        Ok(logits)
    }
}

pub struct DistilBertForTokenClassification {
    distilbert: DistilBertModel,
    classifier: Linear,
}

impl DistilBertForTokenClassification {
    pub fn load(vb: VarBuilder, config: &DistilBertConfig, num_labels: usize) -> Result<Self> {
        let distilbert = DistilBertModel::load(vb.pp("distilbert"), config)
            .or_else(|_| DistilBertModel::load(vb.clone(), config))
            .context("Failed to load DistilBERT backbone weights")?;
        let classifier = candle_nn::linear(config.dim, num_labels, vb.pp("classifier"))
            .context("Failed to load classifier linear head weights")?;
        Ok(Self {
            distilbert,
            classifier,
        })
    }

    pub fn forward(&self, input_ids: &Tensor) -> Result<Tensor> {
        let attention_mask = Tensor::ones(input_ids.shape(), DType::U32, input_ids.device())?;
        let sequence_output = self.distilbert.forward(input_ids, &attention_mask)?;
        let logits = self.classifier.forward(&sequence_output)?;
        Ok(logits)
    }
}

pub struct DebertaV2ForTokenClassification {
    deberta: DebertaV2Model,
    classifier: Linear,
}

impl DebertaV2ForTokenClassification {
    pub fn load(vb: VarBuilder, config: &DebertaV2Config, num_labels: usize) -> Result<Self> {
        let deberta = DebertaV2Model::load(vb.pp("deberta"), config)
            .or_else(|_| DebertaV2Model::load(vb.clone(), config))
            .context("Failed to load DeBERTa-v2 backbone weights")?;
        let classifier = candle_nn::linear(config.hidden_size, num_labels, vb.pp("classifier"))
            .context("Failed to load classifier linear head weights")?;
        Ok(Self {
            deberta,
            classifier,
        })
    }

    pub fn forward(&self, input_ids: &Tensor, token_type_ids: &Tensor) -> Result<Tensor> {
        let sequence_output =
            self.deberta
                .forward(input_ids, Some(token_type_ids.clone()), None)?;
        let logits = self.classifier.forward(&sequence_output)?;
        Ok(logits)
    }
}

pub struct XLMRobertaForTokenClassification {
    roberta: XLMRobertaModel,
    classifier: Linear,
}

impl XLMRobertaForTokenClassification {
    pub fn load(vb: VarBuilder, config: &XLMRobertaConfig, num_labels: usize) -> Result<Self> {
        let roberta = XLMRobertaModel::new(config, vb.pp("roberta"))
            .or_else(|_| XLMRobertaModel::new(config, vb.clone()))
            .context("Failed to load RoBERTa/XLM-RoBERTa backbone weights")?;
        let classifier = candle_nn::linear(config.hidden_size, num_labels, vb.pp("classifier"))
            .context("Failed to load classifier linear head weights")?;
        Ok(Self {
            roberta,
            classifier,
        })
    }

    pub fn forward(&self, input_ids: &Tensor, token_type_ids: &Tensor) -> Result<Tensor> {
        let attention_mask = Tensor::ones(input_ids.shape(), DType::U32, input_ids.device())?;
        let sequence_output =
            self.roberta
                .forward(input_ids, &attention_mask, token_type_ids, None, None, None)?;
        let logits = self.classifier.forward(&sequence_output)?;
        Ok(logits)
    }
}

pub enum TokenClassificationModel {
    Bert(BertForTokenClassification),
    DistilBert(DistilBertForTokenClassification),
    DebertaV2(Box<DebertaV2ForTokenClassification>),
    XLMRoberta(XLMRobertaForTokenClassification),
}

impl TokenClassificationModel {
    pub fn load(
        arch: ModelArchitecture,
        vb: VarBuilder,
        config_str: &str,
        num_labels: usize,
    ) -> Result<Self> {
        match arch {
            ModelArchitecture::Bert => {
                let bert_cfg: BertConfig = serde_json::from_str(config_str)
                    .context("Failed to deserialize BERT config")?;
                let model = BertForTokenClassification::load(vb, &bert_cfg, num_labels)?;
                Ok(Self::Bert(model))
            }
            ModelArchitecture::DistilBert => {
                let distil_cfg: DistilBertConfig = serde_json::from_str(config_str)
                    .context("Failed to deserialize DistilBERT config")?;
                let model = DistilBertForTokenClassification::load(vb, &distil_cfg, num_labels)?;
                Ok(Self::DistilBert(model))
            }
            ModelArchitecture::DebertaV2 => {
                let deberta_cfg: DebertaV2Config = serde_json::from_str(config_str)
                    .context("Failed to deserialize DeBERTa-v2 config")?;
                let model = DebertaV2ForTokenClassification::load(vb, &deberta_cfg, num_labels)?;
                Ok(Self::DebertaV2(Box::new(model)))
            }
            ModelArchitecture::XLMRoberta => {
                let roberta_cfg: XLMRobertaConfig = serde_json::from_str(config_str)
                    .context("Failed to deserialize RoBERTa/XLM-RoBERTa config")?;
                let model = XLMRobertaForTokenClassification::load(vb, &roberta_cfg, num_labels)?;
                Ok(Self::XLMRoberta(model))
            }
        }
    }

    pub fn forward(&self, input_ids: &Tensor, token_type_ids: &Tensor) -> Result<Tensor> {
        match self {
            Self::Bert(m) => m.forward(input_ids, token_type_ids),
            Self::DistilBert(m) => m.forward(input_ids),
            Self::DebertaV2(m) => m.forward(input_ids, token_type_ids),
            Self::XLMRoberta(m) => m.forward(input_ids, token_type_ids),
        }
    }
}

pub struct LoadedModel {
    pub model: TokenClassificationModel,
    pub architecture: ModelArchitecture,
    pub tokenizer: Tokenizer,
    pub id2label: HashMap<usize, String>,
    pub num_labels: usize,
    pub device: Device,
    pub max_position_embeddings: usize,
}

pub fn effective_max_tokens(
    architecture: ModelArchitecture,
    max_positions: Option<usize>,
) -> usize {
    let raw = max_positions.unwrap_or(512);
    match architecture {
        ModelArchitecture::XLMRoberta => raw.saturating_sub(2).max(16),
        _ => raw.max(16),
    }
}

/// Read model configuration JSON from `config.json`, falling back to
/// `__metadata__.config` embedded in `model.safetensors`.
pub fn read_model_config(model_dir: &Path) -> Result<String> {
    let config_path = model_dir.join("config.json");
    if config_path.exists() {
        return std::fs::read_to_string(&config_path)
            .with_context(|| format!("Failed to read {}", config_path.display()));
    }

    let weights_path = model_dir.join("model.safetensors");
    if weights_path.exists()
        && let Some(embedded) = read_safetensors_embedded_config(&weights_path)?
    {
        return Ok(embedded);
    }

    anyhow::bail!(
        "Missing config.json (and no embedded config in model.safetensors) in {}",
        model_dir.display()
    )
}

fn read_safetensors_embedded_config(weights_path: &Path) -> Result<Option<String>> {
    let mut file = File::open(weights_path)
        .with_context(|| format!("Failed to open {}", weights_path.display()))?;
    let mut len_buf = [0u8; 8];
    file.read_exact(&mut len_buf)
        .context("Failed to read SafeTensors header length")?;
    let header_len = u64::from_le_bytes(len_buf) as usize;

    // Guard against malformed headers (100 MB cap matches safetensors spec).
    if header_len > 100 * 1024 * 1024 {
        anyhow::bail!("SafeTensors header exceeds the 100 MB limit");
    }

    let mut header_bytes = vec![0u8; header_len];
    file.read_exact(&mut header_bytes)
        .context("Failed to read SafeTensors JSON header")?;
    let header: serde_json::Value =
        serde_json::from_slice(&header_bytes).context("Failed to parse SafeTensors JSON header")?;

    let embedded = header
        .get("__metadata__")
        .and_then(|m| m.get("config"))
        .and_then(|c| c.as_str())
        .map(|s| s.to_string());

    Ok(embedded)
}

pub fn is_hf_repo_id(arg: &str) -> bool {
    if arg.starts_with('.') || arg.starts_with('/') || arg.contains(char::is_whitespace) {
        return false;
    }
    let mut parts = arg.split('/');
    match (parts.next(), parts.next(), parts.next()) {
        (Some(owner), Some(repo), None) => !owner.is_empty() && !repo.is_empty(),
        _ => false,
    }
}

pub fn hf_model_cache_dir(repo_id: &str) -> PathBuf {
    let sanitized = repo_id.replace('/', "--");
    if let Some(proj_dirs) = ProjectDirs::from("io", "khws", "prose") {
        proj_dirs.cache_dir().join("models").join(sanitized)
    } else {
        std::env::temp_dir().join("prose-models").join(sanitized)
    }
}

pub fn download_hf_model(repo_id: &str) -> Result<PathBuf> {
    let cache_dir = hf_model_cache_dir(repo_id);
    let required_files = ["config.json", "model.safetensors", "tokenizer.json"];

    let all_cached = required_files.iter().all(|name| {
        let p = cache_dir.join(name);
        p.is_file() && fs::metadata(&p).map(|m| m.len() > 0).unwrap_or(false)
    });
    if all_cached {
        return Ok(cache_dir);
    }

    fs::create_dir_all(&cache_dir)
        .with_context(|| format!("Failed to create cache directory {}", cache_dir.display()))?;

    let client = reqwest::blocking::Client::builder()
        .timeout(std::time::Duration::from_secs(300))
        .build()
        .context("Failed to initialize HTTP client")?;

    for filename in required_files {
        let dest = cache_dir.join(filename);
        if dest.is_file() && fs::metadata(&dest).map(|m| m.len() > 0).unwrap_or(false) {
            continue;
        }

        let url = format!(
            "https://huggingface.co/{}/resolve/main/{}",
            repo_id, filename
        );
        let mut resp = client
            .get(&url)
            .send()
            .with_context(|| format!("Failed to download {}", url))?;

        if !resp.status().is_success() {
            anyhow::bail!(
                "Failed to download {} from Hugging Face Hub (HTTP {})",
                url,
                resp.status()
            );
        }

        let tmp_path = cache_dir.join(format!("{}.part", filename));
        let mut tmp_file = File::create(&tmp_path)
            .with_context(|| format!("Failed to create {}", tmp_path.display()))?;
        resp.copy_to(&mut tmp_file)
            .with_context(|| format!("Failed to stream {}", url))?;
        tmp_file.flush()?;
        drop(tmp_file);
        fs::rename(&tmp_path, &dest)
            .with_context(|| format!("Failed to move {} into place", dest.display()))?;
    }

    Ok(cache_dir)
}

pub fn resolve_model_dir(model_arg: Option<&str>) -> Result<PathBuf> {
    if let Some(arg) = model_arg {
        let path = PathBuf::from(arg);
        if path.exists() {
            return Ok(path);
        }
        match arg {
            "mini" => return download_hf_model(HF_MODEL_MINI),
            "small" => return download_hf_model(HF_MODEL_SMALL),
            _ => {}
        }
        if is_hf_repo_id(arg) {
            return download_hf_model(arg);
        }
        anyhow::bail!(
            "Model directory, alias, or Hugging Face repo ID not found: {}",
            arg
        );
    }

    download_hf_model(DEFAULT_HF_MODEL)
}

pub fn load_model(model_dir: &Path) -> Result<LoadedModel> {
    let weights_path = model_dir.join("model.safetensors");
    let tokenizer_path = model_dir.join("tokenizer.json");

    if !weights_path.exists() {
        anyhow::bail!("Missing model.safetensors in {}", model_dir.display());
    }
    if !tokenizer_path.exists() {
        anyhow::bail!("Missing tokenizer.json in {}", model_dir.display());
    }

    let config_str = read_model_config(model_dir)?;
    let model_config: ModelConfig =
        serde_json::from_str(&config_str).context("Failed to deserialize model configuration")?;
    let architecture = model_config.resolve_architecture()?;

    let num_labels = if !model_config.id2label.is_empty() {
        model_config.id2label.len()
    } else {
        9
    };

    let mut id2label: HashMap<usize, String> = HashMap::new();
    for (k, v) in &model_config.id2label {
        if let Ok(idx) = k.parse::<usize>() {
            id2label.insert(idx, v.clone());
        }
    }

    let device = Device::Cpu;
    let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[&weights_path], DType::F32, &device)? };

    let model = TokenClassificationModel::load(architecture, vb, &config_str, num_labels)?;
    let tokenizer = Tokenizer::from_file(&tokenizer_path)
        .map_err(|e| anyhow::anyhow!("Failed to load tokenizer: {}", e))?;

    let max_position_embeddings =
        effective_max_tokens(architecture, model_config.max_position_embeddings);

    Ok(LoadedModel {
        model,
        architecture,
        tokenizer,
        id2label,
        num_labels,
        device,
        max_position_embeddings,
    })
}

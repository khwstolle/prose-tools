use prose::formatter::predict_tokens;
use prose::model::{
    ModelArchitecture, ModelConfig, effective_max_tokens, load_model, read_model_config,
    resolve_model_dir,
};
use std::fs;

#[test]
fn test_resolve_architecture_from_model_type() {
    let cases = [
        ("bert", ModelArchitecture::Bert),
        ("distilbert", ModelArchitecture::DistilBert),
        ("deberta-v2", ModelArchitecture::DebertaV2),
        ("xlm-roberta", ModelArchitecture::XLMRoberta),
        ("roberta", ModelArchitecture::XLMRoberta),
    ];

    for (model_type, expected) in cases {
        let json = format!(r#"{{"model_type": "{}"}}"#, model_type);
        let cfg: ModelConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(cfg.resolve_architecture().unwrap(), expected);
    }
}

#[test]
fn test_resolve_architecture_fallback_to_architectures() {
    let json = r#"{"architectures": ["BertForTokenClassification"]}"#;
    let cfg: ModelConfig = serde_json::from_str(json).unwrap();
    assert_eq!(cfg.resolve_architecture().unwrap(), ModelArchitecture::Bert);

    let json = r#"{"architectures": ["DebertaV2ForTokenClassification"]}"#;
    let cfg: ModelConfig = serde_json::from_str(json).unwrap();
    assert_eq!(
        cfg.resolve_architecture().unwrap(),
        ModelArchitecture::DebertaV2
    );
}

#[test]
fn test_resolve_architecture_errors_on_unknown_or_missing() {
    let unknown: ModelConfig = serde_json::from_str(r#"{"model_type": "gpt2"}"#).unwrap();
    assert!(unknown.resolve_architecture().is_err());

    let missing: ModelConfig = serde_json::from_str(r#"{}"#).unwrap();
    assert!(missing.resolve_architecture().is_err());
}

#[test]
fn test_read_model_config_from_safetensors_metadata_fallback() {
    let tmp_dir = std::env::temp_dir().join(format!(
        "prose_test_safetensors_meta_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&tmp_dir);
    fs::create_dir_all(&tmp_dir).unwrap();

    let embedded_cfg = r#"{"model_type":"bert","architectures":["BertForTokenClassification"]}"#;
    let header = serde_json::json!({
        "__metadata__": {
            "config": embedded_cfg
        }
    });
    let header_bytes = serde_json::to_vec(&header).unwrap();
    let mut file_bytes = (header_bytes.len() as u64).to_le_bytes().to_vec();
    file_bytes.extend_from_slice(&header_bytes);

    fs::write(tmp_dir.join("model.safetensors"), &file_bytes).unwrap();

    let read_back = read_model_config(&tmp_dir).unwrap();
    assert_eq!(read_back, embedded_cfg);

    let parsed: ModelConfig = serde_json::from_str(&read_back).unwrap();
    assert_eq!(
        parsed.resolve_architecture().unwrap(),
        ModelArchitecture::Bert
    );

    let _ = fs::remove_dir_all(&tmp_dir);
}

#[test]
#[ignore = "downloads or uses cached mini and small model weights (set PROSE_TEST_MODEL_DIR to override)"]
fn test_load_and_run_local_bert_models() {
    let override_dir = std::env::var("PROSE_TEST_MODEL_DIR").ok();
    let targets: Vec<&str> = match override_dir.as_deref() {
        Some(path) => vec![path],
        None => vec!["mini", "small"],
    };

    for model_arg in targets {
        let model_dir = resolve_model_dir(Some(model_arg)).unwrap();
        let loaded = load_model(&model_dir).unwrap();
        assert_eq!(loaded.architecture, ModelArchitecture::Bert);
        assert_eq!(loaded.num_labels, loaded.id2label.len());
        let preds = predict_tokens(&loaded, "Clean line breaks improve diff readability.").unwrap();
        assert!(!preds.is_empty());
    }
}

#[test]
fn test_effective_max_tokens_accounts_for_architecture_offset() {
    assert_eq!(
        effective_max_tokens(ModelArchitecture::Bert, Some(512)),
        512
    );
    assert_eq!(
        effective_max_tokens(ModelArchitecture::Bert, Some(256)),
        256
    );
    assert_eq!(
        effective_max_tokens(ModelArchitecture::XLMRoberta, Some(514)),
        512
    );
    assert_eq!(
        effective_max_tokens(ModelArchitecture::XLMRoberta, Some(512)),
        510
    );
    assert_eq!(effective_max_tokens(ModelArchitecture::Bert, Some(4)), 16);
    assert_eq!(effective_max_tokens(ModelArchitecture::Bert, None), 512);
}

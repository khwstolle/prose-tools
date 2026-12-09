use prose::config::{Config, get_config_path, load_config, resolve_config_path};
use std::env;
use std::fs;
use std::path::PathBuf;
use std::sync::Mutex;

static ENV_LOCK: Mutex<()> = Mutex::new(());

struct EnvGuard {
    saved: Vec<(&'static str, Option<String>)>,
}

impl EnvGuard {
    fn capture(keys: &[&'static str]) -> Self {
        let saved = keys.iter().map(|&k| (k, env::var(k).ok())).collect();
        Self { saved }
    }

    fn set(&self, key: &str, val: &str) {
        unsafe { env::set_var(key, val) };
    }

    fn remove(&self, key: &str) {
        unsafe { env::remove_var(key) };
    }
}

impl Drop for EnvGuard {
    fn drop(&mut self) {
        for (key, val) in &self.saved {
            match val {
                Some(v) => unsafe { env::set_var(key, v) },
                None => unsafe { env::remove_var(key) },
            }
        }
    }
}

fn temp_test_dir(name: &str) -> PathBuf {
    let dir = env::temp_dir().join(format!("prose_config_test_{}_{}", name, std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn test_prose_config_env_overrides_dir_and_xdg() {
    let _lock = ENV_LOCK.lock().unwrap();
    let guard = EnvGuard::capture(&["PROSE_CONFIG", "PROSE_CONFIG_DIR", "XDG_CONFIG_HOME"]);
    let tmp = temp_test_dir("file");

    let xdg_prose = tmp.join("xdg").join("prose");
    let dir_cfg = tmp.join("cfg_dir");
    fs::create_dir_all(&xdg_prose).unwrap();
    fs::create_dir_all(&dir_cfg).unwrap();

    fs::write(
        xdg_prose.join("config.toml"),
        "[model]\nname = \"xdg-model\"\n",
    )
    .unwrap();
    fs::write(
        dir_cfg.join("config.toml"),
        "[model]\nname = \"dir-model\"\n",
    )
    .unwrap();
    let explicit_file = tmp.join("custom.toml");
    fs::write(&explicit_file, "[model]\nname = \"explicit-model\"\n").unwrap();

    guard.set("XDG_CONFIG_HOME", tmp.join("xdg").to_str().unwrap());
    guard.set("PROSE_CONFIG_DIR", dir_cfg.to_str().unwrap());
    guard.set("PROSE_CONFIG", explicit_file.to_str().unwrap());

    assert_eq!(
        resolve_config_path().as_deref(),
        Some(explicit_file.as_path())
    );
    assert_eq!(
        load_config().unwrap().model.name.as_deref(),
        Some("explicit-model")
    );

    // Directory value in PROSE_CONFIG appends config.toml
    guard.set("PROSE_CONFIG", dir_cfg.to_str().unwrap());
    assert_eq!(
        resolve_config_path().as_deref(),
        Some(dir_cfg.join("config.toml").as_path())
    );
    assert_eq!(
        load_config().unwrap().model.name.as_deref(),
        Some("dir-model")
    );

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn test_prose_config_dir_env_and_no_prose_format_fallback() {
    let _lock = ENV_LOCK.lock().unwrap();
    let guard = EnvGuard::capture(&["PROSE_CONFIG", "PROSE_CONFIG_DIR", "XDG_CONFIG_HOME"]);
    let tmp = temp_test_dir("dir");

    let xdg_legacy = tmp.join("xdg").join("prose-format");
    fs::create_dir_all(&xdg_legacy).unwrap();
    fs::write(
        xdg_legacy.join("config.toml"),
        "[model]\nname = \"legacy-model\"\n",
    )
    .unwrap();

    guard.remove("PROSE_CONFIG");
    guard.remove("PROSE_CONFIG_DIR");
    guard.set("XDG_CONFIG_HOME", tmp.join("xdg").to_str().unwrap());

    // Legacy prose-format/config.toml must not be loaded
    assert!(get_config_path().is_none());

    // PROSE_CONFIG_DIR overrides XDG_CONFIG_HOME
    let custom_dir = tmp.join("custom_dir");
    fs::create_dir_all(&custom_dir).unwrap();
    fs::write(custom_dir.join("config.toml"), "[server]\nport = 9999\n").unwrap();
    guard.set("PROSE_CONFIG_DIR", custom_dir.to_str().unwrap());

    assert_eq!(
        resolve_config_path().as_deref(),
        Some(custom_dir.join("config.toml").as_path())
    );
    assert_eq!(load_config().unwrap().server.port, 9999);

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn test_load_config_errors_on_malformed_toml() {
    let _lock = ENV_LOCK.lock().unwrap();
    let guard = EnvGuard::capture(&["PROSE_CONFIG", "PROSE_CONFIG_DIR", "XDG_CONFIG_HOME"]);
    let tmp = temp_test_dir("malformed");
    let bad_file = tmp.join("bad.toml");
    fs::write(&bad_file, "[model\nname = unclosed").unwrap();

    guard.set("PROSE_CONFIG", bad_file.to_str().unwrap());
    let err = load_config().unwrap_err();
    let msg = format!("{err:#}");
    assert!(msg.contains("Failed to parse config file"));

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn test_default_model_is_small() {
    assert_eq!(prose::model::DEFAULT_HF_MODEL, prose::model::HF_MODEL_SMALL);
    assert_eq!(
        Config::default().model.name.as_deref(),
        Some("khwstolle/prose-format-bert-small")
    );
}

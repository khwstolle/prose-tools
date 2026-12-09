pub mod check;
pub mod format;
pub mod inspect;
pub mod models;
pub mod serve;

use anyhow::Result;
use std::fs;
use std::path::{Path, PathBuf};

const SKIPPED_DIRS: &[&str] = &[".git", "target", "node_modules", ".venv", "__pycache__"];
const SUPPORTED_EXTENSIONS: &[&str] = &["md", "markdown", "tex", "latex", "txt"];

fn is_supported_prose_file(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| SUPPORTED_EXTENSIONS.contains(&ext.to_ascii_lowercase().as_str()))
}

fn collect_dir_files(dir: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
    let mut entries: Vec<PathBuf> = fs::read_dir(dir)?
        .filter_map(|entry| entry.ok().map(|e| e.path()))
        .collect();
    entries.sort();

    for path in entries {
        if path.is_dir() {
            let skipped = path
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|name| SKIPPED_DIRS.contains(&name));
            if !skipped {
                collect_dir_files(&path, out)?;
            }
        } else if path.is_file() && is_supported_prose_file(&path) {
            out.push(path);
        }
    }
    Ok(())
}

/// Expand files and directories into concrete target paths, failing on missing inputs.
pub fn collect_target_files(paths: &[PathBuf]) -> Result<Vec<PathBuf>> {
    let mut files = Vec::new();
    for path in paths {
        if !path.exists() {
            anyhow::bail!("Path does not exist: {}", path.display());
        }
        if path.is_dir() {
            collect_dir_files(path, &mut files)?;
        } else {
            files.push(path.clone());
        }
    }
    Ok(files)
}

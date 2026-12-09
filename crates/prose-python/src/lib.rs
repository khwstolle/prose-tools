use prose::algorithms::validate_optimization_params;
use prose::cli::run_from_args;
use prose::commands::serve::run_mcp_loop_with_defaults;
use prose::config::{Config, load_config};
use prose::formatter::{
    TokenPrediction, format_document, predict_tokens as rust_predict_tokens, validate_algorithm,
};
use prose::model::{LoadedModel, load_model, resolve_model_dir as rust_resolve_model_dir};
use prose::server::run_server_with_defaults;
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::sync::Arc;

fn to_py_err(err: impl std::fmt::Display) -> PyErr {
    PyRuntimeError::new_err(err.to_string())
}

fn load_model_from_config(cfg: &Config, model: Option<&str>) -> Result<LoadedModel, String> {
    let resolved = cfg.model_name(model);
    let dir = rust_resolve_model_dir(resolved).map_err(|e| format!("{e:#}"))?;
    load_model(&dir).map_err(|e| format!("{e:#}"))
}

/// Token-level break prediction returned by `predict_tokens`.
#[pyclass(name = "TokenPrediction", from_py_object)]
#[derive(Clone, Debug)]
pub struct PyTokenPrediction {
    #[pyo3(get)]
    pub token: String,
    #[pyo3(get)]
    pub label: String,
    #[pyo3(get)]
    pub class_id: usize,
}

impl From<TokenPrediction> for PyTokenPrediction {
    fn from(p: TokenPrediction) -> Self {
        Self {
            token: p.token,
            label: p.label,
            class_id: p.class_id,
        }
    }
}

#[pymethods]
impl PyTokenPrediction {
    fn __repr__(&self) -> String {
        format!(
            "TokenPrediction(token={:?}, label={:?}, class_id={})",
            self.token, self.label, self.class_id
        )
    }
}

/// Loaded prose formatting model.
#[pyclass(name = "Formatter")]
pub struct PyFormatter {
    model: Arc<LoadedModel>,
    config: Config,
}

#[pymethods]
impl PyFormatter {
    /// Load a prose formatting model from a local path, alias, or Hugging Face repo ID.
    #[new]
    #[pyo3(signature = (model=None))]
    fn new(py: Python<'_>, model: Option<String>) -> PyResult<Self> {
        let cfg = load_config().map_err(to_py_err)?;
        let cfg_for_load = cfg.clone();

        let loaded = py
            .detach(move || load_model_from_config(&cfg_for_load, model.as_deref()))
            .map_err(to_py_err)?;

        Ok(Self {
            model: Arc::new(loaded),
            config: cfg,
        })
    }

    /// Format a text string.
    #[pyo3(signature = (
        text,
        file_type=None,
        algorithm=None,
        min_tokens=None,
        max_tokens=None,
        length_penalty_weight=0.05
    ))]
    #[allow(clippy::too_many_arguments)]
    fn format_text(
        &self,
        py: Python<'_>,
        text: &str,
        file_type: Option<&str>,
        algorithm: Option<&str>,
        min_tokens: Option<usize>,
        max_tokens: Option<usize>,
        length_penalty_weight: f32,
    ) -> PyResult<String> {
        let model = Arc::clone(&self.model);
        let text_owned = text.to_string();
        let file_type_owned = file_type.map(str::to_string);
        let algo_owned = self.config.algorithm(algorithm).to_string();
        let params =
            self.config
                .optimization_params(min_tokens, max_tokens, Some(length_penalty_weight));

        py.detach(move || {
            format_document(
                &model,
                &text_owned,
                file_type_owned.as_deref(),
                None,
                &algo_owned,
                &params,
            )
            .map_err(|e| format!("{e:#}"))
        })
        .map_err(to_py_err)
    }

    /// Format a file, overwriting it when `write` is true.
    #[pyo3(signature = (
        path,
        file_type=None,
        write=false,
        algorithm=None,
        min_tokens=None,
        max_tokens=None,
        length_penalty_weight=0.05
    ))]
    #[allow(clippy::too_many_arguments)]
    fn format_file(
        &self,
        py: Python<'_>,
        path: &str,
        file_type: Option<&str>,
        write: bool,
        algorithm: Option<&str>,
        min_tokens: Option<usize>,
        max_tokens: Option<usize>,
        length_penalty_weight: f32,
    ) -> PyResult<String> {
        let model = Arc::clone(&self.model);
        let path_owned = path.to_string();
        let file_type_owned = file_type.map(str::to_string);
        let algo_owned = self.config.algorithm(algorithm).to_string();
        let params =
            self.config
                .optimization_params(min_tokens, max_tokens, Some(length_penalty_weight));

        py.detach(move || -> Result<String, String> {
            let p = Path::new(&path_owned);
            let content = fs::read_to_string(p)
                .map_err(|e| format!("Failed to read {}: {}", p.display(), e))?;
            let formatted = format_document(
                &model,
                &content,
                file_type_owned.as_deref(),
                Some(p),
                &algo_owned,
                &params,
            )
            .map_err(|e| format!("{e:#}"))?;
            if write {
                fs::write(p, &formatted)
                    .map_err(|e| format!("Failed to write {}: {}", p.display(), e))?;
            }
            Ok(formatted)
        })
        .map_err(to_py_err)
    }

    /// Predict token-level break labels for plain text.
    fn predict_tokens(&self, py: Python<'_>, text: &str) -> PyResult<Vec<PyTokenPrediction>> {
        let model = Arc::clone(&self.model);
        let text_owned = text.to_string();

        let preds = py
            .detach(move || rust_predict_tokens(&model, &text_owned).map_err(|e| format!("{e:#}")))
            .map_err(to_py_err)?;

        Ok(preds.into_iter().map(PyTokenPrediction::from).collect())
    }

    /// Model backbone architecture identifier.
    #[getter]
    fn architecture(&self) -> &'static str {
        self.model.architecture.as_str()
    }

    /// Mapping from numeric class IDs to label strings.
    #[getter]
    fn id2label(&self) -> HashMap<usize, String> {
        self.model.id2label.clone()
    }
}

/// Load `model` and format `text` in one call.
#[pyfunction]
#[pyo3(signature = (
    text,
    model=None,
    file_type=None,
    algorithm=None,
    min_tokens=None,
    max_tokens=None,
    length_penalty_weight=0.05
))]
#[allow(clippy::too_many_arguments)]
fn format_text(
    py: Python<'_>,
    text: &str,
    model: Option<String>,
    file_type: Option<&str>,
    algorithm: Option<&str>,
    min_tokens: Option<usize>,
    max_tokens: Option<usize>,
    length_penalty_weight: f32,
) -> PyResult<String> {
    let cfg = load_config().map_err(to_py_err)?;
    let text_owned = text.to_string();
    let file_type_owned = file_type.map(str::to_string);
    let algo_owned = cfg.algorithm(algorithm).to_string();
    let params = cfg.optimization_params(min_tokens, max_tokens, Some(length_penalty_weight));

    py.detach(move || -> Result<String, String> {
        let loaded = load_model_from_config(&cfg, model.as_deref())?;
        format_document(
            &loaded,
            &text_owned,
            file_type_owned.as_deref(),
            None,
            &algo_owned,
            &params,
        )
        .map_err(|e| format!("{e:#}"))
    })
    .map_err(to_py_err)
}

/// Load `model` and predict token-level break labels for `text` in one call.
#[pyfunction]
#[pyo3(signature = (text, model=None))]
fn predict_tokens(
    py: Python<'_>,
    text: &str,
    model: Option<String>,
) -> PyResult<Vec<PyTokenPrediction>> {
    let cfg = load_config().map_err(to_py_err)?;
    let text_owned = text.to_string();

    let preds = py
        .detach(move || {
            let loaded = load_model_from_config(&cfg, model.as_deref())?;
            rust_predict_tokens(&loaded, &text_owned).map_err(|e| format!("{e:#}"))
        })
        .map_err(to_py_err)?;

    Ok(preds.into_iter().map(PyTokenPrediction::from).collect())
}

/// Resolve a local path, alias, or Hugging Face repo ID to a local model directory.
#[pyfunction]
#[pyo3(signature = (model=None))]
fn resolve_model_dir(py: Python<'_>, model: Option<String>) -> PyResult<String> {
    let cfg = load_config().map_err(to_py_err)?;
    let resolved_model = cfg.model_name(model.as_deref()).map(str::to_string);

    py.detach(move || {
        let dir =
            rust_resolve_model_dir(resolved_model.as_deref()).map_err(|e| format!("{e:#}"))?;
        Ok::<String, String>(dir.to_string_lossy().into_owned())
    })
    .map_err(to_py_err)
}

/// Start the HTTP or MCP stdio server.
#[pyfunction]
#[pyo3(signature = (host=None, port=None, model=None, mcp=false))]
fn serve(
    py: Python<'_>,
    host: Option<&str>,
    port: Option<u16>,
    model: Option<String>,
    mcp: bool,
) -> PyResult<()> {
    let cfg = load_config().map_err(to_py_err)?;
    let host_owned = host
        .map(str::to_string)
        .unwrap_or_else(|| cfg.server.host.clone());
    let resolved_port = port.unwrap_or(cfg.server.port);
    let algo = cfg.algorithm(None).to_string();
    validate_algorithm(&algo).map_err(to_py_err)?;
    let params = cfg.optimization_params(None, None, None);
    validate_optimization_params(&params).map_err(to_py_err)?;

    py.detach(move || -> Result<(), String> {
        let loaded = load_model_from_config(&cfg, model.as_deref())?;
        if mcp {
            run_mcp_loop_with_defaults(loaded, &algo, &params).map_err(|e| format!("{e:#}"))?;
        } else {
            let rt = tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()
                .map_err(|e| format!("Failed to initialize Tokio runtime: {e}"))?;
            rt.block_on(run_server_with_defaults(
                loaded,
                &host_owned,
                resolved_port,
                algo,
                params,
            ))
            .map_err(|e| format!("{e:#}"))?;
        }
        Ok(())
    })
    .map_err(to_py_err)
}

/// Run the `prose` CLI with `args` (or `sys.argv` when omitted).
#[pyfunction]
#[pyo3(signature = (args=None))]
fn run_cli(py: Python<'_>, args: Option<Vec<String>>) -> i32 {
    py.detach(move || {
        let res = match args {
            Some(argv) => run_from_args(argv),
            None => run_from_args(std::env::args_os()),
        };
        match res {
            Ok(code) => code,
            Err(err) => {
                eprintln!("Error: {err:#}");
                1
            }
        }
    })
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_class::<PyFormatter>()?;
    m.add_class::<PyTokenPrediction>()?;
    m.add_function(wrap_pyfunction!(format_text, m)?)?;
    m.add_function(wrap_pyfunction!(predict_tokens, m)?)?;
    m.add_function(wrap_pyfunction!(resolve_model_dir, m)?)?;
    m.add_function(wrap_pyfunction!(serve, m)?)?;
    m.add_function(wrap_pyfunction!(run_cli, m)?)?;
    Ok(())
}

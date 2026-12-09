use anyhow::Result;
use clap::Args;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::io::{self, BufRead, Write};

use crate::algorithms::{OptimizationParams, validate_optimization_params};
use crate::config::load_config;
use crate::formatter::{format_document, validate_algorithm};
use crate::model::{LoadedModel, load_model, resolve_model_dir};
use crate::server::run_server_with_defaults;

#[derive(Args, Debug)]
pub struct ServeArgs {
    /// Host address for the HTTP server
    #[arg(short = 'H', long)]
    pub host: Option<String>,

    /// Port for the HTTP server
    #[arg(short, long)]
    pub port: Option<u16>,

    /// Run as a Model Context Protocol (MCP) server over stdin/stdout
    #[arg(long)]
    pub mcp: bool,

    /// Model directory, alias ("mini", "small"), or Hugging Face repo ID
    #[arg(short, long)]
    pub model: Option<String>,
}

#[derive(Debug, Deserialize)]
struct McpRequest {
    pub jsonrpc: Option<String>,
    pub id: Option<Value>,
    pub method: String,
    pub params: Option<Value>,
}

#[derive(Debug, Serialize)]
struct McpResponse {
    pub jsonrpc: String,
    pub id: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub result: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<Value>,
}

pub fn run(args: ServeArgs) -> Result<()> {
    let config = load_config()?;
    let host = args.host.as_deref().unwrap_or(&config.server.host);
    let port = args.port.unwrap_or(config.server.port);
    let model_arg = config.model_name(args.model.as_deref());

    let params = config.optimization_params(None, None, None);
    validate_optimization_params(&params)?;
    let algo = config.algorithm(None).to_string();
    validate_algorithm(&algo)?;

    let model_dir = resolve_model_dir(model_arg)?;
    let loaded = load_model(&model_dir)?;

    if args.mcp {
        run_mcp_loop_with_defaults(loaded, &algo, &params)?;
        return Ok(());
    }

    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;
    rt.block_on(run_server_with_defaults(loaded, host, port, algo, params))?;
    Ok(())
}

fn process_mcp_message<F>(line: &str, mut format_fn: F) -> Option<McpResponse>
where
    F: FnMut(&str, Option<&str>) -> Result<String>,
{
    let req: McpRequest = match serde_json::from_str(line) {
        Ok(r) => r,
        Err(e) => {
            return Some(McpResponse {
                jsonrpc: "2.0".to_string(),
                id: None,
                result: None,
                error: Some(serde_json::json!({
                    "code": -32700,
                    "message": format!("Parse error: {}", e)
                })),
            });
        }
    };

    // JSON-RPC 2.0 notifications omit `id` and must not receive a response.
    req.id.as_ref()?;

    if req.jsonrpc.as_deref() != Some("2.0") {
        return Some(McpResponse {
            jsonrpc: "2.0".to_string(),
            id: req.id,
            result: None,
            error: Some(serde_json::json!({
                "code": -32600,
                "message": "Invalid Request: jsonrpc must be \"2.0\""
            })),
        });
    }

    let response = match req.method.as_str() {
        "initialize" => McpResponse {
            jsonrpc: "2.0".to_string(),
            id: req.id,
            result: Some(serde_json::json!({
                "protocolVersion": "2024-11-05",
                "capabilities": { "tools": {} },
                "serverInfo": {
                    "name": "prose",
                    "version": env!("CARGO_PKG_VERSION")
                }
            })),
            error: None,
        },
        "tools/list" => McpResponse {
            jsonrpc: "2.0".to_string(),
            id: req.id,
            result: Some(serde_json::json!({
                "tools": [
                    {
                        "name": "format_prose",
                        "description": "Format prose, preserving markup and indentation",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "text": { "type": "string", "description": "Text to format" },
                                "file_type": { "type": "string", "description": "Document format (latex, markdown, plaintext)" }
                            },
                            "required": ["text"]
                        }
                    }
                ]
            })),
            error: None,
        },
        "tools/call" => {
            let tool_name = req
                .params
                .as_ref()
                .and_then(|p| p.get("name"))
                .and_then(|n| n.as_str())
                .unwrap_or("");

            if tool_name == "format_prose" {
                let arguments = req.params.as_ref().and_then(|p| p.get("arguments"));
                let Some(text) = arguments
                    .and_then(|a| a.get("text"))
                    .and_then(|t| t.as_str())
                else {
                    return Some(McpResponse {
                        jsonrpc: "2.0".to_string(),
                        id: req.id,
                        result: None,
                        error: Some(serde_json::json!({
                            "code": -32602,
                            "message": "Invalid params: missing required string 'arguments.text'"
                        })),
                    });
                };

                let file_type = match arguments.and_then(|a| a.get("file_type")) {
                    None | Some(Value::Null) => None,
                    Some(v) => match v.as_str() {
                        Some(ft) => Some(ft),
                        None => {
                            return Some(McpResponse {
                                jsonrpc: "2.0".to_string(),
                                id: req.id,
                                result: None,
                                error: Some(serde_json::json!({
                                    "code": -32602,
                                    "message": "Invalid params: 'arguments.file_type' must be a string"
                                })),
                            });
                        }
                    },
                };

                match format_fn(text, file_type) {
                    Ok(formatted) => McpResponse {
                        jsonrpc: "2.0".to_string(),
                        id: req.id,
                        result: Some(serde_json::json!({
                            "content": [
                                { "type": "text", "text": formatted }
                            ]
                        })),
                        error: None,
                    },
                    Err(e) => McpResponse {
                        jsonrpc: "2.0".to_string(),
                        id: req.id,
                        result: Some(serde_json::json!({
                            "content": [
                                { "type": "text", "text": format!("Error: {}", e) }
                            ],
                            "isError": true
                        })),
                        error: None,
                    },
                }
            } else {
                McpResponse {
                    jsonrpc: "2.0".to_string(),
                    id: req.id,
                    result: None,
                    error: Some(serde_json::json!({
                        "code": -32601,
                        "message": format!("Tool not found: {}", tool_name)
                    })),
                }
            }
        }
        _ => McpResponse {
            jsonrpc: "2.0".to_string(),
            id: req.id,
            result: None,
            error: Some(serde_json::json!({
                "code": -32601,
                "message": format!("Method not found: {}", req.method)
            })),
        },
    };

    Some(response)
}

pub fn run_mcp_loop_with_defaults(
    loaded: LoadedModel,
    algorithm: &str,
    params: &OptimizationParams,
) -> Result<()> {
    let stdin = io::stdin();
    let mut stdout = io::stdout();

    for line in stdin.lock().lines() {
        let line = match line {
            Ok(l) => l,
            Err(_) => break,
        };

        if line.trim().is_empty() {
            continue;
        }

        if let Some(response) = process_mcp_message(&line, |text, file_type| {
            format_document(&loaded, text, file_type, None, algorithm, params)
        }) {
            writeln!(stdout, "{}", serde_json::to_string(&response)?)?;
            stdout.flush()?;
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mcp_ignores_notifications_without_id() {
        let line = r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#;
        let resp = process_mcp_message(line, |t, _| Ok(t.to_string()));
        assert!(resp.is_none());
    }

    #[test]
    fn test_mcp_handles_initialize_tools_and_unknown_method() {
        let init = r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}"#;
        let init_resp = process_mcp_message(init, |t, _| Ok(t.to_string())).unwrap();
        assert!(init_resp.error.is_none());
        assert_eq!(init_resp.result.unwrap()["serverInfo"]["name"], "prose");

        let unknown = r#"{"jsonrpc":"2.0","id":2,"method":"unknown/method"}"#;
        let unknown_resp = process_mcp_message(unknown, |t, _| Ok(t.to_string())).unwrap();
        assert_eq!(unknown_resp.error.unwrap()["code"], -32601);
    }

    #[test]
    fn test_mcp_rejects_invalid_jsonrpc_and_missing_text() {
        let bad_version = r#"{"jsonrpc":"1.0","id":1,"method":"initialize","params":{}}"#;
        let resp = process_mcp_message(bad_version, |t, _| Ok(t.to_string())).unwrap();
        assert_eq!(resp.error.unwrap()["code"], -32600);

        let missing_version = r#"{"id":1,"method":"initialize","params":{}}"#;
        let resp = process_mcp_message(missing_version, |t, _| Ok(t.to_string())).unwrap();
        assert_eq!(resp.error.unwrap()["code"], -32600);

        let missing_text = r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"format_prose","arguments":{}}}"#;
        let resp = process_mcp_message(missing_text, |t, _| Ok(t.to_string())).unwrap();
        assert_eq!(resp.error.unwrap()["code"], -32602);

        let bad_file_type = r#"{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"format_prose","arguments":{"text":"hi","file_type":123}}}"#;
        let resp = process_mcp_message(bad_file_type, |t, _| Ok(t.to_string())).unwrap();
        assert_eq!(resp.error.unwrap()["code"], -32602);

        let null_file_type = r#"{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"format_prose","arguments":{"text":"hi","file_type":null}}}"#;
        let resp = process_mcp_message(null_file_type, |t, ft| {
            assert!(ft.is_none());
            Ok(t.to_string())
        })
        .unwrap();
        assert!(resp.error.is_none());
    }
}

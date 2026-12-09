# HTTP Server and MCP

`prose serve` keeps a model loaded in memory for repeated formatting requests.

## HTTP server

```bash
prose serve --host 127.0.0.1 --port 8765 --model small
```

By default (`--use-server`),
`prose format` posts to `http://<server.host>:<server.port>/format`
and loads the model locally if no server responds;
passing `--model` bypasses the server automatically,
or pass `--use-server=false` to skip the server check.

- `GET /health` returns `200 OK`.
- `POST /format` and `POST /rewrap` return `{"text": "..."}` for a JSON request body:

```json
{
  "text": "First sentence. Second sentence.",
  "file_type": "latex",
  "algorithm": "optimal",
  "min_tokens_per_line": 8,
  "max_tokens_per_line": 10
}
```

## MCP stdio mode

```bash
prose serve --mcp --model small
```

`--mcp` exposes the `format_prose` tool over JSON-RPC 2.0 on stdin and stdout.
It accepts `text` (required) and `file_type` (optional: `"latex"`, `"markdown"`, or `"plaintext"`).

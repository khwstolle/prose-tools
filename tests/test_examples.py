import importlib.util
import json
import threading
import tomllib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLES_DIR = REPO_ROOT / "examples"


def _load_example_module(name: str):
    script_path = EXAMPLES_DIR / name
    spec = importlib.util.spec_from_file_location(f"example_{script_path.stem}", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_example_config_parses_cleanly():
    cfg_path = EXAMPLES_DIR / "config.toml"
    parsed = tomllib.loads(cfg_path.read_text(encoding="utf-8"))
    assert parsed["model"]["name"] == "khwstolle/prose-format-bert-small"
    assert parsed["formatting"]["algorithm"] == "optimal"
    assert parsed["formatting"]["min_tokens_per_line"] == 8
    assert parsed["formatting"]["max_tokens_per_line"] == 10
    assert parsed["server"]["host"] == "127.0.0.1"
    assert parsed["server"]["port"] == 8765


def test_example_documents_present():
    tex = (EXAMPLES_DIR / "sample_paper.tex").read_text(encoding="utf-8")
    md = (EXAMPLES_DIR / "sample_notes.md").read_text(encoding="utf-8")
    assert "\\begin{abstract}" in tex
    assert "```python" in md


def test_example_python_scripts_load_and_parse_args():
    for name in ("format_python.py", "http_client.py"):
        module = _load_example_module(name)
        ns = module.parse_args([])
        assert ns is not None
        if name == "format_python.py":
            assert ns.model == "small"


def test_example_http_client_calls_health_and_format():
    client = _load_example_module("http_client.py")

    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            assert self.path == "/health"
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"OK")

        def do_POST(self):
            assert self.path == "/format"
            length = int(self.headers["Content-Length"])
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"text": body["text"].upper()}).encode("utf-8"))

        def log_message(self, format, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base_url = f"http://127.0.0.1:{server.server_port}"
        assert client.check_health(base_url) == "OK"
        assert client.format_via_http(base_url, "hello world", file_type="plaintext") == "HELLO WORLD"
    finally:
        server.shutdown()
        server.server_close()

# Configuration

`prose` checks these locations in order and uses built-in defaults if none exists
(leading `~` expands to the home directory):

1. `$PROSE_CONFIG`: a TOML file or a directory containing `config.toml`;
2. `$PROSE_CONFIG_DIR`: a directory containing `config.toml`; and
3. `$XDG_CONFIG_HOME/prose/config.toml`: the default user config (`~/.config/prose/config.toml` when `$XDG_CONFIG_HOME` is unset).

On macOS,
the default config and model cache paths are `~/Library/Application Support/io.khws.prose/config.toml` and `~/Library/Caches/io.khws.prose/models/`.
On Windows,
they are `%APPDATA%\khws\prose\config\config.toml` and `%LOCALAPPDATA%\khws\prose\cache\models\`.

## TOML schema

```toml
[model]
name = "khwstolle/prose-format-bert-small" # local path, "mini", "small", or HF repo ID

[formatting]
min_tokens_per_line = 8
max_tokens_per_line = 10
algorithm = "optimal" # "optimal" ("shortest-path") or "argmax"

[server]
host = "127.0.0.1"
port = 8765
```

For the `"mini"` and `"small"` aliases,
`prose` downloads `config.json`,
`model.safetensors`,
and `tokenizer.json` from Hugging Face and caches them in `$XDG_CACHE_HOME/prose/models/`.

## Home Manager

Import `inputs.prose-tools.homeManagerModules.default` in a flake-based Home Manager configuration:

```nix
{ inputs, ... }:
{
  imports = [ inputs.prose-tools.homeManagerModules.default ];

  programs.prose = {
    enable = true;
    settings.model.name = "khwstolle/prose-format-bert-small";
    service.enable = true;
  };
}
```

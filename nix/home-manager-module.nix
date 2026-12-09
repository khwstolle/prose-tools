self:
{
  config,
  lib,
  pkgs,
  ...
}:
let
  cfg = config.programs.prose;
  tomlFormat = pkgs.formats.toml { };
  defaultPackage = self.packages.${pkgs.stdenv.hostPlatform.system}.prose;
in
{
  options.programs.prose = {
    enable = lib.mkEnableOption "prose line-break formatter";

    package = lib.mkOption {
      type = lib.types.package;
      default = defaultPackage;
      defaultText = lib.literalExpression "inputs.prose-tools.packages.\${pkgs.stdenv.hostPlatform.system}.prose";
      description = "The prose-tools package to install.";
    };

    settings = lib.mkOption {
      type = tomlFormat.type;
      default = { };
      example = lib.literalExpression ''
        {
          model.name = "khwstolle/prose-format-bert-small";
          formatting.algorithm = "optimal";
          server = {
            host = "127.0.0.1";
            port = 8765;
          };
        }
      '';
      description = "Configuration written to `$XDG_CONFIG_HOME/prose/config.toml`.";
    };

    service = {
      enable = lib.mkEnableOption "prose background HTTP server";

      host = lib.mkOption {
        type = lib.types.str;
        default = "127.0.0.1";
        description = "Host address for the prose background server.";
      };

      port = lib.mkOption {
        type = lib.types.port;
        default = 8765;
        description = "Port for the prose background server.";
      };

      model = lib.mkOption {
        type = lib.types.nullOr lib.types.str;
        default = null;
        description = "Model path, alias, or Hugging Face repo ID passed to `prose serve`.";
      };
    };
  };

  config = lib.mkIf cfg.enable {
    home.packages = [ cfg.package ];

    xdg.configFile."prose/config.toml" = lib.mkIf (cfg.settings != { }) {
      source = tomlFormat.generate "prose-config.toml" cfg.settings;
    };

    systemd.user.services.prose = lib.mkIf cfg.service.enable {
      Unit = {
        Description = "Prose HTTP server";
        After = [ "network-online.target" ];
      };

      Service = {
        ExecStart = lib.escapeShellArgs (
          [
            (lib.getExe cfg.package)
            "serve"
            "--host"
            cfg.service.host
            "--port"
            (toString cfg.service.port)
          ]
          ++ lib.optionals (cfg.service.model != null) [
            "--model"
            cfg.service.model
          ]
        );
        Restart = "on-failure";
        RestartSec = 5;
      };

      Install = {
        WantedBy = [ "default.target" ];
      };
    };
  };
}

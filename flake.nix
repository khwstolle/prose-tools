{
  description = "prose-tools: prose formatting CLI, Python API, and model training";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    flake-parts.url = "github:hercules-ci/flake-parts";

    treefmt = {
      url = "github:numtide/treefmt-nix";
      inputs.nixpkgs.follows = "nixpkgs";
    };

    git-hooks = {
      url = "github:cachix/git-hooks.nix";
      inputs.nixpkgs.follows = "nixpkgs";
    };
  };

  outputs =
    inputs@{
      self,
      flake-parts,
      ...
    }:
    flake-parts.lib.mkFlake { inherit inputs; } {
      imports = [
        inputs.git-hooks.flakeModule
        inputs.treefmt.flakeModule
      ];

      systems = [
        "x86_64-linux"
        "aarch64-linux"
        "x86_64-darwin"
        "aarch64-darwin"
      ];

      flake.homeManagerModules = {
        prose = import ./nix/home-manager-module.nix self;
        default = self.homeManagerModules.prose;
      };

      perSystem =
        {
          config,
          lib,
          pkgs,
          ...
        }:
        let
          prose = pkgs.callPackage ./nix/prose-package.nix { };
        in
        {
          packages = {
            default = prose;
            inherit prose;
          };

          apps = {
            default = {
              type = "app";
              program = lib.getExe prose;
              meta.description = "Line-break formatter for LaTeX, Markdown, and plain text";
            };
            prose = {
              type = "app";
              program = lib.getExe prose;
              meta.description = "Line-break formatter for LaTeX, Markdown, and plain text";
            };
          };

          checks.cli = pkgs.runCommand "prose-tools-cli" { } ''
            ${lib.getExe prose} --version
            ${lib.getExe prose} models list > /dev/null
            touch $out
          '';

          treefmt = {
            programs = {
              deadnix.enable = true;
              nixfmt.enable = true;
              taplo.enable = true;
              rustfmt.enable = true;
              ruff.check = true;
              ruff.format = true;
              shellcheck.enable = true;
              shfmt.enable = true;
            };
            settings.formatter = {
              shellcheck.options = [
                "-s"
                "bash"
              ];
              ruff-check.priority = 1;
              ruff-check.options = [ "--fix-only" ];
              ruff-format.priority = 2;
            };
          };

          pre-commit.settings = {
            package = pkgs.prek;
            hooks = {
              treefmt = {
                enable = true;
                package = config.treefmt.build.wrapper;
              };
              check-toml.enable = true;
              check-yaml.enable = true;
              check-json.enable = true;
              check-merge-conflicts.enable = true;
              check-added-large-files.enable = true;
              end-of-file-fixer.enable = true;
              trim-trailing-whitespace = {
                enable = true;
                args = [ "--markdown-linebreak-ext=md" ];
              };
            };
          };

          devShells.default = pkgs.mkShell {
            packages = [
              config.pre-commit.settings.package
              pkgs.rustc
              pkgs.cargo
              pkgs.clippy
              pkgs.rustfmt
              pkgs.pkg-config
              pkgs.maturin
              pkgs.python313
              pkgs.uv
              pkgs.ruff
            ]
            ++ config.pre-commit.settings.enabledPackages;
            shellHook = config.pre-commit.installationScript;
          };
        };
    };
}

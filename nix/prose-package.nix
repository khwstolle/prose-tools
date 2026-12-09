{
  lib,
  rustPlatform,
  pkg-config,
  aws-lc,
  oniguruma,
}:
rustPlatform.buildRustPackage {
  pname = "prose-tools";
  version = "1.0.1";

  src = lib.fileset.toSource {
    root = ../.;
    fileset = lib.fileset.unions [
      ../Cargo.toml
      ../Cargo.lock
      ../README.md
      ../crates
      ../docs
      ../examples
      ../tests/fixtures
    ];
  };

  cargoLock.lockFile = ../Cargo.lock;
  cargoBuildFlags = [
    "-p"
    "prose-tools"
  ];
  cargoTestFlags = [
    "-p"
    "prose-tools"
  ];

  nativeBuildInputs = [ pkg-config ];
  buildInputs = [
    aws-lc
    oniguruma
  ];

  meta = {
    description = "Line-break formatter for LaTeX, Markdown, and plain text";
    homepage = "https://github.com/khwstolle/prose-tools";
    license = lib.licenses.mit;
    mainProgram = "prose";
  };
}

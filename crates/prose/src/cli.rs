use anyhow::Result;
use clap::{Parser, Subcommand};
use std::ffi::OsString;

use crate::commands::{check, format, inspect, models, serve};

#[derive(Parser, Debug)]
#[command(
    name = "prose",
    author,
    version,
    about = "Format and check line breaks in prose",
    long_about = "Format and check line breaks in Markdown, LaTeX, and plain-text documents."
)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Commands,
}

#[derive(Subcommand, Debug)]
pub enum Commands {
    /// Format text or files
    Format(format::FormatArgs),

    /// Check formatting without modifying files
    Check(check::CheckArgs),

    /// Inspect token-level break predictions and class IDs
    Inspect(inspect::InspectArgs),

    /// List or inspect available prose models
    #[command(subcommand)]
    Models(models::ModelsCommand),

    /// Run the HTTP or MCP server
    Serve(serve::ServeArgs),
}

/// Parse CLI arguments, run the selected subcommand, and return an exit code.
pub fn run_from_args<I, T>(args: I) -> Result<i32>
where
    I: IntoIterator<Item = T>,
    T: Into<OsString> + Clone,
{
    let cli = match Cli::try_parse_from(args) {
        Ok(cli) => cli,
        Err(err) => {
            err.print()?;
            return Ok(err.exit_code());
        }
    };

    match cli.command {
        Commands::Format(args) => format::run(args)?,
        Commands::Check(args) => check::run(args)?,
        Commands::Inspect(args) => inspect::run(args)?,
        Commands::Models(cmd) => models::run(cmd)?,
        Commands::Serve(args) => serve::run(args)?,
    }

    Ok(0)
}

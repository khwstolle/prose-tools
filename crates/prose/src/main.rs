use std::process;

fn main() {
    match prose::cli::run_from_args(std::env::args_os()) {
        Ok(0) => {}
        Ok(code) => process::exit(code),
        Err(err) => {
            eprintln!("Error: {:#}", err);
            process::exit(1);
        }
    }
}

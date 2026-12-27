use std::process::ExitCode;

fn main() -> ExitCode {
    match doto::cli::run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("Error fatal en Doto: {err}");
            ExitCode::FAILURE
        }
    }
}

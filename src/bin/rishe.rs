//! `rishe` command-line interface; the commands live in `rishe::cli`.

fn main() -> std::process::ExitCode {
    rishe::cli::install_broken_pipe_hook();
    std::process::ExitCode::from(rishe::cli::main(std::env::args().skip(1).collect()))
}

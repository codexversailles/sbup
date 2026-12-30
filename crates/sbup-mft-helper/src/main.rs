use std::env;
use std::process::ExitCode;

use sbup_mft_helper::{handle_request, serve_named_pipe, verify_read_only_pipe_sddl};
use sbup_ntfs::{MftRequest, pipe_name_for_current_user};

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    if args.iter().any(|a| a == "--self-test") {
        if let Err(e) = verify_read_only_pipe_sddl() {
            eprintln!("self-test failed: {e}");
            return ExitCode::FAILURE;
        }
        let pong = handle_request(MftRequest::Ping);
        println!(
            "sbup-mft-helper self-test OK | pipe={} | ping={}",
            pipe_name_for_current_user(),
            serde_json::to_string(&pong).unwrap_or_default()
        );
        return ExitCode::SUCCESS;
    }

    let pipe_name = args
        .windows(2)
        .find(|w| w[0] == "--pipe")
        .map(|w| w[1].clone())
        .unwrap_or_else(pipe_name_for_current_user);

    println!("sbup-mft-helper listening (read-only) on {pipe_name}");
    match serve_named_pipe(&pipe_name) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("helper error: {e}");
            ExitCode::FAILURE
        }
    }
}

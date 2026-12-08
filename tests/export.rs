//! Exporting indexed sessions as ATIF v1.7 trajectories: byte-for-byte golden check, long split
//! block reassembly, percent-encoded session filenames, filter flags, and skipped non-agent roles.
//! Own test binary because it sets `$FUNES_HOME`.

mod support;

use std::path::Path;
use std::process::Command;

use funes::commands::export::{self, ExportFilter};
use funes::commands::index;
use funes::commands::target::Target;
use serde_json::Value;

#[tokio::test]
async fn exports_golden_atif_and_applies_filters_and_encoding() {
    let home = tempfile::tempdir().unwrap();
    std::env::set_var("FUNES_HOME", home.path());

    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/export/session.funes.jsonl");
    index::run_index(&fixture, false, None).await.unwrap();

    let out = tempfile::tempdir().unwrap();
    let report = export::run(out.path(), Target::resolve(None).unwrap(), ExportFilter::default())
        .await
        .unwrap();
    assert_eq!(report, format!("exported 1 session(s) to {}\n", out.path().display()));

    let exported = std::fs::read_to_string(out.path().join("calc-fix.json")).unwrap();
    assert_eq!(exported, include_str!("fixtures/export/expected.atif.json"));

    // Add a non-agent issue session, a claude_code session with `/` in its id and a long split
    // output, then check skipping, `--harness claude` expansion, `--sessions`, and `--since`.
    index::run_index(&support::fixture("github_issue.funes.jsonl"), false, None)
        .await
        .unwrap();

    let extra_dir = tempfile::tempdir().unwrap();
    let extra_file = extra_dir.path().join("extra.funes.jsonl");
    let long_output: String = (0..400)
        .map(|i| format!("line-{i:03} passed"))
        .collect::<Vec<_>>()
        .join("\n");
    let checkout = env!("CARGO_MANIFEST_DIR");
    let own_repo = funes::traces::repo::of_cwd(checkout);
    assert!(!own_repo.is_empty());
    let turn1 = serde_json::json!({
        "format": 1,
        "session_id": "org/run#7",
        "turn_uuid": "u1",
        "seq": 0,
        "ts": "2026-10-01T12:00:00Z",
        "role": "assistant",
        "harness": "claude_code",
        "cwd": checkout,
        "blocks": [{"block_type": "tool_use", "text": "{\"command\":\"cargo test\"}", "tool_name": "Bash", "tool_use_id": "call_long"}]
    });
    let turn2 = serde_json::json!({
        "format": 1,
        "session_id": "org/run#7",
        "turn_uuid": "u2",
        "seq": 1,
        "ts": "2026-10-01T12:00:05Z",
        "role": "user",
        "harness": "claude_code",
        "cwd": checkout,
        "blocks": [{"block_type": "tool_result", "text": long_output, "tool_name": "Bash", "tool_use_id": "call_long"}]
    });
    std::fs::write(&extra_file, format!("{turn1}\n{turn2}\n")).unwrap();
    index::run_index(&extra_file, false, None).await.unwrap();

    let all_out = tempfile::tempdir().unwrap();
    let report = export::run(all_out.path(), Target::resolve(None).unwrap(), ExportFilter::default())
        .await
        .unwrap();
    assert_eq!(
        report,
        format!(
            "exported 2 session(s) to {}, skipped 1 (unsupported role)\n",
            all_out.path().display()
        )
    );
    let encoded_path = all_out.path().join("org%2Frun#7.json");
    assert!(encoded_path.exists());
    let parsed: Value = serde_json::from_str(&std::fs::read_to_string(&encoded_path).unwrap()).unwrap();
    assert_eq!(
        parsed["steps"][0]["observation"]["results"][0]["content"].as_str(),
        Some(long_output.as_str())
    );

    // `--harness claude` matches the older `claude_code` facet via the CLI binary too.
    let claude_out = tempfile::tempdir().unwrap();
    let repo_arg = own_repo.split_whitespace().next().unwrap();
    let cmd = Command::new(env!("CARGO_BIN_EXE_funes"))
        .arg("export")
        .arg(claude_out.path())
        .args(["--harness", "claude", "--repo", repo_arg, "--until", "2026-11-01"])
        .env("FUNES_HOME", home.path())
        .output()
        .unwrap();
    support::assert_success(&cmd);
    assert!(claude_out.path().join("org%2Frun#7.json").exists());
    assert!(!claude_out.path().join("calc-fix.json").exists());

    // Naming an unknown session fails before writing anything.
    let bad_out = tempfile::tempdir().unwrap();
    let err = export::run(
        bad_out.path(),
        Target::resolve(None).unwrap(),
        ExportFilter {
            sessions: vec!["missing-id".into()],
            ..Default::default()
        },
    )
    .await
    .unwrap_err()
    .to_string();
    assert!(err.contains("no session missing-id"), "{err}");
}

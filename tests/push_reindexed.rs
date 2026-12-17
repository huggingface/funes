//! Gated live push of a reindexed memory: index four sessions and publish them, reindex three from
//! an integration that now records the model, words a reply anew in fewer pieces, and lost a turn
//! in the middle of two sessions and the last turn of the third, then push again. The remote must
//! then hold what the local memory holds: the sessions rebuilt sent again whole, the piece and the
//! turns the reindex dropped deleted, the session kept as stored left alone. Publishes to a
//! throwaway repo of its own (created and deleted here). No real data.
//!
//! Skipped unless `HF_FUNES_TEST_TOKEN` is set AND `trufflehog` is on PATH (push's secret gate is
//! fail-closed), and skipped with a note if the token cannot create a scratch repo under the test
//! org. Unix: an integration's setup is a shell script. To run:
//!
//!   export HF_FUNES_TEST_TOKEN=<your HF token>
//!   RUST_MIN_STACK=16777216 cargo test --test push_reindexed -- --nocapture
#![cfg(unix)]

mod support;

use funes::memory::{dataset, Memory};
use std::fs;
use std::path::Path;
use std::process::{Command, Output, Stdio};

fn funes(home: &Path, funes_home: &Path, token: &str, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_funes"))
        .args(args)
        .env("HOME", home)
        .env("USERPROFILE", home)
        .env("FUNES_HOME", funes_home)
        .env("HF_HOME", support::hf_home())
        .env("HF_TOKEN", token)
        .stdin(Stdio::piped())
        .output()
        .unwrap()
}

/// A turns file holding one assistant turn per `(seq, text)`, a second apart, naming `model` when
/// given.
fn session(id: &str, turns: &[(usize, &str)], model: Option<&str>) -> String {
    turns
        .iter()
        .map(|&(seq, text)| {
            let mut turn = serde_json::json!({
                "session_id": id,
                "turn_uuid": format!("{id}-{seq}"),
                "seq": seq,
                "ts": format!("2026-01-01T00:00:0{seq}Z"),
                "role": "assistant",
                "harness": "clyde",
                "cwd": "/nowhere",
                "blocks": [{"block_type": "text", "text": text}]
            });
            if let Some(model) = model {
                turn["model"] = model.into();
            }
            format!("{turn}\n")
        })
        .collect()
}

/// Every row of `ds` as a push carries it, sorted.
async fn rows(ds: &lance::Dataset) -> Vec<(String, String, Option<String>, Option<String>)> {
    let batches = dataset::scan_rows(ds, &[], Some(dataset::EMBEDDED), None)
        .await
        .unwrap();
    let mut rows: Vec<_> = dataset::chunks(&batches)
        .into_iter()
        .map(|c| (c.id, c.text, c.model, c.indexed_at))
        .collect();
    rows.sort();
    rows
}

#[tokio::test]
async fn a_push_after_a_reindex_leaves_the_remote_holding_the_reindexed_rows() {
    let token = std::env::var("HF_FUNES_TEST_TOKEN")
        .unwrap_or_default()
        .trim()
        .to_string();
    if token.is_empty() {
        eprintln!("skip: HF_FUNES_TEST_TOKEN not set");
        return;
    }
    if !support::tool_ok("trufflehog", "--version") {
        eprintln!("skip: trufflehog not installed (push's secret gate is fail-closed)");
        return;
    }
    std::env::set_var("HF_TOKEN", &token);
    let Some(scratch) = support::ScratchRepo::create(&token, "push-reindexed").await else {
        return;
    };
    let uri = format!("hf://datasets/{}/lancedb", scratch.id);
    let tmp = tempfile::tempdir().unwrap();
    let (home, funes_home) = (tmp.path().join("home"), tmp.path().join("funes"));
    fs::create_dir_all(&home).unwrap();
    let run = |args: &[&str]| {
        let out = funes(&home, &funes_home, &token, args);
        support::assert_success(&out);
        String::from_utf8_lossy(&out.stdout).into_owned()
    };

    let long = "a reply worded once, at length. ".repeat(50);
    let opening = "PUSHREINDEX parsing transcripts into turns";
    let (lost, last_lost) = ("a turn its source lost", "a last turn its source lost");
    let given = [(0, opening), (1, &long), (2, lost), (3, "a turn kept as it was")];
    let shorter = [(0, "a session that only"), (1, "loses a turn"), (2, "in its middle")];
    let trailing = [(0, "a session that loses"), (1, last_lost)];
    let kept = [(0, "a session no integration holds any more")];
    let first = tmp.path().join("first");
    fs::create_dir_all(&first).unwrap();
    for (id, turns) in [
        ("given", &given[..]),
        ("shorter", &shorter),
        ("trailing", &trailing),
        ("kept", &kept),
    ] {
        fs::write(first.join(format!("{id}.funes.jsonl")), session(id, turns, None)).unwrap();
    }
    run(&["index", "--yes", first.to_str().unwrap()]);
    run(&["push", &uri, "--yes"]);
    let remote = Memory::parse(&uri).open().await.unwrap();
    let published = rows(&remote).await;

    let back = tmp.path().join("back");
    fs::create_dir_all(&back).unwrap();
    let reworded = [given[0], (1, "a reply worded anew"), given[3]];
    let model = Some("Qwen/Qwen3.8-27B");
    for (id, turns, model) in [
        ("given", &reworded[..], model),
        ("shorter", &[shorter[0], shorter[2]], None),
        ("trailing", &trailing[..1], None),
    ] {
        fs::write(back.join(format!("{id}.funes.jsonl")), session(id, turns, model)).unwrap();
    }
    let setup = format!("[ \"$1\" = sessions ] || exit 64\ncp '{}'/* \"$2/\"", back.display());
    support::install_integration(&home, "clyde", &setup);
    run(&["reindex"]);

    let local = dataset::open(&dataset::table_uri(funes_home.join("memory")), Default::default())
        .await
        .unwrap();
    let reindexed = rows(&local).await;
    assert_ne!(published, reindexed, "the reindex changed the memory");

    let pushed = run(&["push", &uri, "--yes"]);
    assert!(pushed.contains("pushed 0 chunks, 6 updated, 4 removed"), "{pushed}");
    assert!(
        published.iter().any(|row| row.1 == last_lost),
        "the last turn lost was published"
    );
    let remote = Memory::parse(&uri).open().await.unwrap();
    assert_eq!(
        rows(&remote).await,
        reindexed,
        "the remote holds what the local memory holds"
    );
    let counted = dataset::languages(&remote).map(|languages| languages.rows);
    assert_eq!(
        counted,
        Some(reindexed.len() as u64),
        "the language counts cover every row"
    );

    let again = run(&["push", &uri, "--yes"]);
    assert!(again.contains("already up to date"), "{again}");
}

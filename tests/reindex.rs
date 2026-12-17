//! `funes reindex` against fake integrations: a session given back is rebuilt from its turns file
//! alone, a session no integration gives back stays as stored, text embedded before keeps its
//! vector, and a checkout gone since keeps the repo it resolved to. A session that only grew keeps
//! its rows and leaves its new ones for the usual runs to embed, a turn given back with nothing to
//! index is dropped, and a spool file already waiting when the run starts is dropped if its session
//! is given back. An integration that cannot give its sessions back keeps them as stored and fails
//! the run, and one funes can't vouch for is refused before any setup runs. The memory a reindex
//! replaces is deleted, but one an earlier run left in its way is not: the run fails. Unix: an
//! integration's setup is a shell script.
#![cfg(unix)]

mod support;

use funes::agents::registry::{self, Files, Installed, Manifest, Origin};
use funes::chunk::Chunk;
use funes::memory::dataset;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::process::{Command, Output, Stdio};

fn funes(home: &Path, funes_home: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_funes"))
        .args(args)
        .env("HOME", home)
        .env("USERPROFILE", home)
        .env("FUNES_HOME", funes_home)
        .env("HF_HOME", support::hf_home())
        .env("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
        .stdin(Stdio::piped())
        .output()
        .unwrap()
}

/// A turns file holding one assistant turn per text, in `cwd`, naming `model` when given.
fn session(id: &str, texts: &[&str], cwd: &str, model: Option<&str>) -> String {
    texts
        .iter()
        .enumerate()
        .map(|(seq, text)| {
            let mut turn = serde_json::json!({
                "session_id": id,
                "turn_uuid": format!("{id}-{seq}"),
                "seq": seq,
                "ts": "2026-01-01T00:00:00Z",
                "role": "assistant",
                "harness": "clyde",
                "cwd": cwd,
                "blocks": [{"block_type": "text", "text": text}]
            });
            if let Some(model) = model {
                turn["model"] = model.into();
            }
            format!("{turn}\n")
        })
        .collect()
}

/// `turns` with each turn changed by `edit`, given its seq.
fn edited(turns: &str, edit: impl Fn(usize, &mut serde_json::Value)) -> String {
    turns
        .lines()
        .enumerate()
        .map(|(seq, line)| {
            let mut turn: serde_json::Value = serde_json::from_str(line).unwrap();
            edit(seq, &mut turn);
            format!("{turn}\n")
        })
        .collect()
}

/// Index `sessions`, each a turns file named by its session, into the local memory.
fn index(home: &Path, funes_home: &Path, sessions: &[(&str, String)]) {
    let dir = funes_home.with_file_name("first");
    fs::create_dir_all(&dir).unwrap();
    for (id, turns) in sessions {
        fs::write(dir.join(format!("{id}.funes.jsonl")), turns).unwrap();
    }
    support::assert_success(&funes(home, funes_home, &["index", "--yes", dir.to_str().unwrap()]));
}

/// Install the integration `id`, its `setup` running `body`, and record it as funes records what
/// it installs.
fn install(home: &Path, id: &str, body: &str) {
    let root = home.join(".funes/agents");
    let agent = root.join(id);
    fs::create_dir_all(&agent).unwrap();
    let manifest = serde_json::json!({
        "contract_version": registry::CONTRACT_VERSION,
        "id": id,
        "label": id,
        "repo": format!("acme/funes-{id}"),
    })
    .to_string();
    let setup = format!("#!/bin/sh\n{body}\n");
    let mut files = Files::new();
    for (name, text) in [("manifest.json", &manifest), (registry::SETUP, &setup)] {
        fs::write(agent.join(name), text).unwrap();
        files.insert(name.to_string(), hex::encode(Sha256::digest(text.as_bytes())));
    }
    fs::set_permissions(agent.join(registry::SETUP), fs::Permissions::from_mode(0o755)).unwrap();
    let declared: Manifest = serde_json::from_str(&manifest).unwrap();
    let origin = Origin::Directory {
        path: home.join("source").join(id),
    };
    registry::record(&root, &Installed::new(&declared, origin, files)).unwrap();
}

/// A `setup` whose `sessions DIR` gives back the turns file at `file`.
fn gives_back(file: &Path) -> String {
    format!("[ \"$1\" = sessions ] || exit 64\ncp '{}' \"$2/\"", file.display())
}

/// A `setup` written before `sessions`, answering it as the maintained ones answer an unknown verb.
const OLD_SETUP: &str = "echo 'usage: setup add [MEMORY] | setup remove' >&2\nexit 2";

/// Every row of the local memory under `funes_home`, with its vector, by id.
async fn rows(funes_home: &Path) -> HashMap<String, (Chunk, Option<Vec<f32>>)> {
    let ds = dataset::open(&dataset::table_uri(funes_home.join("memory")), Default::default())
        .await
        .unwrap();
    let mut rows = HashMap::new();
    for batch in dataset::scan_rows(&ds, &[], None, None).await.unwrap() {
        let vectors = dataset::vectors(&batch, "vector");
        for (i, chunk) in dataset::chunks(std::slice::from_ref(&batch)).into_iter().enumerate() {
            rows.insert(chunk.id.clone(), (chunk, vectors.get(i)));
        }
    }
    rows
}

#[tokio::test]
async fn a_reindex_rebuilds_the_sessions_given_back_and_keeps_the_rest() {
    let tmp = tempfile::tempdir().unwrap();
    let (home, funes_home) = (tmp.path().join("home"), tmp.path().join("funes"));
    fs::create_dir_all(&home).unwrap();
    // A checkout the first index resolves to its repo, gone by the reindex.
    let checkout = tmp.path().join("demo");
    let git = |args: &[&str]| {
        let out = Command::new("git").args(args).output().unwrap();
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    };
    git(&["init", "-q", checkout.to_str().unwrap()]);
    git(&[
        "-C",
        checkout.to_str().unwrap(),
        "remote",
        "add",
        "origin",
        "https://github.com/acme/demo.git",
    ]);
    let cwd = checkout.to_str().unwrap();

    // The memory as the integration wrote it before it recorded the model. Its second reply is long
    // enough to be stored in two pieces.
    let long = "a reply worded once, at length. ".repeat(50);
    let texts = [
        "parsing transcripts into turns",
        &long,
        "a reply that grows",
        "a turn its source lost",
    ];
    let gone = ["a session no integration holds any more"];
    index(
        &home,
        &funes_home,
        &[
            ("given", session("given", &texts, cwd, None)),
            ("kept", session("kept", &gone, cwd, None)),
        ],
    );
    let before = rows(&funes_home).await;
    assert_eq!(before.len(), 6);
    assert!(before.values().all(|(c, v)| c.repo == "acme/demo" && v.is_some()));

    // The integration now records the model, words the long reply anew in one piece and the short
    // one at length in two, and its source lost the last turn. It gives back one session.
    let model = "Qwen/Qwen3.8-27B";
    let given = tmp.path().join("given.funes.jsonl");
    let grown = "a reply that grew, at length. ".repeat(50);
    let reworded = ["parsing transcripts into turns", "a reply worded anew", &grown];
    fs::write(&given, session("given", &reworded, cwd, Some(model))).unwrap();
    fs::remove_dir_all(&checkout).unwrap();
    install(&home, "clyde", &gives_back(&given));

    let out = funes(&home, &funes_home, &["reindex"]);
    support::assert_success(&out);
    let summary = String::from_utf8_lossy(&out.stdout);
    assert!(
        summary.contains("reindexed sessions=1 kept=1 chunks=5 reused=1 embedded=3 dropped=1"),
        "{summary}"
    );

    let after = rows(&funes_home).await;
    assert_eq!(
        after.len(),
        5,
        "a turn its file no longer holds is dropped, and a piece"
    );
    assert_eq!(
        after.keys().filter(|id| !before.contains_key(*id)).count(),
        1,
        "the reply that grew has a piece the memory did not hold"
    );
    for (id, (row, vector)) in &after {
        let was = before.get(id);
        let was_vector = was.and_then(|(_, v)| v.as_ref());
        assert_eq!(row.repo, "acme/demo", "a checkout gone since keeps its repo");
        assert!(vector.is_some(), "every row is embedded");
        match (row.session_id.as_str(), row.seq) {
            ("kept", _) => {
                assert_eq!((&row.text, &row.model), (&was.unwrap().0.text, &None));
                assert_eq!(vector.as_ref(), was_vector, "a session kept keeps its vector");
            }
            ("given", 0) => {
                assert_eq!(row.model.as_deref(), Some(model));
                assert_eq!(vector.as_ref(), was_vector, "text embedded before keeps its vector");
            }
            _ => {
                assert_eq!(row.model.as_deref(), Some(model));
                assert_ne!(vector.as_ref(), was_vector, "new text is embedded");
            }
        }
    }
    let aside = funes_home.join("memory/chunks.before-reindex.lance");
    assert!(!aside.exists(), "the memory as it was is deleted");
    assert!(!funes_home.join("reindex").exists(), "the work directory is removed");

    // A memory an earlier run left where the swap moves the one it replaces is never deleted: the
    // run fails, and both memories stay as they are.
    fs::create_dir_all(&aside).unwrap();
    fs::write(aside.join("left"), "").unwrap();
    let out = funes(&home, &funes_home, &["reindex"]);
    assert!(!out.status.success());
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("chunks.before-reindex.lance"), "{err}");
    assert!(aside.join("left").exists(), "the memory left there is kept");
    assert!(rows(&funes_home).await == after, "the memory is not touched");
    assert!(!funes_home.join("reindex").exists(), "the work directory is removed");
}

#[tokio::test]
async fn an_integration_that_cannot_give_its_sessions_back_keeps_them_as_stored() {
    let tmp = tempfile::tempdir().unwrap();
    let (home, funes_home) = (tmp.path().join("home"), tmp.path().join("funes"));
    fs::create_dir_all(&home).unwrap();
    let text = ["a turn stored before"];
    index(
        &home,
        &funes_home,
        &[
            ("given", session("given", &text, "/nowhere", None)),
            ("old", session("old", &text, "/nowhere", None)),
        ],
    );

    // A file the old integration's hook wrote, still waiting in its spool.
    let waiting = funes_home.join("spool/old/old.funes.jsonl");
    fs::create_dir_all(waiting.parent().unwrap()).unwrap();
    fs::write(&waiting, session("old", &text, "/nowhere", None)).unwrap();

    // With nothing given back there is nothing to rebuild.
    install(&home, "old", OLD_SETUP);
    let out = funes(&home, &funes_home, &["reindex"]);
    assert!(!out.status.success());
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("usage: setup add"), "{err}");
    assert!(err.contains("no integration gave a session back"), "{err}");
    let memory = funes_home.join("memory");
    assert!(
        !memory.join("chunks.before-reindex.lance").exists(),
        "the memory is not touched"
    );
    assert!(!funes_home.join("reindex").exists(), "the work directory is removed");
    assert_eq!(rows(&funes_home).await.len(), 2);

    // Another integration gives back a turns file funes cannot read, and its session under a name
    // that is not a turns file's: there is still nothing to rebuild.
    let given = tmp.path().join("given.funes.jsonl");
    fs::write(&given, session("given", &text, "/nowhere", Some("Qwen/Qwen3.8-27B"))).unwrap();
    let unreadable = format!(
        "[ \"$1\" = sessions ] || exit 64\necho '{{' >\"$2/broken.funes.jsonl\"\ncp '{}' \"$2/given.jsonl\"",
        given.display()
    );
    install(&home, "clyde", &unreadable);
    let out = funes(&home, &funes_home, &["reindex"]);
    assert!(!out.status.success());
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("broken.funes.jsonl:1"), "{err}");
    assert!(err.contains("no session given back could be read"), "{err}");
    assert!(
        !memory.join("chunks.before-reindex.lance").exists(),
        "the memory is not touched"
    );
    assert!(!funes_home.join("reindex").exists(), "the work directory is removed");

    // It gives its session back: it is rebuilt, and the run still fails.
    install(&home, "clyde", &gives_back(&given));
    let out = funes(&home, &funes_home, &["reindex"]);
    assert!(!out.status.success());
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("the sessions of old were not given back"), "{err}");
    let summary = String::from_utf8_lossy(&out.stdout);
    assert!(
        summary.contains("reindexed sessions=1 kept=1 chunks=2 reused=1 embedded=0"),
        "{summary}"
    );
    for (row, _) in rows(&funes_home).await.values() {
        let model = (row.session_id == "given").then_some("Qwen/Qwen3.8-27B");
        assert_eq!(row.model.as_deref(), model, "{}", row.session_id);
    }
    assert!(!funes_home.join("reindex").exists(), "the work directory is removed");
    assert!(waiting.exists(), "a spool file of a session not given back waits on");
}

#[tokio::test]
async fn an_integration_funes_cannot_vouch_for_is_refused_before_any_setup_runs() {
    let tmp = tempfile::tempdir().unwrap();
    let (home, funes_home) = (tmp.path().join("home"), tmp.path().join("funes"));
    fs::create_dir_all(&home).unwrap();
    let text = ["a turn stored before"];
    index(
        &home,
        &funes_home,
        &[("given", session("given", &text, "/nowhere", None))],
    );

    // clyde's setup runs before stray's, and stray's changed since funes installed it.
    let ran = tmp.path().join("ran");
    install(&home, "clyde", &format!("touch '{}'", ran.display()));
    install(&home, "stray", "exit 0");
    let stray = home.join(".funes/agents/stray").join(registry::SETUP);
    fs::write(&stray, "#!/bin/sh\nexit 0\n# changed\n").unwrap();

    let out = funes(&home, &funes_home, &["reindex"]);
    assert!(!out.status.success());
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("whose setup changed since funes installed it"), "{err}");
    assert!(err.contains("run this in a terminal to confirm it"), "{err}");
    assert!(!ran.exists(), "no setup runs");
    assert!(
        !funes_home.join("memory/chunks.before-reindex.lance").exists(),
        "the memory is not touched"
    );
}

#[tokio::test]
async fn a_turn_given_back_with_nothing_to_index_is_dropped() {
    let tmp = tempfile::tempdir().unwrap();
    let (home, funes_home) = (tmp.path().join("home"), tmp.path().join("funes"));
    fs::create_dir_all(&home).unwrap();
    let texts = ["a turn its converter now writes empty", "and the turn after it"];
    index(
        &home,
        &funes_home,
        &[
            ("emptied", session("emptied", &texts, "/nowhere", None)),
            ("half", session("half", &texts, "/nowhere", None)),
            ("quiet", session("quiet", &texts, "/nowhere", None)),
        ],
    );
    let before = rows(&funes_home).await;

    // One session comes back with every turn empty, one with its first turn worded anew and its
    // second empty, and one with only its second empty.
    let back = tmp.path().join("back");
    fs::create_dir_all(&back).unwrap();
    let empty = |seqs: &'static [usize]| {
        move |seq: usize, turn: &mut serde_json::Value| {
            if seqs.contains(&seq) {
                turn["blocks"] = serde_json::json!([]);
            }
        }
    };
    let emptied = edited(&session("emptied", &texts, "/nowhere", None), empty(&[0, 1]));
    fs::write(back.join("emptied.funes.jsonl"), emptied).unwrap();
    let half = session("half", &["a turn worded anew", texts[1]], "/nowhere", None);
    fs::write(back.join("half.funes.jsonl"), edited(&half, empty(&[1]))).unwrap();
    let quiet = edited(&session("quiet", &texts, "/nowhere", None), empty(&[1]));
    fs::write(back.join("quiet.funes.jsonl"), quiet).unwrap();
    let setup = format!("[ \"$1\" = sessions ] || exit 64\ncp '{}'/* \"$2/\"", back.display());
    install(&home, "clyde", &setup);
    let out = funes(&home, &funes_home, &["reindex"]);
    support::assert_success(&out);
    let summary = String::from_utf8_lossy(&out.stdout);
    assert!(
        summary.contains("reindexed sessions=2 kept=0 chunks=2 reused=1 embedded=1 dropped=4\n"),
        "{summary}"
    );

    let after = rows(&funes_home).await;
    let mut held: Vec<(&str, &str)> = after
        .values()
        .map(|(row, _)| (row.session_id.as_str(), row.text.as_str()))
        .collect();
    held.sort_unstable();
    assert_eq!(held, [("half", "a turn worded anew"), ("quiet", texts[0])]);
    for (id, (row, vector)) in &after {
        assert!(vector.is_some(), "{} is embedded", row.session_id);
        if row.session_id == "quiet" {
            assert_eq!(vector, &before[id].1, "text embedded before keeps its vector");
        }
    }
}

#[tokio::test]
async fn a_memory_written_before_the_later_columns_is_reindexed() {
    let tmp = tempfile::tempdir().unwrap();
    let (home, funes_home) = (tmp.path().join("home"), tmp.path().join("funes"));
    fs::create_dir_all(&home).unwrap();
    let text = ["a turn stored before"];
    index(
        &home,
        &funes_home,
        &[
            ("given", session("given", &text, "/nowhere", None)),
            ("kept", session("kept", &text, "/nowhere", None)),
        ],
    );
    // The memory as a funes from before the `repo` column left it.
    let mut ds = dataset::open(&dataset::table_uri(funes_home.join("memory")), Default::default())
        .await
        .unwrap();
    ds.drop_columns(&["repo", "tool_use_id", "model", "is_error", "cwd", "indexed_at"])
        .await
        .unwrap();
    drop(ds);

    let given = tmp.path().join("given.funes.jsonl");
    fs::write(&given, session("given", &text, "/nowhere", Some("Qwen/Qwen3.8-27B"))).unwrap();
    install(&home, "clyde", &gives_back(&given));
    let out = funes(&home, &funes_home, &["reindex"]);
    support::assert_success(&out);
    let summary = String::from_utf8_lossy(&out.stdout);
    assert!(
        summary.contains("reindexed sessions=1 kept=1 chunks=2 reused=1 embedded=0"),
        "{summary}"
    );
    for (row, vector) in rows(&funes_home).await.values() {
        assert!(vector.is_some());
        let given = row.session_id == "given";
        assert_eq!(row.model.is_some(), given, "{}", row.session_id);
        assert_eq!(row.indexed_at.is_some(), given, "{}", row.session_id);
    }
}

#[tokio::test]
async fn a_spool_file_waiting_when_the_run_starts_is_dropped_if_its_session_is_given_back() {
    let tmp = tempfile::tempdir().unwrap();
    let (home, funes_home) = (tmp.path().join("home"), tmp.path().join("funes"));
    fs::create_dir_all(&home).unwrap();
    let texts = ["a turn indexed before", "and the turn after it"];
    let sessions = ["stale", "rewound", "ahead", "kept"];
    let first: Vec<(&str, String)> = sessions
        .iter()
        .map(|id| (*id, session(id, &texts, "/nowhere", None)))
        .collect();
    index(&home, &funes_home, &first);

    // Files waiting in the spool when the run starts: one the converter wrote before its update,
    // with a block it no longer writes, one holding a turn the agent no longer holds, one the agent
    // writes anew during the run, and one of a session no integration gives back.
    let spool = funes_home.join("spool/clyde");
    fs::create_dir_all(&spool).unwrap();
    let stale = edited(&session("stale", &texts, "/nowhere", None), |seq, turn| {
        if seq == 1 {
            let extra = serde_json::json!({"block_type": "text", "text": "a block the converter no longer writes"});
            turn["blocks"].as_array_mut().unwrap().push(extra);
        }
    });
    fs::write(spool.join("stale.funes.jsonl"), stale).unwrap();
    let rewound = [texts[0], texts[1], "a turn the agent no longer holds"];
    fs::write(
        spool.join("rewound.funes.jsonl"),
        session("rewound", &rewound, "/nowhere", None),
    )
    .unwrap();
    for id in ["ahead", "kept"] {
        fs::write(
            spool.join(format!("{id}.funes.jsonl")),
            session(id, &texts, "/nowhere", None),
        )
        .unwrap();
    }

    let back = tmp.path().join("back");
    fs::create_dir_all(&back).unwrap();
    for id in ["stale", "rewound", "ahead"] {
        fs::write(
            back.join(format!("{id}.funes.jsonl")),
            session(id, &texts, "/nowhere", None),
        )
        .unwrap();
    }
    // Once its sessions are given back, the agent writes a turn and its hook writes the file anew.
    let since = tmp.path().join("since.funes.jsonl");
    let ahead = [texts[0], texts[1], "a turn written since"];
    fs::write(&since, session("ahead", &ahead, "/nowhere", None)).unwrap();
    let setup = format!(
        "[ \"$1\" = sessions ] || exit 64\ncp '{}'/* \"$2/\"\ncp '{}' '{}'",
        back.display(),
        since.display(),
        spool.join("ahead.funes.jsonl").display()
    );
    install(&home, "clyde", &setup);
    let out = funes(&home, &funes_home, &["reindex"]);
    support::assert_success(&out);
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(
        err.contains("removed 2 spool file(s) older than the sessions given back"),
        "{err}"
    );
    assert!(!spool.join("stale.funes.jsonl").exists());
    assert!(!spool.join("rewound.funes.jsonl").exists());
    assert!(
        spool.join("ahead.funes.jsonl").exists(),
        "it was written during the run"
    );
    assert!(
        spool.join("kept.funes.jsonl").exists(),
        "its session was not given back"
    );

    // The next index adds the turn written since, and nothing the files removed held.
    support::assert_success(&funes(&home, &funes_home, &["index", "--harness", "clyde", "--yes"]));
    let after = rows(&funes_home).await;
    let count = |id: &str| after.values().filter(|(row, _)| row.session_id == id).count();
    assert_eq!(
        (count("stale"), count("rewound"), count("ahead"), count("kept")),
        (2, 2, 3, 2)
    );
    assert!(after.values().all(|(_, vector)| vector.is_some()));
}

#[tokio::test]
async fn a_rebuilt_session_keeps_its_rows_unless_it_changed() {
    let tmp = tempfile::tempdir().unwrap();
    let (home, funes_home) = (tmp.path().join("home"), tmp.path().join("funes"));
    fs::create_dir_all(&home).unwrap();
    let texts = ["a turn the integration records as it did", "and the turn after it"];
    let sessions = ["same", "changed", "shorter", "longer", "kept"];
    let first: Vec<(&str, String)> = sessions
        .iter()
        .map(|id| (*id, session(id, &texts, "/nowhere", None)))
        .collect();
    index(&home, &funes_home, &first);
    let before = rows(&funes_home).await;
    assert!(
        before.values().all(|(row, _)| row.indexed_at.is_some()),
        "indexing stamps its rows"
    );

    // One session comes back as it was, one with its second turn worded anew, one without it, and
    // one with a block added to it.
    let back = tmp.path().join("back");
    fs::create_dir_all(&back).unwrap();
    for (id, texts) in [
        ("same", &texts[..]),
        ("changed", &[texts[0], "a turn worded anew"][..]),
        ("shorter", &texts[..1]),
    ] {
        fs::write(
            back.join(format!("{id}.funes.jsonl")),
            session(id, texts, "/nowhere", None),
        )
        .unwrap();
    }
    let longer = edited(&session("longer", &texts, "/nowhere", None), |seq, turn| {
        if seq == 1 {
            let added = serde_json::json!({"block_type": "text", "text": "a block the turn now holds"});
            turn["blocks"].as_array_mut().unwrap().push(added);
        }
    });
    fs::write(back.join("longer.funes.jsonl"), longer).unwrap();
    let setup = format!("[ \"$1\" = sessions ] || exit 64\ncp '{}'/* \"$2/\"", back.display());
    install(&home, "clyde", &setup);
    let out = funes(&home, &funes_home, &["reindex"]);
    support::assert_success(&out);
    let summary = String::from_utf8_lossy(&out.stdout);
    assert!(
        summary.contains("reindexed sessions=4 kept=1 chunks=10 reused=6 embedded=2 dropped=1"),
        "{summary}"
    );

    let stamped_before = before.values().map(|(row, _)| row.indexed_at.clone()).max().unwrap();
    let after = rows(&funes_home).await;
    for (id, (row, vector)) in &after {
        match row.session_id.as_str() {
            "same" | "kept" => {
                let (was, was_vector) = &before[id];
                assert!(row == was, "the row of {} stays as stored", row.session_id);
                assert_eq!(vector, was_vector);
            }
            _ => {
                assert!(
                    after
                        .values()
                        .filter(|(r, _)| r.session_id == row.session_id)
                        .all(|(r, _)| r.indexed_at == row.indexed_at),
                    "{} is stamped whole",
                    row.session_id
                );
                assert!(row.indexed_at > stamped_before, "{} is stamped anew", row.session_id);
                assert!(vector.is_some(), "{} is embedded whole", row.session_id);
            }
        }
    }
}

#[tokio::test]
async fn a_session_that_only_grew_keeps_its_rows_and_leaves_the_new_ones_to_embed() {
    let tmp = tempfile::tempdir().unwrap();
    let (home, funes_home) = (tmp.path().join("home"), tmp.path().join("funes"));
    fs::create_dir_all(&home).unwrap();
    let texts = ["a turn indexed before", "and the turn after it"];
    index(
        &home,
        &funes_home,
        &[("grown", session("grown", &texts, "/nowhere", None))],
    );
    let before = rows(&funes_home).await;
    let stamped_before = before.values().map(|(row, _)| row.indexed_at.clone()).max().unwrap();

    // It comes back with a turn the memory does not hold.
    let given = tmp.path().join("grown.funes.jsonl");
    let grown = [texts[0], texts[1], "a turn written since"];
    fs::write(&given, session("grown", &grown, "/nowhere", None)).unwrap();
    install(&home, "clyde", &gives_back(&given));
    let out = funes(&home, &funes_home, &["reindex"]);
    support::assert_success(&out);
    let summary = String::from_utf8_lossy(&out.stdout);
    assert!(
        summary.contains("reindexed sessions=1 kept=0 chunks=3 reused=2 embedded=0"),
        "{summary}"
    );
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("1 chunk(s) wait to be embedded"), "{err}");
    let after = rows(&funes_home).await;
    assert_eq!(after.len(), 3);
    for (id, (row, vector)) in &after {
        match before.get(id) {
            Some((was, was_vector)) => {
                assert!(row == was, "a stored row stays as stored");
                assert_eq!(vector, was_vector);
            }
            None => {
                assert!(row.indexed_at > stamped_before, "the row gained is stamped");
                assert!(vector.is_none(), "the row gained waits for the usual runs to embed it");
            }
        }
    }

    // Reindexed again, the session comes back as stored: the row owing its vector still owes it.
    let out = funes(&home, &funes_home, &["reindex"]);
    support::assert_success(&out);
    let summary = String::from_utf8_lossy(&out.stdout);
    assert!(
        summary.contains("reindexed sessions=1 kept=0 chunks=3 reused=2 embedded=0"),
        "{summary}"
    );
    let again = rows(&funes_home).await;
    assert!(again == after, "every row stays as stored");

    // Worded anew, it is rebuilt and embedded whole, the row that owed its vector included.
    let reworded = ["a turn worded anew", texts[1], grown[2]];
    fs::write(&given, session("grown", &reworded, "/nowhere", None)).unwrap();
    let out = funes(&home, &funes_home, &["reindex"]);
    support::assert_success(&out);
    let summary = String::from_utf8_lossy(&out.stdout);
    assert!(
        summary.contains("reindexed sessions=1 kept=0 chunks=3 reused=1 embedded=2"),
        "{summary}"
    );
    let rebuilt = rows(&funes_home).await;
    let stamps: std::collections::HashSet<_> = rebuilt.values().map(|(row, _)| row.indexed_at.clone()).collect();
    assert_eq!(stamps.len(), 1, "the session is stamped whole");
    assert!(rebuilt
        .values()
        .all(|(row, vector)| row.indexed_at > stamped_before && vector.is_some()));
}

//! A fifth integration, present only under `~/.funes/agents` with nothing to refresh it from — the
//! drop-in path docs/add.md promises. `funes add` resolves it without a checkout, a published copy
//! or the network, and still stops at every check: an invalid manifest before anything runs, and
//! the trust confirmation before its setup. Confirmed at a terminal — `expect` gives funes a pty
//! and answers its prompts — it adds and removes. Drives the binary; each run sets its own `$HOME`.
//!
//! Unix only: `expect` and the pty it answers on have no counterpart on Windows, where
//! `tests/add_installed_integration.rs` covers the run that asks nothing.
#![cfg(unix)]

mod support;

use funes::agents::registry::CONTRACT_VERSION;
use funes::inference::EmbeddingModel;
use funes::memory::dataset;
use std::fs;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::os::unix::fs::{DirBuilderExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

/// Runs `funes <args>` on a pty, answering the trust confirmation and the first-index prompt with
/// yes, and the memory's model with the default; exits as funes did. Anything else funes asks goes
/// unanswered and times out.
const ANSWER_YES: &str = r#"
set timeout 120
spawn {*}$argv
expect {
    -re {Trust it\? \[y/N\] $} { send "y\r"; exp_continue }
    -re {Proceed\? \[Y/n\] $} { send "y\r"; exp_continue }
    -re {\[E/m\] $} { send "\r"; exp_continue }
    eof
}
lassign [wait] pid spawn_id os_error status
exit $status
"#;

/// The same, accepting to keep the memory on the Hub.
const ANSWER_YES_TO_THE_HUB: &str = r#"
set timeout 120
spawn {*}$argv
expect {
    -re {Trust it\? \[y/N\] $} { send "y\r"; exp_continue }
    -re {across machines\? \[Y/n\] $} { send "y\r"; exp_continue }
    -re {Proceed\? \[Y/n\] $} { send "y\r"; exp_continue }
    eof
}
lassign [wait] pid spawn_id os_error status
exit $status
"#;

/// The same, declining to trust the integration.
const DECLINE_TRUST: &str = r#"
set timeout 120
spawn {*}$argv
expect {
    -re {Trust it\? \[y/N\] $} { send "n\r"; exp_continue }
    -re {Proceed\? \[Y/n\] $} { send "y\r"; exp_continue }
    eof
}
lassign [wait] pid spawn_id os_error status
exit $status
"#;

/// The same, answering multilingual for the memory's model.
const ANSWER_MULTILINGUAL: &str = r#"
set timeout 120
spawn {*}$argv
expect {
    -re {Trust it\? \[y/N\] $} { send "y\r"; exp_continue }
    -re {Proceed\? \[Y/n\] $} { send "y\r"; exp_continue }
    -re {\[E/m\] $} { send "m\r"; exp_continue }
    eof
}
lassign [wait] pid spawn_id os_error status
exit $status
"#;

/// The same, taking the default model under a Chinese locale.
const ANSWER_YES_IN_CHINESE: &str = r#"
set timeout 120
set env(LANG) zh_CN.UTF-8
spawn {*}$argv
expect {
    -re {Trust it\? \[y/N\] $} { send "y\r"; exp_continue }
    -re {Proceed\? \[Y/n\] $} { send "y\r"; exp_continue }
    -re {\[[Ee]/[Mm]\] $} { send "\r"; exp_continue }
    eof
}
lassign [wait] pid spawn_id os_error status
exit $status
"#;

/// The same, declining the first index.
const DECLINE_INDEX: &str = r#"
set timeout 120
spawn {*}$argv
expect {
    -re {Trust it\? \[y/N\] $} { send "y\r"; exp_continue }
    -re {Proceed\? \[Y/n\] $} { send "n\r"; exp_continue }
    eof
}
lassign [wait] pid spawn_id os_error status
exit $status
"#;

/// An integration under `home`'s registry, as a drop-in places it.
fn install(home: &Path, id: &str, contract: u32) -> PathBuf {
    bundle(&home.join(".funes/agents").join(id), id, contract, "")
}

/// A bundle at `dir` whose `setup` records `tag` when given, then its argv and the contract
/// environment, in `$FUNES_TEST_SETUP_LOG`; keeps a `state` file beside itself; and converts the
/// history it finds at `~/.clyde/history.funes.jsonl` into its spool, as a converter does at install.
fn bundle(dir: &Path, id: &str, contract: u32, tag: &str) -> PathBuf {
    bundle_published_by(dir, id, "example/clyde", contract, tag)
}

/// [`bundle`], declaring `repo` as where it is published from.
fn bundle_published_by(dir: &Path, id: &str, repo: &str, contract: u32, tag: &str) -> PathBuf {
    let dir = dir.to_path_buf();
    fs::DirBuilder::new().recursive(true).mode(0o755).create(&dir).unwrap();
    fs::write(
        dir.join("manifest.json"),
        format!(r#"{{"contract_version":{contract},"id":"{id}","label":"Clyde","repo":"{repo}","version":"1.0.0"}}"#),
    )
    .unwrap();
    let setup = dir.join("setup");
    let tagline = if tag.is_empty() {
        String::new()
    } else {
        format!("printf '%s\\n' {tag} >> \"$FUNES_TEST_SETUP_LOG\"\n")
    };
    fs::write(
        &setup,
        format!(
            r#"#!/bin/sh
{tagline}printf '%s\n' "$*" "FUNES_BIN=$FUNES_BIN" "FUNES_HOME=$FUNES_HOME" "FUNES_AGENT_ID=$FUNES_AGENT_ID" >> "$FUNES_TEST_SETUP_LOG"
printf kept > "$(dirname "$0")/state"
if [ "$1" = add ] && [ -f "$HOME/.clyde/history.funes.jsonl" ]; then
    mkdir -p "$FUNES_HOME/spool/$FUNES_AGENT_ID"
    cp "$HOME/.clyde/history.funes.jsonl" "$FUNES_HOME/spool/$FUNES_AGENT_ID/h-1.funes.jsonl"
fi
"#
        ),
    )
    .unwrap();
    fs::set_permissions(&setup, fs::Permissions::from_mode(0o755)).unwrap();
    dir
}

/// Declare `version` as the release of the bundle at `dir`.
fn release(dir: &Path, version: &str) {
    let manifest = dir.join("manifest.json");
    let text = fs::read_to_string(&manifest)
        .unwrap()
        .replace(r#""version":"1.0.0""#, &format!(r#""version":"{version}""#));
    fs::write(manifest, text).unwrap();
}

/// `funes update` against `home` with the Hub out of reach, so the binary step fails before it
/// could replace the binary under test; at a terminal answering yes when `terminal`.
fn update(home: &Path, funes_home: &Path, log: &Path, integrations: Option<&Path>, terminal: bool) -> Output {
    let script = home.join("answers.exp");
    let script_arg = script.to_str().unwrap().to_string();
    let mut argv = Vec::new();
    if terminal {
        fs::write(&script, ANSWER_YES).unwrap();
        argv.extend(["expect", "-f", &script_arg, "--"]);
    }
    argv.extend([
        "env",
        "HF_ENDPOINT=http://127.0.0.1:9",
        env!("CARGO_BIN_EXE_funes"),
        "update",
    ]);
    let out = run_with(&argv, home, funes_home, log, integrations, None);
    let said = format!("{}{}", String::from_utf8_lossy(&out.stdout), stderr(&out));
    assert!(said.contains("checking the latest funes version"), "{said}");
    out
}

/// `funes <args>` against `home`, off a terminal.
fn funes(home: &Path, funes_home: &Path, log: &Path, args: &[&str]) -> Output {
    let mut argv = vec![env!("CARGO_BIN_EXE_funes")];
    argv.extend(args);
    run(&argv, home, funes_home, log)
}

/// `funes <args>` against `home`, off a terminal, with no `$FUNES_INTEGRATIONS`: only what is
/// installed can answer.
fn funes_pinned(home: &Path, funes_home: &Path, log: &Path, args: &[&str]) -> Output {
    let mut argv = vec![env!("CARGO_BIN_EXE_funes")];
    argv.extend(args);
    run_with(&argv, home, funes_home, log, None, None)
}

/// [`funes_at_a_terminal`], run from `cwd`.
fn funes_at_a_terminal_in(cwd: &Path, home: &Path, funes_home: &Path, log: &Path, args: &[&str]) -> Output {
    let script = home.join("answers.exp");
    fs::write(&script, ANSWER_YES).unwrap();
    let script = script.to_str().unwrap().to_string();
    let mut argv = vec!["expect", "-f", &script, "--", env!("CARGO_BIN_EXE_funes")];
    argv.extend(args);
    run_with(
        &argv,
        home,
        funes_home,
        log,
        Some(&home.join("integrations")),
        Some(cwd),
    )
}

/// `funes <args>` against `home`, at a terminal that says yes to what funes asks.
fn funes_at_a_terminal(home: &Path, funes_home: &Path, log: &Path, args: &[&str]) -> Output {
    funes_at_a_terminal_answering(home, funes_home, log, args, ANSWER_YES)
}

/// `funes <args>` against `home`, at a terminal answering as `answers` says.
fn funes_at_a_terminal_answering(home: &Path, funes_home: &Path, log: &Path, args: &[&str], answers: &str) -> Output {
    let script = home.join("answers.exp");
    fs::write(&script, answers).unwrap();
    let script = script.to_str().unwrap().to_string();
    let mut argv = vec!["expect", "-f", &script, "--", env!("CARGO_BIN_EXE_funes")];
    argv.extend(args);
    run(&argv, home, funes_home, log)
}

/// [`funes_at_a_terminal`] with the Hub out of reach.
fn funes_offline_at_a_terminal(home: &Path, funes_home: &Path, log: &Path, args: &[&str]) -> Output {
    let script = home.join("answers.exp");
    fs::write(&script, ANSWER_YES).unwrap();
    let script = script.to_str().unwrap().to_string();
    let mut argv = vec![
        "expect",
        "-f",
        &script,
        "--",
        "env",
        "HF_ENDPOINT=http://127.0.0.1:9",
        env!("CARGO_BIN_EXE_funes"),
    ];
    argv.extend(args);
    run(&argv, home, funes_home, log)
}

/// Runs `argv` under a umask of 002 — what a user-private-group distribution gives a login — so
/// the directories funes creates must be its own doing, not the umask's. `$FUNES_INTEGRATIONS`
/// names `home`'s own directory: authoritative, so only what it holds is consulted, never a
/// checkout or the bucket, and it is empty unless a test supplies a bundle there.
fn run(argv: &[&str], home: &Path, funes_home: &Path, log: &Path) -> Output {
    run_with(argv, home, funes_home, log, Some(&home.join("integrations")), None)
}

fn run_with(
    argv: &[&str],
    home: &Path,
    funes_home: &Path,
    log: &Path,
    integrations: Option<&Path>,
    cwd: Option<&Path>,
) -> Output {
    let mut cmd = Command::new("sh");
    cmd.args(["-c", r#"umask 002; exec "$@""#, "sh"]).args(argv);
    match integrations {
        Some(dir) => cmd.env("FUNES_INTEGRATIONS", dir),
        None => cmd.env_remove("FUNES_INTEGRATIONS"),
    };
    if let Some(cwd) = cwd {
        cmd.current_dir(cwd);
    }
    cmd.env("HOME", home)
        .env("FUNES_HOME", funes_home)
        .env("FUNES_TEST_SETUP_LOG", log)
        .env("HF_HOME", support::hf_home())
        // The Hub is anonymous here: neither funes nor hf-hub may pick up a token of the developer's.
        .env("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
        .env_remove("FUNES_BIN")
        .env("LANG", "en_US.UTF-8")
        .env_remove("LC_ALL")
        .env_remove("LC_MESSAGES")
        .output()
        .unwrap()
}

fn stderr(out: &Output) -> String {
    String::from_utf8_lossy(&out.stderr).into_owned()
}

/// Every file under `dir`, with its contents.
fn files_under(dir: &Path) -> Vec<(PathBuf, String)> {
    walkdir::WalkDir::new(dir)
        .sort_by_file_name()
        .into_iter()
        .map(|entry| entry.unwrap().into_path())
        .filter(|path| path.is_file())
        .map(|path| {
            let text = String::from_utf8_lossy(&fs::read(&path).unwrap()).into_owned();
            (path, text)
        })
        .collect()
}

#[test]
fn an_integration_supplied_outside_the_checkout_is_refreshed_each_run_and_removed_whole() {
    let tmp = tempfile::tempdir().unwrap();
    let home = tmp.path().join("home");
    let funes_home = tmp.path().join("funes");
    let log = tmp.path().join("setup.log");
    let source = bundle(&home.join("integrations/clyde"), "clyde", CONTRACT_VERSION, "v1");
    let installed = home.join(".funes/agents/clyde");

    // Provisioned from `$FUNES_INTEGRATIONS`, confirmed as such, and run from the installed copy.
    let out = funes_at_a_terminal(&home, &funes_home, &log, &["add", "clyde"]);
    let transcript = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "{transcript}");
    assert!(transcript.contains("$FUNES_INTEGRATIONS"), "{transcript}");
    assert!(fs::read_to_string(&log).unwrap().starts_with("v1\nadd\n"));
    assert_eq!(fs::read_to_string(installed.join("state")).unwrap(), "kept");

    // A changed source is what the next run executes; what setup keeps beside itself survives.
    bundle(&source, "clyde", CONTRACT_VERSION, "v2");
    fs::remove_file(&log).unwrap();
    let out = funes_at_a_terminal(&home, &funes_home, &log, &["add", "clyde"]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stdout));
    assert!(fs::read_to_string(&log).unwrap().starts_with("v2\nadd\n"));
    assert!(installed.join("state").exists(), "a refresh prunes nothing");

    // Removal takes the installed directory whole and leaves the source alone.
    fs::remove_file(&log).unwrap();
    let out = funes_at_a_terminal(&home, &funes_home, &log, &["remove", "clyde"]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stdout));
    assert!(fs::read_to_string(&log).unwrap().starts_with("v2\nremove\n"));
    assert!(!installed.exists());
    assert!(source.join("setup").exists(), "the source is not funes's to touch");
}

/// What `add` installed is recorded beside the directory; another publisher's files are refused
/// where it sits, and `remove` — which runs the installed copy's setup, not theirs — is how the
/// user says they mean it.
#[test]
fn another_publishers_integration_replaces_an_installed_one_only_after_its_removal() {
    let tmp = tempfile::tempdir().unwrap();
    let home = tmp.path().join("home");
    let funes_home = tmp.path().join("funes");
    let log = tmp.path().join("setup.log");
    let source = bundle(&home.join("integrations/clyde"), "clyde", CONTRACT_VERSION, "v1");
    let installed = home.join(".funes/agents/clyde");
    let record = home.join(".funes/agents/clyde.json");
    let recorded = || -> serde_json::Value { serde_json::from_str(&fs::read_to_string(&record).unwrap()).unwrap() };

    let out = funes_at_a_terminal(&home, &funes_home, &log, &["add", "clyde"]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stdout));
    let first = recorded();
    assert_eq!(first["contract_version"], CONTRACT_VERSION);
    assert_eq!(first["id"], "clyde");
    assert_eq!(first["repo"], "example/clyde");
    assert_eq!(first["version"], "1.0.0");
    assert_eq!(first["origin"]["kind"], "directory");
    assert_eq!(first["origin"]["path"], source.to_str().unwrap());
    assert!(
        first["files"]["setup"].is_string() && first["files"]["manifest.json"].is_string(),
        "{first}"
    );
    assert!(first["installed_at"].is_string(), "{first}");

    // Another publisher's clyde at the same source: refused before setup, before a byte moves.
    bundle_published_by(&source, "clyde", "other/clyde", CONTRACT_VERSION, "v2");
    fs::remove_file(&log).unwrap();
    let out = funes_at_a_terminal(&home, &funes_home, &log, &["add", "clyde"]);
    let transcript = String::from_utf8_lossy(&out.stdout);
    assert!(!out.status.success(), "{transcript}");
    assert!(
        transcript.contains("example's, from") && transcript.contains("`funes remove clyde` first"),
        "{transcript}"
    );
    assert!(!log.exists(), "setup did not run");
    assert!(
        fs::read_to_string(installed.join("manifest.json"))
            .unwrap()
            .contains("example/clyde"),
        "the installed files are untouched"
    );
    assert_eq!(recorded(), first);

    // `remove` runs the installed copy's setup, not the other publisher's — unasked, since the
    // copy is as funes installed and confirmed it — and takes the record.
    let out = funes_at_a_terminal(&home, &funes_home, &log, &["remove", "clyde"]);
    let transcript = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "{transcript}");
    assert!(!transcript.contains("Trust it?"), "{transcript}");
    assert!(fs::read_to_string(&log).unwrap().starts_with("v1\nremove\n"));
    assert!(!installed.exists() && !record.exists());

    // Now theirs installs, and is recorded as theirs.
    fs::remove_file(&log).unwrap();
    let out = funes_at_a_terminal(&home, &funes_home, &log, &["add", "clyde"]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stdout));
    assert!(fs::read_to_string(&log).unwrap().starts_with("v2\nadd\n"));
    assert_eq!(recorded()["repo"], "other/clyde");
}

/// A directory named on the command line is where the integration comes from, over
/// `$FUNES_INTEGRATIONS`, and the confirmation says what is about to run: the package by publisher
/// and version, and its source.
#[test]
fn an_integration_installs_from_a_directory_named_on_the_command_line() {
    let tmp = tempfile::tempdir().unwrap();
    let home = tmp.path().join("home");
    let funes_home = tmp.path().join("funes");
    let log = tmp.path().join("setup.log");
    fs::create_dir_all(&home).unwrap();
    let elsewhere = bundle(&tmp.path().join("elsewhere/clyde"), "clyde", CONTRACT_VERSION, "named");
    let from = elsewhere.to_str().unwrap();

    let out = funes_at_a_terminal(&home, &funes_home, &log, &["add", "clyde", "--from", from]);
    let transcript = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "{transcript}");
    assert!(
        transcript.contains(&format!(
            "clyde 1.0.0 by example (example/clyde), from {from}. Trust it?"
        )),
        "{transcript}"
    );
    assert!(fs::read_to_string(&log).unwrap().starts_with("named\nadd\n"));
    let recorded: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(home.join(".funes/agents/clyde.json")).unwrap()).unwrap();
    assert_eq!(recorded["origin"]["path"], from);

    // Neither a directory nor an archive URL is an error before anything runs.
    let out = funes(&home, &funes_home, &log, &["add", "clyde", "--from", "/nowhere/clyde"]);
    assert!(!out.status.success());
    assert!(
        stderr(&out).contains("is not a directory, nor an hf://buckets/… archive URL"),
        "{}",
        stderr(&out)
    );

    // Another directory's files, off a terminal: refused, naming the same.
    let other = bundle(&tmp.path().join("other/clyde"), "clyde", CONTRACT_VERSION, "other");
    fs::remove_file(&log).unwrap();
    let out = funes(
        &home,
        &funes_home,
        &log,
        &["add", "clyde", "--from", other.to_str().unwrap()],
    );
    assert!(!out.status.success());
    let err = stderr(&out);
    assert!(
        err.contains("clyde 1.0.0 by example (example/clyde) — comes from"),
        "{err}"
    );
    assert!(!log.exists(), "setup did not run");
}

/// A directory named relative to where the command ran is recorded absolute: the record says
/// where the files came from whatever directory funes ran in.
#[test]
fn a_relative_source_is_recorded_absolute() {
    let tmp = tempfile::tempdir().unwrap();
    let home = tmp.path().join("home");
    let funes_home = tmp.path().join("funes");
    let log = tmp.path().join("setup.log");
    fs::create_dir_all(&home).unwrap();
    let elsewhere = bundle(&tmp.path().join("elsewhere/clyde"), "clyde", CONTRACT_VERSION, "");

    let out = funes_at_a_terminal_in(
        tmp.path(),
        &home,
        &funes_home,
        &log,
        &["add", "clyde", "--from", "elsewhere/clyde"],
    );
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stdout));
    let recorded: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(home.join(".funes/agents/clyde.json")).unwrap()).unwrap();
    let path = PathBuf::from(recorded["origin"]["path"].as_str().unwrap());
    assert!(path.is_absolute(), "{}", path.display());
    assert_eq!(path.canonicalize().unwrap(), elsewhere.canonicalize().unwrap());
}

/// The memory bound is the host's, so a bare re-run keeps it, and an add naming another memory, or
/// `local`, changes nothing. A path stands in for a remote: nothing to check on the Hub, and nothing
/// is pushed to it.
#[test]
fn a_bare_re_add_keeps_the_memory_bound_and_a_named_one_changes_nothing() {
    let tmp = tempfile::tempdir().unwrap();
    let home = tmp.path().join("home");
    let funes_home = tmp.path().join("funes");
    let log = tmp.path().join("setup.log");
    bundle(&home.join("integrations/clyde"), "clyde", CONTRACT_VERSION, "");
    fs::create_dir_all(home.join(".clyde")).unwrap();
    fs::write(home.join(".clyde/history.funes.jsonl"), format!("{HISTORY}\n")).unwrap();
    let binding = funes_home.join("bound");
    let bound = || fs::read_to_string(&binding).ok().map(|text| text.trim().to_string());
    let memory = tmp.path().join("team-memory");
    let memory = memory.to_str().unwrap();
    // `local` is refused before anything runs, on a host bound to no memory as on a bound one.
    let refuses_local = || {
        let out = funes(&home, &funes_home, &log, &["add", "clyde", "local"]);
        let err = stderr(&out);
        assert!(
            !out.status.success() && err.contains("\"local\" is not a memory to bind"),
            "{err}"
        );
        assert!(!log.exists(), "setup ran");
    };

    refuses_local();
    assert!(bound().is_none());

    let out = funes_at_a_terminal(&home, &funes_home, &log, &["add", "clyde", memory]);
    let transcript = String::from_utf8_lossy(&out.stdout);
    assert!(
        fs::read_to_string(&log)
            .unwrap()
            .starts_with(&format!("add {memory}\n")),
        "{transcript}"
    );
    assert_eq!(bound().as_deref(), Some(memory));

    // Named nothing, the next run binds what the last one did.
    fs::remove_file(&log).unwrap();
    let out = funes(&home, &funes_home, &log, &["add", "clyde"]);
    assert!(
        fs::read_to_string(&log)
            .unwrap()
            .starts_with(&format!("add {memory}\n")),
        "{}",
        stderr(&out)
    );
    assert_eq!(bound().as_deref(), Some(memory));

    // On a bound host, another memory is refused before anything runs: `funes bind` changes the
    // memory.
    fs::remove_file(&log).unwrap();
    let out = funes(&home, &funes_home, &log, &["add", "clyde", "acme/other"]);
    let err = stderr(&out);
    assert!(
        !out.status.success()
            && err.contains(&format!("this host is bound to {memory}"))
            && err.contains("`funes bind acme/other`"),
        "{err}"
    );
    assert!(!log.exists(), "setup ran");
    assert_eq!(bound().as_deref(), Some(memory));

    refuses_local();
    assert_eq!(bound().as_deref(), Some(memory));
}

/// A setup that fails leaves the host bound as asked: the binding is the host's, and the next run
/// of the setup follows it.
#[test]
fn a_setup_that_fails_leaves_the_host_bound_as_asked() {
    let tmp = tempfile::tempdir().unwrap();
    let home = tmp.path().join("home");
    let funes_home = tmp.path().join("funes");
    let log = tmp.path().join("setup.log");
    let source = bundle(&home.join("integrations/clyde"), "clyde", CONTRACT_VERSION, "");
    fs::create_dir_all(home.join(".clyde")).unwrap();
    fs::write(home.join(".clyde/history.funes.jsonl"), format!("{HISTORY}\n")).unwrap();
    let binding = funes_home.join("bound");
    let memory = tmp.path().join("team-memory");
    let memory = memory.to_str().unwrap();

    funes_at_a_terminal(&home, &funes_home, &log, &["add", "clyde"]);
    assert!(!binding.exists());

    // Bound by an add whose setup exits before it changes anything.
    let working = fs::read_to_string(source.join("setup")).unwrap();
    fs::write(source.join("setup"), format!("{working}[ \"$1\" != add ] || exit 7\n")).unwrap();
    fs::remove_file(&log).unwrap();
    let out = funes_at_a_terminal(&home, &funes_home, &log, &["add", "clyde", memory]);
    let transcript = String::from_utf8_lossy(&out.stdout);
    assert!(
        !out.status.success() && transcript.contains("exit Some(7)"),
        "{transcript}"
    );
    assert!(
        fs::read_to_string(&log)
            .unwrap()
            .starts_with(&format!("add {memory}\n")),
        "setup ran"
    );
    assert_eq!(fs::read_to_string(&binding).unwrap().trim(), memory, "bound as asked");

    // Working again, a bare re-run follows the memory: the host's.
    fs::write(source.join("setup"), working).unwrap();
    fs::remove_file(&log).unwrap();
    let out = funes_at_a_terminal(&home, &funes_home, &log, &["add", "clyde"]);
    assert!(
        fs::read_to_string(&log)
            .unwrap()
            .starts_with(&format!("add {memory}\n")),
        "{}",
        String::from_utf8_lossy(&out.stdout)
    );
}

/// Setup ran, so the install is recorded — even when a later step of the bootstrap fails: the
/// files it installed are what the agent runs, and an unattended removal must find them recorded.
#[test]
fn a_failed_first_push_still_records_the_install() {
    let tmp = tempfile::tempdir().unwrap();
    let home = tmp.path().join("home");
    let funes_home = tmp.path().join("funes");
    let log = tmp.path().join("setup.log");
    bundle(&home.join("integrations/clyde"), "clyde", CONTRACT_VERSION, "v1");
    fs::create_dir_all(home.join(".clyde")).unwrap();
    fs::write(home.join(".clyde/history.funes.jsonl"), format!("{HISTORY}\n")).unwrap();
    let record = home.join(".funes/agents/clyde.json");

    // Offline, a local memory that has its model takes nothing from the bound one: the first push
    // fails, after setup and the seed.
    support::assert_success(&funes_at_a_terminal(
        &home,
        &funes_home,
        &log,
        &["index", "--multilingual"],
    ));
    let out = funes_offline_at_a_terminal(&home, &funes_home, &log, &["add", "clyde", "acme/memory"]);
    let transcript = String::from_utf8_lossy(&out.stdout);
    assert!(!out.status.success(), "{transcript}");
    assert!(transcript.contains("is unreachable right now"), "{transcript}");
    assert!(fs::read_to_string(&log).unwrap().starts_with("v1\nadd"), "setup ran");
    assert!(record.exists(), "recorded all the same");

    // Recorded and intact, it removes unattended.
    fs::remove_file(&log).unwrap();
    let out = funes_pinned(&home, &funes_home, &log, &["remove", "clyde"]);
    assert!(out.status.success(), "{}", stderr(&out));
    assert!(fs::read_to_string(&log).unwrap().starts_with("v1\nremove\n"));
    assert!(!record.exists());
}

/// `bind` skips the first push to a memory this host already pushed to. A receipt with a chunk id
/// marks such a memory. An empty receipt (left by an aborted prompt) does not.
#[test]
fn bind_leaves_a_memory_this_host_published_to_before_to_the_next_push() {
    for (receipt, known) in [("chunk-1\n", true), ("", false)] {
        let tmp = tempfile::tempdir().unwrap();
        let home = tmp.path().join("home");
        let funes_home = tmp.path().join("funes");
        let log = tmp.path().join("setup.log");
        fs::create_dir_all(&home).unwrap();
        support::assert_success(&funes_at_a_terminal(
            &home,
            &funes_home,
            &log,
            &["index", "--multilingual"],
        ));
        let path = funes_home.join("pushed/hf___datasets_acme_memory");
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, receipt).unwrap();

        // Offline, binding succeeds and any push fails, which tells whether one was attempted.
        let out = funes_offline_at_a_terminal(&home, &funes_home, &log, &["bind", "acme/memory"]);
        let transcript = String::from_utf8_lossy(&out.stdout);
        assert_eq!(out.status.success(), known, "{transcript}");
        assert_eq!(
            transcript.contains("the first push there did not go through"),
            !known,
            "{transcript}"
        );
        assert_eq!(
            fs::read_to_string(funes_home.join("bound")).unwrap().trim(),
            "acme/memory"
        );
    }
}

/// Installed, an integration runs as installed: nothing is fetched to rebind or remove it, and a
/// copy confirmed once runs unasked until one of its files changes — or its files are named again.
#[test]
fn an_installed_integration_runs_as_installed_and_unasked_until_it_changes() {
    let tmp = tempfile::tempdir().unwrap();
    let home = tmp.path().join("home");
    let funes_home = tmp.path().join("funes");
    let log = tmp.path().join("setup.log");
    let source = bundle(&home.join("integrations/clyde"), "clyde", CONTRACT_VERSION, "v1");
    let installed = home.join(".funes/agents/clyde");
    let record = home.join(".funes/agents/clyde.json");
    // A history to seed, so the adds after the first are not first adds and run unattended.
    fs::create_dir_all(home.join(".clyde")).unwrap();
    fs::write(home.join(".clyde/history.funes.jsonl"), format!("{HISTORY}\n")).unwrap();

    // Installed from `$FUNES_INTEGRATIONS`, confirmed once.
    let out = funes_at_a_terminal(&home, &funes_home, &log, &["add", "clyde"]);
    let transcript = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success() && transcript.contains("Trust it?"), "{transcript}");
    assert!(record.exists());

    // With no source in sight, the installed copy runs — unasked, off a terminal.
    fs::remove_file(&log).unwrap();
    let out = funes_pinned(&home, &funes_home, &log, &["add", "clyde"]);
    assert!(out.status.success(), "{}", stderr(&out));
    assert!(fs::read_to_string(&log).unwrap().starts_with("v1\nadd\n"));

    // A newer source is not fetched for it…
    bundle(&source, "clyde", CONTRACT_VERSION, "v2");
    fs::remove_file(&log).unwrap();
    let out = funes_pinned(&home, &funes_home, &log, &["add", "clyde"]);
    assert!(out.status.success(), "{}", stderr(&out));
    assert!(fs::read_to_string(&log).unwrap().starts_with("v1\nadd\n"), "pinned");

    // …until its source is consulted again — `$FUNES_INTEGRATIONS` is, on every run — when the
    // changed files are confirmed anew.
    fs::remove_file(&log).unwrap();
    let out = funes_at_a_terminal(&home, &funes_home, &log, &["add", "clyde"]);
    let transcript = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success() && transcript.contains("Trust it?"), "{transcript}");
    assert!(fs::read_to_string(&log).unwrap().starts_with("v2\nadd\n"));

    // The same source again, unchanged: confirmed once is enough, even off a terminal.
    fs::remove_file(&log).unwrap();
    let out = funes(&home, &funes_home, &log, &["add", "clyde"]);
    assert!(out.status.success(), "{}", stderr(&out));
    assert!(fs::read_to_string(&log).unwrap().starts_with("v2\nadd\n"));

    // A file edited in place is not what funes installed: asked again, refused off a terminal.
    let setup = installed.join("setup");
    let mut edited = fs::read_to_string(&setup).unwrap();
    edited.push_str("# edited by hand\n");
    fs::write(&setup, edited).unwrap();
    fs::remove_file(&log).unwrap();
    let out = funes_pinned(&home, &funes_home, &log, &["add", "clyde"]);
    assert!(!out.status.success());
    let err = stderr(&out);
    assert!(err.contains("whose setup changed since funes installed it"), "{err}");
    assert!(err.contains("run this in a terminal"), "{err}");
    assert!(!log.exists(), "setup did not run");

    // Removal runs the installed copy, fetching nothing — the edited one once confirmed.
    let out = funes_at_a_terminal(&home, &funes_home, &log, &["remove", "clyde"]);
    let transcript = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success() && transcript.contains("Trust it?"), "{transcript}");
    assert!(fs::read_to_string(&log).unwrap().starts_with("v2\nremove\n"));
    assert!(!installed.exists() && !record.exists());
}

/// One turn of clyde's history, under a facet of the integration's own choosing.
const HISTORY: &str = r#"{"format":1,"session_id":"h-1","turn_uuid":"t0","seq":0,"ts":"2026-03-01T00:00:00Z","role":"user","harness":"clydebot","blocks":[{"block_type":"text","text":"the widget cache must be invalidated on every deploy: stale entries broke checkout twice"}]}"#;

#[test]
fn a_fifth_integration_seeds_and_drains_its_spool_under_its_own_facet() {
    let tmp = tempfile::tempdir().unwrap();
    let home = tmp.path().join("home");
    let funes_home = tmp.path().join("funes");
    let log = tmp.path().join("setup.log");
    install(&home, "clyde", CONTRACT_VERSION);
    fs::create_dir_all(home.join(".clyde")).unwrap();
    fs::write(home.join(".clyde/history.funes.jsonl"), format!("{HISTORY}\n")).unwrap();

    // The seed finds the spool by the id funes handed setup, indexes it, and drains it.
    let out = funes_at_a_terminal(&home, &funes_home, &log, &["add", "clyde"]);
    let transcript = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "{transcript}");
    assert!(
        transcript.contains("indexing your recent clyde sessions"),
        "{transcript}"
    );
    assert!(
        !funes_home.join("spool/clyde/h-1.funes.jsonl").exists(),
        "the seed drained the spool"
    );

    // The facet is the turns', not the spool's: recall filters on what clyde wrote.
    let recall = |harness: &str| -> String {
        let out = funes(
            &home,
            &funes_home,
            &log,
            &["recall", "--harness", harness, "widget cache invalidated on deploy"],
        );
        format!("{}{}", String::from_utf8_lossy(&out.stdout), stderr(&out))
    };
    let hits = recall("clydebot");
    assert!(hits.contains("clydebot") && hits.contains("h-1"), "{hits}");
    assert!(!recall("clyde").contains("h-1"), "the spool's name is not a facet");
    let out = funes(
        &home,
        &funes_home,
        &log,
        &["index", "--multilingual", "--harness", "clyde"],
    );
    assert!(stderr(&out).contains("a memory keeps the model"), "{}", stderr(&out));

    // `--harness <id>` selects the spool with no list of agents to consult; a name no producer
    // created is refused, not swept.
    support::assert_success(&funes(&home, &funes_home, &log, &["index", "--harness", "clyde"]));
    let out = funes(&home, &funes_home, &log, &["index", "--harness", "nope"]);
    assert!(!out.status.success());
    // The wording is stale_install_notice's to pin.
    assert!(
        stderr(&out).contains("the nope integration does not match"),
        "{}",
        stderr(&out)
    );
}

#[test]
fn a_first_add_answered_multilingual_creates_a_multilingual_memory() {
    let tmp = tempfile::tempdir().unwrap();
    let home = tmp.path().join("home");
    let funes_home = tmp.path().join("funes");
    let log = tmp.path().join("setup.log");
    install(&home, "clyde", CONTRACT_VERSION);
    fs::create_dir_all(home.join(".clyde")).unwrap();
    fs::write(home.join(".clyde/history.funes.jsonl"), format!("{HISTORY}\n")).unwrap();

    let out = funes_at_a_terminal_answering(&home, &funes_home, &log, &["add", "clyde"], ANSWER_MULTILINGUAL);
    let transcript = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "{transcript}");
    assert!(
        transcript.contains("indexing your recent clyde sessions"),
        "{transcript}"
    );
    support::assert_success(&funes(
        &home,
        &funes_home,
        &log,
        &["index", "--multilingual", "--harness", "clyde"],
    ));
}

#[tokio::test]
async fn a_bound_memory_gives_its_model_and_refuses_another() {
    let tmp = tempfile::tempdir().unwrap();
    let home = tmp.path().join("home");
    let funes_home = tmp.path().join("funes");
    let log = tmp.path().join("setup.log");
    install(&home, "clyde", CONTRACT_VERSION);
    fs::create_dir_all(home.join(".clyde")).unwrap();
    fs::write(home.join(".clyde/history.funes.jsonl"), format!("{HISTORY}\n")).unwrap();
    let (e5, bge) = (tmp.path().join("e5-memory"), tmp.path().join("bge-memory"));
    support::memory_of(EmbeddingModel::MultilingualE5Small, &["给表加上索引"], &e5).await;
    support::memory_of(EmbeddingModel::BgeSmallEn, &["add an index to the table"], &bge).await;
    let (e5, bge) = (e5.to_str().unwrap(), bge.to_str().unwrap());

    let out = funes_at_a_terminal(&home, &funes_home, &log, &["add", "clyde", e5]);
    let transcript = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "{transcript}");
    assert!(!transcript.contains("[E/m]"), "{transcript}");
    assert!(transcript.contains(&format!("the model of {e5}")), "{transcript}");
    support::assert_success(&funes(
        &home,
        &funes_home,
        &log,
        &["index", "--multilingual", "--harness", "clyde"],
    ));

    fs::remove_file(&log).unwrap();
    let out = funes_at_a_terminal(&home, &funes_home, &log, &["bind", bge]);
    let transcript = String::from_utf8_lossy(&out.stdout);
    assert!(!out.status.success(), "{transcript}");
    assert!(transcript.contains(&format!("{bge} is embedded with")), "{transcript}");
    assert!(!log.exists(), "setup ran");
}

#[test]
fn an_empty_bound_memory_gives_its_model() {
    let tmp = tempfile::tempdir().unwrap();
    let home = tmp.path().join("home");
    let funes_home = tmp.path().join("funes");
    let log = tmp.path().join("setup.log");
    install(&home, "clyde", CONTRACT_VERSION);
    fs::create_dir_all(home.join(".clyde")).unwrap();
    fs::write(home.join(".clyde/history.funes.jsonl"), format!("{HISTORY}\n")).unwrap();
    // The memory `funes index --multilingual` leaves on another home: no rows, a model.
    let other = tmp.path().join("other");
    support::assert_success(&funes_at_a_terminal(&home, &other, &log, &["index", "--multilingual"]));
    let bound = other.join("memory");
    let bound = bound.to_str().unwrap();

    let out = funes_at_a_terminal(&home, &funes_home, &log, &["add", "clyde", bound]);
    let transcript = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "{transcript}");
    assert!(transcript.contains(&format!("the model of {bound}")), "{transcript}");
    support::assert_success(&funes(
        &home,
        &funes_home,
        &log,
        &["index", "--multilingual", "--harness", "clyde"],
    ));
}

/// Bound with no local memory, a host takes the memory's model as an add does: the next index, a
/// hook's included, embeds as the memory does.
#[tokio::test]
async fn binding_a_host_with_no_local_memory_gives_it_the_memorys_model() {
    let tmp = tempfile::tempdir().unwrap();
    let home = tmp.path().join("home");
    let funes_home = tmp.path().join("funes");
    let log = tmp.path().join("setup.log");
    let e5 = tmp.path().join("e5-memory");
    support::memory_of(EmbeddingModel::MultilingualE5Small, &["给表加上索引"], &e5).await;
    let e5 = e5.to_str().unwrap();

    let out = funes(&home, &funes_home, &log, &["bind", e5]);
    support::assert_success(&out);
    assert!(stderr(&out).contains(&format!("the model of {e5}")), "{}", stderr(&out));
    let local = dataset::open(&dataset::table_uri(funes_home.join("memory")), Default::default())
        .await
        .unwrap();
    assert_eq!(
        dataset::embedding_model(&local).unwrap(),
        EmbeddingModel::MultilingualE5Small
    );
}

#[test]
fn an_unreachable_bound_memory_stops_only_a_first_add() {
    let tmp = tempfile::tempdir().unwrap();
    let home = tmp.path().join("home");
    let funes_home = tmp.path().join("funes");
    let log = tmp.path().join("setup.log");
    install(&home, "clyde", CONTRACT_VERSION);
    fs::create_dir_all(home.join(".clyde")).unwrap();
    fs::write(home.join(".clyde/history.funes.jsonl"), format!("{HISTORY}\n")).unwrap();
    let add_offline = || {
        let out = funes_offline_at_a_terminal(&home, &funes_home, &log, &["add", "clyde", "acme/memory"]);
        String::from_utf8_lossy(&out.stdout).into_owned()
    };

    let transcript = add_offline();
    assert!(transcript.contains("can't read acme/memory"), "{transcript}");
    assert!(!transcript.contains("proceeding"), "{transcript}");
    assert!(!log.exists(), "setup ran");

    // A local memory with its model has nothing to take from the bound one.
    support::assert_success(&funes_at_a_terminal(
        &home,
        &funes_home,
        &log,
        &["index", "--multilingual"],
    ));
    let transcript = add_offline();
    assert!(
        transcript.contains("can't reach acme/memory right now — proceeding"),
        "{transcript}"
    );
    assert!(log.exists(), "setup did not run");
}

#[test]
fn a_first_add_in_another_language_than_english_defaults_to_multilingual() {
    let tmp = tempfile::tempdir().unwrap();
    let home = tmp.path().join("home");
    let funes_home = tmp.path().join("funes");
    let log = tmp.path().join("setup.log");
    install(&home, "clyde", CONTRACT_VERSION);
    fs::create_dir_all(home.join(".clyde")).unwrap();
    fs::write(home.join(".clyde/history.funes.jsonl"), format!("{HISTORY}\n")).unwrap();

    let out = funes_at_a_terminal_answering(&home, &funes_home, &log, &["add", "clyde"], ANSWER_YES_IN_CHINESE);
    let transcript = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "{transcript}");
    assert!(transcript.contains("[e/M]"), "{transcript}");
    support::assert_success(&funes(
        &home,
        &funes_home,
        &log,
        &["index", "--multilingual", "--harness", "clyde"],
    ));
}

/// A memory `funes index --multilingual` created empty still gets the first add's index.
#[test]
fn an_empty_memory_still_gets_the_first_index() {
    let tmp = tempfile::tempdir().unwrap();
    let home = tmp.path().join("home");
    let funes_home = tmp.path().join("funes");
    let log = tmp.path().join("setup.log");
    install(&home, "clyde", CONTRACT_VERSION);
    fs::create_dir_all(home.join(".clyde")).unwrap();
    fs::write(home.join(".clyde/history.funes.jsonl"), format!("{HISTORY}\n")).unwrap();

    support::assert_success(&funes_at_a_terminal(
        &home,
        &funes_home,
        &log,
        &["index", "--multilingual"],
    ));
    let out = funes_at_a_terminal(&home, &funes_home, &log, &["add", "clyde"]);
    let transcript = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "{transcript}");
    assert!(
        transcript.contains("indexing your recent clyde sessions"),
        "{transcript}"
    );
    let out = funes(
        &home,
        &funes_home,
        &log,
        &["recall", "widget cache invalidated on deploy"],
    );
    assert!(String::from_utf8_lossy(&out.stdout).contains("h-1"), "{}", stderr(&out));
}

/// Declining the first index at its prompt installs nothing: setup never runs, so nothing is
/// converted, and nothing is indexed — and the manifest of the install already there is put
/// back, since that install is still what the agent runs.
#[test]
fn declining_the_first_index_installs_nothing() {
    let tmp = tempfile::tempdir().unwrap();
    let home = tmp.path().join("home");
    let funes_home = tmp.path().join("funes");
    let log = tmp.path().join("setup.log");
    bundle(&home.join("integrations/clyde"), "clyde", CONTRACT_VERSION, "");
    fs::create_dir_all(home.join(".clyde")).unwrap();
    fs::write(home.join(".clyde/history.funes.jsonl"), format!("{HISTORY}\n")).unwrap();
    let installed = install(&home, "clyde", CONTRACT_VERSION);
    let previous = format!(
        r#"{{"contract_version":{CONTRACT_VERSION},"id":"clyde","label":"Clyde as installed","repo":"example/clyde"}}"#
    );
    fs::write(installed.join("manifest.json"), &previous).unwrap();

    let out = funes_at_a_terminal_answering(&home, &funes_home, &log, &["add", "clyde"], DECLINE_INDEX);
    let transcript = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "{transcript}");
    assert!(transcript.contains("nothing was wired up"), "{transcript}");
    assert!(!log.exists(), "setup did not run");
    assert!(!funes_home.join("spool").exists(), "nothing converted");
    assert!(!funes_home.join("memory").exists(), "nothing indexed");
    assert_eq!(
        fs::read_to_string(installed.join("manifest.json")).unwrap(),
        previous,
        "the manifest says what setup last installed"
    );
    assert!(!home.join(".funes/agents/clyde.json").exists(), "nothing recorded");
}

/// A first install that stops before setup — trust declined, the first index declined — leaves
/// nothing in the registry: the files fetched for it were never an installed copy, so the next
/// run fetches afresh and asks afresh rather than about "the installed copy, recorded by nothing".
#[test]
fn an_abandoned_first_install_leaves_nothing_in_the_registry() {
    let tmp = tempfile::tempdir().unwrap();
    let home = tmp.path().join("home");
    let funes_home = tmp.path().join("funes");
    let log = tmp.path().join("setup.log");
    bundle(&home.join("integrations/clyde"), "clyde", CONTRACT_VERSION, "");
    let installed = home.join(".funes/agents/clyde");

    let out = funes_at_a_terminal_answering(&home, &funes_home, &log, &["add", "clyde"], DECLINE_TRUST);
    let transcript = String::from_utf8_lossy(&out.stdout);
    assert!(
        !out.status.success() && transcript.contains("not confirmed"),
        "{transcript}"
    );
    assert!(!installed.exists(), "declined files do not stay installed");

    let out = funes_at_a_terminal_answering(&home, &funes_home, &log, &["add", "clyde"], DECLINE_INDEX);
    let transcript = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success() && transcript.contains("nothing was wired up"),
        "{transcript}"
    );
    assert!(!installed.exists() && !log.exists(), "nothing installed, nothing run");

    // The next run is a first install again: the source, confirmed as such.
    let out = funes_at_a_terminal(&home, &funes_home, &log, &["add", "clyde"]);
    let transcript = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success() && transcript.contains("$FUNES_INTEGRATIONS"),
        "{transcript}"
    );
    assert!(!transcript.contains("recorded by nothing"), "{transcript}");
    assert!(home.join(".funes/agents/clyde.json").exists());
}

/// A setup that fails part-way may have wired some of the agent to its files, so the install is
/// recorded all the same: `remove` runs it unasked, and a re-run does not ask about it either.
#[test]
fn a_setup_that_failed_is_recorded_and_removes_unasked() {
    let tmp = tempfile::tempdir().unwrap();
    let home = tmp.path().join("home");
    let funes_home = tmp.path().join("funes");
    let log = tmp.path().join("setup.log");
    let source = bundle(&home.join("integrations/clyde"), "clyde", CONTRACT_VERSION, "");
    let mut setup = fs::read_to_string(source.join("setup")).unwrap();
    setup.push_str("[ \"$1\" != add ] || exit 7\n");
    fs::write(source.join("setup"), setup).unwrap();
    let installed = home.join(".funes/agents/clyde");
    let record = home.join(".funes/agents/clyde.json");

    let out = funes_at_a_terminal(&home, &funes_home, &log, &["add", "clyde"]);
    let transcript = String::from_utf8_lossy(&out.stdout);
    assert!(
        !out.status.success() && transcript.contains("exit Some(7)"),
        "{transcript}"
    );
    assert!(fs::read_to_string(&log).unwrap().starts_with("add\n"), "setup ran");
    assert!(installed.exists() && record.exists(), "recorded as installed");

    fs::remove_file(&log).unwrap();
    let out = funes_pinned(&home, &funes_home, &log, &["remove", "clyde"]);
    assert!(out.status.success(), "{}", stderr(&out));
    assert!(fs::read_to_string(&log).unwrap().starts_with("remove\n"));
    assert!(!installed.exists() && !record.exists());
}

#[test]
fn an_installed_only_integration_adds_and_removes_once_trusted_at_a_terminal() {
    let tmp = tempfile::tempdir().unwrap();
    let home = tmp.path().join("home");
    let funes_home = tmp.path().join("funes");
    let log = tmp.path().join("setup.log");
    let dir = install(&home, "clyde", CONTRACT_VERSION);
    let memory = tmp.path().join("team-memory");
    // What a hook from before this install left when it asked for a spool nothing wrote.
    let stamp = funes_home.join("spool/clyde.missing");
    let refused = || {
        fs::create_dir_all(stamp.parent().unwrap()).unwrap();
        fs::write(&stamp, "").unwrap();
    };
    refused();

    let out = funes_at_a_terminal(&home, &funes_home, &log, &["add", "clyde", memory.to_str().unwrap()]);
    let transcript = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "{transcript}");
    assert!(transcript.contains("Trust it? [y/N]"), "{transcript}");
    assert!(!stamp.exists(), "add forgets the refusals");
    // Setup ran with the verb, the memory, and the contract environment.
    assert_eq!(
        fs::read_to_string(&log).unwrap(),
        format!(
            "add {}\nFUNES_BIN=funes\nFUNES_HOME={}\nFUNES_AGENT_ID=clyde\n",
            memory.display(),
            funes_home.display()
        )
    );
    // Clyde wrote no spool, so there was nothing to seed — noted, not failed.
    assert!(transcript.contains("no clyde sessions to index yet"), "{transcript}");
    assert!(
        !home.join(".funes/agents/clyde.json").exists(),
        "nothing refreshed the files, so nothing is recorded"
    );

    fs::remove_file(&log).unwrap();
    refused();
    let out = funes_at_a_terminal(&home, &funes_home, &log, &["remove", "clyde"]);
    let transcript = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "{transcript}");
    assert!(transcript.contains("Trust it? [y/N]"), "{transcript}");
    assert!(fs::read_to_string(&log).unwrap().starts_with("remove\n"));
    assert!(!dir.exists(), "the installed copy is taken with the integration");
    assert!(
        !stamp.exists(),
        "remove forgets the refusals with the hooks that left them"
    );

    // Gone, with no source to refresh it from: a second remove has nothing to do and says so.
    fs::remove_file(&log).unwrap();
    refused();
    let out = funes(&home, &funes_home, &log, &["remove", "clyde"]);
    assert!(out.status.success(), "{}", stderr(&out));
    assert!(stderr(&out).starts_with("nothing to remove"), "{}", stderr(&out));
    assert!(!log.exists(), "no setup ran");
    assert!(!stamp.exists(), "and forgets the refusals all the same");

    // Without `$FUNES_INTEGRATIONS` too: `remove` runs the installed copy, so no source is asked.
    let out = funes_pinned(&home, &funes_home, &log, &["remove", "clyde"]);
    assert!(out.status.success(), "{}", stderr(&out));
    assert_eq!(stderr(&out), "nothing to remove — no clyde integration is installed.\n");
}

#[test]
fn an_installed_only_integration_reaches_the_trust_confirmation() {
    let tmp = tempfile::tempdir().unwrap();
    let home = tmp.path().join("home");
    let funes_home = tmp.path().join("funes");
    let log = tmp.path().join("setup.log");
    let dir = install(&home, "clyde", CONTRACT_VERSION);

    // Resolved from its installed copy, which funes can't vouch for, so off a terminal the run
    // stops at the confirmation — before setup and before any memory bootstrap.
    let out = funes(&home, &funes_home, &log, &["add", "clyde"]);
    assert!(!out.status.success());
    let err = stderr(&out);
    assert!(err.contains("the installed copy, recorded by nothing"), "{err}");
    assert!(err.contains("run this in a terminal to confirm it"), "{err}");
    assert!(!log.exists(), "setup did not run");
    assert!(!funes_home.exists(), "no memory bootstrap started");
    assert!(dir.join("setup").exists(), "the installed copy is kept");

    // `remove` resolves the same way.
    let out = funes(&home, &funes_home, &log, &["remove", "clyde"]);
    assert!(!out.status.success());
    let err = stderr(&out);
    assert!(err.contains("the installed copy, recorded by nothing"), "{err}");
    assert!(!log.exists(), "setup did not run");
    assert!(dir.exists(), "an unconfirmed remove deletes nothing");
}

#[test]
fn an_invalid_installed_integration_fails_before_anything_runs() {
    let tmp = tempfile::tempdir().unwrap();
    let home = tmp.path().join("home");
    let funes_home = tmp.path().join("funes");
    let log = tmp.path().join("setup.log");
    install(&home, "clyde", CONTRACT_VERSION + 1);

    let out = funes(&home, &funes_home, &log, &["add", "clyde"]);
    assert!(!out.status.success());
    let err = stderr(&out);
    assert!(
        err.contains(&format!("contract version {}", CONTRACT_VERSION + 1)),
        "{err}"
    );
    assert!(!err.contains("Trust it?"), "refused before the confirmation: {err}");
    assert!(!log.exists(), "setup did not run");
    assert!(!funes_home.exists(), "no memory bootstrap started");
}

/// `funes update` re-runs an integration's setup only when its source holds other files, bound to
/// the memory it was.
#[test]
fn update_runs_setup_only_for_changed_files_and_keeps_the_binding() {
    let tmp = tempfile::tempdir().unwrap();
    let home = tmp.path().join("home");
    let funes_home = tmp.path().join("funes");
    let log = tmp.path().join("setup.log");
    let source = bundle(&home.join("integrations/clyde"), "clyde", CONTRACT_VERSION, "v1");
    let memory = tmp.path().join("team-memory");
    let memory = memory.to_str().unwrap();
    let out = funes_at_a_terminal(&home, &funes_home, &log, &["add", "clyde", memory]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stdout));

    fs::remove_file(&log).unwrap();
    let integrations = home.join("integrations");
    let out = update(&home, &funes_home, &log, Some(&integrations), false);
    let said = String::from_utf8_lossy(&out.stdout);
    assert!(said.contains("The clyde integration is up to date."), "{said}");
    assert!(!stderr(&out).contains("could not be updated"), "{}", stderr(&out));
    assert!(!log.exists(), "setup did not run");

    bundle(&source, "clyde", CONTRACT_VERSION, "v2");
    release(&source, "1.1.0");
    let out = update(&home, &funes_home, &log, Some(&integrations), true);
    let transcript = String::from_utf8_lossy(&out.stdout);
    assert!(
        transcript.contains("Updated the clyde integration to 1.1.0."),
        "{transcript}"
    );
    assert!(fs::read_to_string(&log)
        .unwrap()
        .starts_with(&format!("v2\nadd {memory}\n")));
    let recorded: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(home.join(".funes/agents/clyde.json")).unwrap()).unwrap();
    assert_eq!(recorded["version"], "1.1.0");
}

/// A refresh refused at the trust confirmation leaves every installed file as it was, for `add`
/// and `update` alike: the agent's hooks run those files.
#[test]
fn a_refused_refresh_leaves_every_installed_file_unchanged() {
    let tmp = tempfile::tempdir().unwrap();
    let home = tmp.path().join("home");
    let funes_home = tmp.path().join("funes");
    let log = tmp.path().join("setup.log");
    let source = bundle(&home.join("integrations/clyde"), "clyde", CONTRACT_VERSION, "v1");
    let out = funes_at_a_terminal(&home, &funes_home, &log, &["add", "clyde"]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stdout));
    let agents = home.join(".funes/agents");
    let installed = files_under(&agents);

    bundle(&source, "clyde", CONTRACT_VERSION, "v2");
    release(&source, "1.1.0");
    let out = funes_at_a_terminal_answering(&home, &funes_home, &log, &["add", "clyde"], DECLINE_TRUST);
    let transcript = String::from_utf8_lossy(&out.stdout);
    assert!(
        !out.status.success() && transcript.contains("not confirmed"),
        "{transcript}"
    );
    assert_eq!(files_under(&agents), installed);

    let out = update(&home, &funes_home, &log, Some(&home.join("integrations")), false);
    let err = stderr(&out);
    assert!(err.contains("the clyde integration could not be updated"), "{err}");
    assert_eq!(files_under(&agents), installed);
}

/// An installed file changed since its install is put back on update, unasked: its source holds
/// the files confirmed once.
#[test]
fn update_puts_back_an_installed_file_changed_since() {
    let tmp = tempfile::tempdir().unwrap();
    let home = tmp.path().join("home");
    let funes_home = tmp.path().join("funes");
    let log = tmp.path().join("setup.log");
    let source = bundle(&home.join("integrations/clyde"), "clyde", CONTRACT_VERSION, "v1");
    let out = funes_at_a_terminal(&home, &funes_home, &log, &["add", "clyde"]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stdout));

    let setup = home.join(".funes/agents/clyde/setup");
    let mut edited = fs::read_to_string(&setup).unwrap();
    edited.push_str("# edited by hand\n");
    fs::write(&setup, edited).unwrap();
    let out = update(&home, &funes_home, &log, Some(&home.join("integrations")), false);
    let said = String::from_utf8_lossy(&out.stdout);
    assert!(said.contains("Updated the clyde integration"), "{said}{}", stderr(&out));
    assert_eq!(
        fs::read_to_string(&setup).unwrap(),
        fs::read_to_string(source.join("setup")).unwrap()
    );
}

/// An integration whose update is refused stays as installed, and the others still update.
#[test]
fn a_refused_integration_update_leaves_it_as_installed_and_the_others_to_theirs() {
    let tmp = tempfile::tempdir().unwrap();
    let home = tmp.path().join("home");
    let funes_home = tmp.path().join("funes");
    let log = tmp.path().join("setup.log");
    let clyde = bundle(&home.join("integrations/clyde"), "clyde", CONTRACT_VERSION, "");
    bundle(&home.join("integrations/dotty"), "dotty", CONTRACT_VERSION, "");
    for id in ["clyde", "dotty"] {
        let out = funes_at_a_terminal(&home, &funes_home, &log, &["add", id]);
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stdout));
    }

    release(&clyde, "1.1.0");
    fs::remove_file(&log).unwrap();
    let out = update(&home, &funes_home, &log, Some(&home.join("integrations")), false);
    let err = stderr(&out);
    assert!(err.contains("the clyde integration could not be updated"), "{err}");
    assert!(err.contains("run this in a terminal"), "{err}");
    assert!(!log.exists(), "setup did not run");
    let manifest = fs::read_to_string(home.join(".funes/agents/clyde/manifest.json")).unwrap();
    assert!(manifest.contains(r#""version":"1.0.0""#), "{manifest}");
    let said = String::from_utf8_lossy(&out.stdout);
    assert!(said.contains("The dotty integration is up to date."), "{said}");
}

/// An integration named with `--from` stays as named through `funes update`.
#[test]
fn update_leaves_an_integration_named_with_from_as_installed() {
    let tmp = tempfile::tempdir().unwrap();
    let home = tmp.path().join("home");
    let funes_home = tmp.path().join("funes");
    let log = tmp.path().join("setup.log");
    fs::create_dir_all(&home).unwrap();
    let elsewhere = bundle(&tmp.path().join("elsewhere/clyde"), "clyde", CONTRACT_VERSION, "named");
    let from = elsewhere.to_str().unwrap();
    let out = funes_at_a_terminal(&home, &funes_home, &log, &["add", "clyde", "--from", from]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stdout));

    bundle(&elsewhere, "clyde", CONTRACT_VERSION, "changed");
    fs::remove_file(&log).unwrap();
    let out = update(&home, &funes_home, &log, None, false);
    assert!(!stderr(&out).contains("could not be updated"), "{}", stderr(&out));
    let said = String::from_utf8_lossy(&out.stdout);
    assert!(
        said.contains(&format!(
            "The clyde integration stays as installed from {from} until `funes add clyde --from` names its source again."
        )),
        "{said}"
    );
    assert!(!log.exists(), "setup did not run");
}

/// A copy funes has no record of installing is brought to what its source holds, like the
/// catalog's; one its source does not list stays as placed, and the update says so.
#[test]
fn update_brings_an_unrecorded_copy_to_its_source_or_leaves_it_as_placed() {
    let tmp = tempfile::tempdir().unwrap();
    let home = tmp.path().join("home");
    let funes_home = tmp.path().join("funes");
    let log = tmp.path().join("setup.log");
    install(&home, "clyde", CONTRACT_VERSION);
    let integrations = home.join("integrations");
    fs::create_dir_all(&integrations).unwrap();

    let out = update(&home, &funes_home, &log, Some(&integrations), false);
    assert!(!stderr(&out).contains("could not be updated"), "{}", stderr(&out));
    let said = String::from_utf8_lossy(&out.stdout);
    assert!(
        said.contains("The clyde integration stays as placed: $FUNES_INTEGRATIONS holds no clyde."),
        "{said}"
    );
    assert!(!log.exists(), "setup did not run");

    let source = bundle(&integrations.join("clyde"), "clyde", CONTRACT_VERSION, "v2");
    release(&source, "1.1.0");
    let out = update(&home, &funes_home, &log, Some(&integrations), true);
    let transcript = String::from_utf8_lossy(&out.stdout);
    assert!(transcript.contains("Trust it? [y/N]"), "{transcript}");
    assert!(
        transcript.contains("Updated the clyde integration to 1.1.0."),
        "{transcript}"
    );
    assert!(fs::read_to_string(&log).unwrap().starts_with("v2\nadd\n"));
    let recorded: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(home.join(".funes/agents/clyde.json")).unwrap()).unwrap();
    assert_eq!(recorded["version"], "1.1.0");
}

/// The memory is the host's: bound through one agent, a bare add of another takes it, and a host
/// from before the binding is bound as an older funes bound its agents, unless they disagree.
#[test]
fn the_memory_bound_through_one_agent_is_the_hosts() {
    let tmp = tempfile::tempdir().unwrap();
    let home = tmp.path().join("home");
    let funes_home = tmp.path().join("funes");
    let log = tmp.path().join("setup.log");
    bundle(&home.join("integrations/clyde"), "clyde", CONTRACT_VERSION, "");
    bundle(&home.join("integrations/dotty"), "dotty", CONTRACT_VERSION, "");
    let memory = tmp.path().join("team-memory");
    let memory = memory.to_str().unwrap();
    let bound = funes_home.join("bound");

    let out = funes_at_a_terminal(&home, &funes_home, &log, &["add", "clyde", memory]);
    let said = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "{said}");
    assert!(said.contains(&format!("bound this host to {memory}.")), "{said}");
    assert_eq!(fs::read_to_string(&bound).unwrap().trim(), memory);

    // A bare add of a second agent installs it on the host's memory.
    fs::remove_file(&log).unwrap();
    let out = funes_at_a_terminal(&home, &funes_home, &log, &["add", "dotty"]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stdout));
    assert!(
        fs::read_to_string(&log)
            .unwrap()
            .starts_with(&format!("add {memory}\n")),
        "{}",
        fs::read_to_string(&log).unwrap()
    );

    // Naming the memory the host is bound to adds as a bare add does: the other agent's setup does
    // not run.
    fs::remove_file(&log).unwrap();
    let out = funes_at_a_terminal(&home, &funes_home, &log, &["add", "clyde", memory]);
    let said = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "{said}");
    assert!(!said.contains("bound this host"), "{said}");
    let ran = fs::read_to_string(&log).unwrap();
    assert!(
        ran.matches(&format!("add {memory}\n")).count() == 1 && ran.contains("FUNES_AGENT_ID=clyde\n"),
        "{ran}"
    );

    // A host from before the binding: the memory an older funes bound an agent to becomes the
    // host's on the next bare add, every agent following, the one that older funes left local
    // included, and the notes beside the agents go. A note saying `local`, which funes never
    // wrote, is no binding and no disagreement.
    fs::remove_file(&bound).unwrap();
    let older = |id: &str, memory: &str| {
        let note = home.join(format!(".funes/agents/{id}.memory"));
        fs::write(&note, format!("{memory}\n")).unwrap();
        fs::set_permissions(&note, fs::Permissions::from_mode(0o644)).unwrap();
    };
    older("clyde", memory);
    older("dotty", "local");
    fs::remove_file(&log).unwrap();
    let out = funes_at_a_terminal(&home, &funes_home, &log, &["add", "clyde"]);
    let said = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "{said}");
    assert!(
        said.contains(&format!(
            "an older funes bound clyde to {memory}; binding this host to it."
        )) && said.contains(&format!("bound this host to {memory}: dotty follow.")),
        "{said}"
    );
    assert_eq!(fs::read_to_string(&bound).unwrap().trim(), memory);
    assert_eq!(
        fs::read_to_string(&log)
            .unwrap()
            .matches(&format!("add {memory}\n"))
            .count(),
        2,
        "dotty followed, and clyde installed on the memory: {}",
        fs::read_to_string(&log).unwrap()
    );
    assert!(!home.join(".funes/agents/clyde.memory").exists());
    assert!(!home.join(".funes/agents/dotty.memory").exists());

    // Agents bound to different memories leave such a host nothing to take.
    fs::remove_file(&bound).unwrap();
    older("clyde", memory);
    older("dotty", "acme/other");
    let out = funes_at_a_terminal(&home, &funes_home, &log, &["add", "clyde"]);
    let said = format!("{}{}", String::from_utf8_lossy(&out.stdout), stderr(&out));
    assert!(!out.status.success(), "{said}");
    assert!(
        said.contains(&format!(
            "clyde is bound to {memory}, dotty to acme/other; this host reads local until `funes bind <memory>` binds it to one"
        )),
        "{said}"
    );
    assert!(!bound.exists());
}

/// `funes bind` binds the host, every installed agent's setup follows, and `local` unbinds them the
/// same way.
#[test]
fn bind_makes_every_installed_agent_follow() {
    let tmp = tempfile::tempdir().unwrap();
    let home = tmp.path().join("home");
    let funes_home = tmp.path().join("funes");
    let log = tmp.path().join("setup.log");
    bundle(&home.join("integrations/clyde"), "clyde", CONTRACT_VERSION, "");
    bundle(&home.join("integrations/dotty"), "dotty", CONTRACT_VERSION, "");
    let memory = tmp.path().join("team-memory");
    let memory = memory.to_str().unwrap();
    let bound = funes_home.join("bound");
    for id in ["clyde", "dotty"] {
        let out = funes_at_a_terminal(&home, &funes_home, &log, &["add", id]);
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stdout));
    }
    assert!(!bound.exists(), "a bare add on a local host binds nothing");

    fs::remove_file(&log).unwrap();
    let out = funes_at_a_terminal(&home, &funes_home, &log, &["bind", memory]);
    let said = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "{said}");
    assert!(
        said.contains(&format!("bound this host to {memory}: clyde, dotty follow.")),
        "{said}"
    );
    assert_eq!(fs::read_to_string(&bound).unwrap().trim(), memory);
    assert_eq!(
        fs::read_to_string(&log)
            .unwrap()
            .matches(&format!("add {memory}\n"))
            .count(),
        2,
        "each agent's setup ran on the memory: {}",
        fs::read_to_string(&log).unwrap()
    );

    // Bound to it already, the host is left as it is.
    fs::remove_file(&log).unwrap();
    let out = funes(&home, &funes_home, &log, &["bind", memory]);
    support::assert_success(&out);
    assert!(out.stdout.is_empty(), "{}", String::from_utf8_lossy(&out.stdout));
    assert!(!log.exists(), "no setup ran");

    let out = funes_at_a_terminal(&home, &funes_home, &log, &["bind", "local"]);
    let said = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "{said}");
    assert!(said.contains("this host is local: clyde, dotty follow."), "{said}");
    assert!(!bound.exists());
    assert_eq!(fs::read_to_string(&log).unwrap().matches("add\n").count(), 2);
}

/// `funes bind local` unbinds a host bound to the path of its own local memory.
#[test]
fn bind_local_unbinds_a_host_bound_to_the_local_memory_path() {
    let tmp = tempfile::tempdir().unwrap();
    let home = tmp.path().join("home");
    let funes_home = tmp.path().join("funes");
    let log = tmp.path().join("setup.log");
    fs::create_dir_all(&home).unwrap();
    let memory = funes_home.join("memory");
    let bound = funes_home.join("bound");

    support::assert_success(&funes(&home, &funes_home, &log, &["bind", memory.to_str().unwrap()]));
    assert!(bound.exists());

    let out = funes(&home, &funes_home, &log, &["bind", "local"]);
    support::assert_success(&out);
    let said = String::from_utf8_lossy(&out.stdout);
    assert!(said.contains("this host is local."), "{said}");
    assert!(!bound.exists());
}

/// `funes bind` records only a memory it could check: a bare word, a memory the Hub refuses to show,
/// and one it can't reach while the host is bound to another leave the host as it was.
#[test]
fn bind_refuses_a_memory_it_cannot_check() {
    let tmp = tempfile::tempdir().unwrap();
    let home = tmp.path().join("home");
    let funes_home = tmp.path().join("funes");
    let log = tmp.path().join("setup.log");
    fs::create_dir_all(&home).unwrap();
    let bound = funes_home.join("bound");

    let out = funes(&home, &funes_home, &log, &["bind", "codex"]);
    assert!(
        !out.status.success() && stderr(&out).contains("\"codex\" is not a memory"),
        "{}",
        stderr(&out)
    );
    assert!(!bound.exists());

    let hub = format!("HF_ENDPOINT={}", hub_refusing("401 Unauthorized"));
    let out = run(
        &["env", &hub, env!("CARGO_BIN_EXE_funes"), "bind", "acme/memory"],
        &home,
        &funes_home,
        &log,
    );
    assert!(
        !out.status.success() && stderr(&out).contains("not authorized to read hf://datasets/acme/memory"),
        "{}",
        stderr(&out)
    );
    assert!(!bound.exists());

    let memory = tmp.path().join("team-memory");
    let memory = memory.to_str().unwrap();
    support::assert_success(&funes(&home, &funes_home, &log, &["bind", memory]));
    let out = funes_offline_at_a_terminal(&home, &funes_home, &log, &["bind", "acme/memory"]);
    let transcript = String::from_utf8_lossy(&out.stdout);
    assert!(
        !out.status.success() && transcript.contains("is unreachable right now"),
        "{transcript}"
    );
    assert_eq!(fs::read_to_string(&bound).unwrap().trim(), memory);
}

/// The memory a first add offers on the Hub is checked as `funes bind` checks one: refused, it
/// stops the add before anything is installed or bound.
#[test]
fn a_refused_hub_memory_stops_the_add_that_offered_it() {
    let tmp = tempfile::tempdir().unwrap();
    let home = tmp.path().join("home");
    let funes_home = tmp.path().join("funes");
    let log = tmp.path().join("setup.log");
    bundle(&home.join("integrations/clyde"), "clyde", CONTRACT_VERSION, "");
    let script = home.join("answers.exp");
    fs::write(&script, ANSWER_YES_TO_THE_HUB).unwrap();
    let script = script.to_str().unwrap();
    let hub = format!("HF_ENDPOINT={}", hub_refusing("403 Forbidden"));

    let argv = [
        "expect",
        "-f",
        script,
        "--",
        "env",
        "-u",
        "HF_HUB_DISABLE_IMPLICIT_TOKEN",
        "HF_TOKEN=hf_test",
        &hub,
        env!("CARGO_BIN_EXE_funes"),
        "add",
        "clyde",
    ];
    let out = run(&argv, &home, &funes_home, &log);
    let transcript = String::from_utf8_lossy(&out.stdout);
    assert!(
        !out.status.success() && transcript.contains("not authorized to read hf://datasets/tester/funes-memory"),
        "{transcript}"
    );
    assert!(!log.exists(), "setup ran");
    assert!(!funes_home.join("bound").exists());
}

/// A Hub that takes any token for `tester`'s and answers every other request with `refusal`.
fn hub_refusing(refusal: &'static str) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    std::thread::spawn(move || {
        for mut stream in listener.incoming().flatten() {
            let mut request = [0; 8192];
            let read = stream.read(&mut request).unwrap_or(0);
            let response = if request[..read].starts_with(b"GET /api/whoami-v2 ") {
                let body = r#"{"name":"tester"}"#;
                format!(
                    "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                    body.len()
                )
            } else {
                format!("HTTP/1.1 {refusal}\r\ncontent-length: 0\r\nconnection: close\r\n\r\n")
            };
            let _ = stream.write_all(response.as_bytes());
        }
    });
    format!("http://{address}")
}

/// `funes bind local` forgets what an older funes noted beside the agents, even beside one whose
/// setup fails to follow: a note left would bind the host back on the next bare add or update.
#[test]
fn bind_local_forgets_the_older_notes_whatever_the_setups_do() {
    let tmp = tempfile::tempdir().unwrap();
    let home = tmp.path().join("home");
    let funes_home = tmp.path().join("funes");
    let log = tmp.path().join("setup.log");
    let source = bundle(&home.join("integrations/clyde"), "clyde", CONTRACT_VERSION, "");
    let mut setup = fs::read_to_string(source.join("setup")).unwrap();
    setup.push_str("[ \"$1\" != add ] || exit 7\n");
    fs::write(source.join("setup"), setup).unwrap();
    let out = funes_at_a_terminal(&home, &funes_home, &log, &["add", "clyde"]);
    assert!(!out.status.success(), "{}", String::from_utf8_lossy(&out.stdout));
    let note = home.join(".funes/agents/clyde.memory");
    fs::write(&note, "acme/memory\n").unwrap();

    let out = funes(&home, &funes_home, &log, &["bind", "local"]);
    let err = stderr(&out);
    assert!(
        !out.status.success() && err.contains("clyde did not follow") && err.contains("run `funes add clyde`"),
        "{err}"
    );
    assert!(!note.exists());
}

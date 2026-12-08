//! `funes export`: write a memory's sessions as ATIF v1.7 trajectory files.

pub mod atif;

use super::recall::{self, DayRange, Session};
use super::target::Target;
use crate::chunk::Chunk;
use crate::memory::dataset;
use anyhow::{bail, Context, Result};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write as _;
use std::io::Write as _;
use std::path::Path;
use tempfile::NamedTempFile;

/// Sessions fetched per Lance scan so filter strings and per-batch RAM stay bounded.
const BATCH_SESSIONS: usize = 64;

/// Filters selecting which sessions of a memory `funes export` writes.
#[derive(Default)]
pub struct ExportFilter {
    pub harness: Option<String>,
    pub repo: Option<String>,
    pub since: Option<String>,
    pub until: Option<String>,
    pub sessions: Vec<String>,
}

impl ExportFilter {
    fn check(&self) -> Result<()> {
        if let Some(repo) = &self.repo {
            recall::parse_repo(repo)?;
        }
        self.days().check()
    }

    fn days(&self) -> DayRange<'_> {
        DayRange {
            since: self.since.as_deref(),
            until: self.until.as_deref(),
        }
    }

    fn keeps(&self, session: &Session, harnesses: &[String], named: &HashSet<&str>) -> bool {
        if !named.is_empty() && !named.contains(session.session_id.as_str()) {
            return false;
        }
        if !harnesses.is_empty() && !harnesses.iter().any(|h| h == &session.harness) {
            return false;
        }
        if let Some(repo) = &self.repo {
            if !session.repo.split_whitespace().any(|r| r == repo) {
                return false;
            }
        }
        self.days().holds(&session.ts)
    }
}

/// Export the matching sessions of `target` as `<dir>/<session_id>.json` ATIF v1.7 files and
/// return the summary line.
pub async fn run(dir: &Path, target: impl Into<Target>, filter: ExportFilter) -> Result<String> {
    filter.check()?;
    let target = target.into();
    let label = target.memory().label();
    let mut pools = target.strict_session_pools().await?;

    let mut seen = HashSet::new();
    let mut all: Vec<(usize, Session)> = Vec::new();
    for (i, pool) in pools.iter_mut().enumerate() {
        let sessions = std::mem::take(&mut pool.sessions);
        all.extend(
            sessions
                .into_iter()
                .filter(|s| seen.insert(s.session_id.clone()))
                .map(|s| (i, s)),
        );
    }
    if !filter.sessions.is_empty() {
        let mut missing = Vec::new();
        let mut checked = HashSet::new();
        for s in &filter.sessions {
            if checked.insert(s.as_str()) && !seen.contains(s.as_str()) {
                missing.push(s.as_str());
            }
        }
        if !missing.is_empty() {
            bail!("no session {} in {label}", missing.join(", "));
        }
    }

    all.sort_by(|(_, a), (_, b)| (&a.ts, &a.session_id).cmp(&(&b.ts, &b.session_id)));
    let harnesses = filter
        .harness
        .clone()
        .map(recall::harness_spellings)
        .unwrap_or_default();
    let named: HashSet<&str> = filter.sessions.iter().map(String::as_str).collect();
    let matched: Vec<(usize, Session)> = all
        .into_iter()
        .filter(|(_, s)| filter.keeps(s, &harnesses, &named))
        .collect();

    std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;

    let mut written = 0usize;
    let mut skipped: BTreeMap<atif::SkipReason, usize> = BTreeMap::new();
    let mut orphan_results = 0usize;

    for (pool_idx, pool) in pools.iter().enumerate() {
        let ids: Vec<&str> = matched
            .iter()
            .filter(|(idx, _)| *idx == pool_idx)
            .map(|(_, s)| s.session_id.as_str())
            .collect();
        for batch_ids in ids.chunks(BATCH_SESSIONS) {
            let clause = dataset::in_list("session_id", batch_ids.iter().copied());
            let chunks = dataset::scan_chunks(&pool.ds, Some(&clause)).await?;
            let mut by_session: HashMap<String, Vec<Chunk>> = HashMap::new();
            for chunk in chunks {
                by_session.entry(chunk.session_id.clone()).or_default().push(chunk);
            }
            for &session_id in batch_ids {
                let session_chunks = by_session.remove(session_id).unwrap_or_default();
                let (harness, turns) = atif::turns_from_chunks(&session_chunks);
                let source_ref = format!("{}:{session_id}", pool.source);
                match atif::build_trajectory(session_id, &harness, source_ref, &turns) {
                    atif::Outcome::Exported(trajectory) => {
                        orphan_results += trajectory.extra.orphan_results;
                        let dest = dir.join(filename(session_id));
                        write_trajectory(dir, &dest, &trajectory)?;
                        written += 1;
                    }
                    atif::Outcome::Skipped(reason) => {
                        *skipped.entry(reason).or_insert(0) += 1;
                    }
                }
            }
        }
    }

    Ok(summary(dir, written, &skipped, orphan_results))
}

fn write_trajectory(dir: &Path, dest: &Path, trajectory: &atif::Trajectory) -> Result<()> {
    let mut staged =
        NamedTempFile::new_in(dir).with_context(|| format!("creating temporary file in {}", dir.display()))?;
    serde_json::to_writer_pretty(&mut staged, trajectory).with_context(|| format!("serializing {}", dest.display()))?;
    staged
        .write_all(b"\n")
        .with_context(|| format!("writing {}", dest.display()))?;
    staged.flush().with_context(|| format!("flushing {}", dest.display()))?;
    staged
        .persist(dest)
        .map_err(|e| e.error)
        .with_context(|| format!("writing {}", dest.display()))?;
    Ok(())
}

/// File name `<encoded_session_id>.json`, percent-encoding `%` and the characters Windows refuses
/// in file names so two session ids can never collide.
pub(crate) fn filename(session_id: &str) -> String {
    let mut stem = String::with_capacity(session_id.len());
    let mut utf8 = [0u8; 4];
    for ch in session_id.chars() {
        if ch.is_control() || matches!(ch, '%' | '<' | '>' | ':' | '"' | '/' | '\\' | '|' | '?' | '*') {
            for &b in ch.encode_utf8(&mut utf8).as_bytes() {
                let _ = write!(stem, "%{b:02X}");
            }
        } else {
            stem.push(ch);
        }
    }
    if is_windows_device(&stem) {
        stem = format!("%{:02X}{}", stem.as_bytes()[0], &stem[1..]);
    }
    format!("{stem}.json")
}

fn is_windows_device(stem: &str) -> bool {
    matches!(
        stem.to_ascii_uppercase().as_str(),
        "CON"
            | "PRN"
            | "AUX"
            | "NUL"
            | "COM0"
            | "COM1"
            | "COM2"
            | "COM3"
            | "COM4"
            | "COM5"
            | "COM6"
            | "COM7"
            | "COM8"
            | "COM9"
            | "LPT0"
            | "LPT1"
            | "LPT2"
            | "LPT3"
            | "LPT4"
            | "LPT5"
            | "LPT6"
            | "LPT7"
            | "LPT8"
            | "LPT9"
    )
}

fn summary(dir: &Path, written: usize, skipped: &BTreeMap<atif::SkipReason, usize>, orphan_results: usize) -> String {
    let mut out = format!("exported {written} session(s) to {}", dir.display());
    let total_skipped: usize = skipped.values().sum();
    if total_skipped > 0 {
        let reasons: Vec<String> = skipped
            .iter()
            .map(|(reason, count)| {
                if skipped.len() == 1 {
                    reason.label().to_string()
                } else {
                    format!("{count} {}", reason.label())
                }
            })
            .collect();
        let _ = write!(out, ", skipped {total_skipped} ({})", reasons.join(", "));
    }
    if orphan_results > 0 {
        let _ = write!(out, ", {orphan_results} tool result(s) without a matching call");
    }
    out.push('\n');
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use atif::SkipReason;

    #[test]
    fn filename_percent_encodes_windows_forbidden_chars_without_collisions() {
        assert_eq!(
            filename("04c4a3af-33e8-4b4a-9544-e2ad667e3dd1"),
            "04c4a3af-33e8-4b4a-9544-e2ad667e3dd1.json"
        );
        assert_eq!(
            filename("gh/huggingface/transformers#31234"),
            "gh%2Fhuggingface%2Ftransformers#31234.json"
        );
        assert_ne!(filename("a/b"), filename("a%2Fb"));
        assert_eq!(filename("a%2Fb"), "a%252Fb.json");
        assert_eq!(filename("NUL"), "%4EUL.json");
        assert_ne!(filename("NUL"), filename("%4EUL"));
    }

    #[test]
    fn summary_lists_skips_and_orphan_results_only_when_present() {
        let dir = Path::new("out");
        assert_eq!(
            summary(dir, 3, &BTreeMap::new(), 0),
            format!("exported 3 session(s) to {}\n", dir.display())
        );

        let one = BTreeMap::from([(SkipReason::UnsupportedRole, 2)]);
        assert_eq!(
            summary(dir, 3, &one, 1),
            format!(
                "exported 3 session(s) to {}, skipped 2 (unsupported role), 1 tool result(s) without a matching call\n",
                dir.display()
            )
        );

        let both = BTreeMap::from([(SkipReason::UnsupportedRole, 2), (SkipReason::NoSteps, 1)]);
        assert_eq!(
            summary(dir, 0, &both, 0),
            format!(
                "exported 0 session(s) to {}, skipped 3 (2 unsupported role, 1 no steps)\n",
                dir.display()
            )
        );
    }
}

//! `funes reindex`: rebuild the local memory from every session the installed integrations give
//! back. The user starts it, after an integration began writing what it did not before.
//!
//! funes asks each integration for all its sessions ([`registry::Integration::sessions`]) and builds
//! a new memory beside the old one: each session given back comes from its turns files alone, every
//! other session is copied as stored. A session whose stored rows all come back as stored keeps
//! them, stamps and vectors included, and the rows it gained are added as indexing adds them, for
//! the usual runs to embed. Every row of any other session given back takes the run's stamp and the
//! vector of the row the old memory holds under its id with the same text, and the reindex embeds
//! the rest of the session. The new memory replaces the old one once its indexes are built, the
//! old one is deleted, and a spool file already waiting when the run began is dropped once its
//! session is given back.

use std::collections::{HashMap, HashSet};
use std::io::IsTerminal;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use lance::Dataset;

use super::index;
use crate::agents::registry;
use crate::chunk::Chunk;
use crate::home;
use crate::inference::EmbeddingModel;
use crate::memory::dataset;
use crate::memory::Memory;
use crate::traces::{funes_jsonl, jsonl, repo, source, spool};

/// Rows a rebuild holds before it appends them, one fragment each, merged by the compaction that
/// ends the run.
const WRITE_ROWS: usize = 20_000;

/// What a reindex did, for its summary.
#[derive(Default)]
struct Tally {
    /// Sessions rebuilt from the turns files given back.
    rebuilt: usize,
    /// Sessions copied as stored: no turns file gave them back.
    kept: usize,
    /// Rows the new memory holds.
    rows: usize,
    /// Rows that kept the vector the old memory held for their text.
    reused: usize,
    /// Turns of the sessions given back that no turns file holds any more, or holds with nothing to
    /// index: the new memory drops them.
    dropped: usize,
    /// Turns files funes could not read: their sessions stay as stored.
    rejected: usize,
}

/// Rebuild the local memory from every session the installed integrations give back, and delete the
/// memory as it was.
pub async fn run() -> Result<()> {
    let _lock = index::acquire_lock(std::io::stdin().is_terminal()).await?;
    let Some(old) = Memory::local().dataset().await? else {
        bail!("there is no local memory to reindex: `funes index` builds one");
    };
    let model = dataset::embedding_model(&old)?;
    let root = registry::default_root()?;
    let ids = registry::registered_ids(&root);
    if ids.is_empty() {
        bail!("no integration is installed to give its sessions back: `funes add <agent>` installs one");
    }
    // Every refusal before any setup runs.
    let integrations = ids
        .iter()
        .map(|id| super::add::open_installed(&root, id))
        .collect::<Result<Vec<_>>>()?;

    let work = Work(home::dir().join("reindex"));
    // What a run killed before its end left.
    remove_dir(&work.0)?;
    let given = work.0.join("sessions");
    // Read before any integration answers, so what it gives back is newer than these files.
    let waiting = waiting_spool_files(&ids);
    let mut failed: Vec<&str> = Vec::new();
    for (id, integration) in ids.iter().zip(&integrations) {
        let dir = given.join(id);
        std::fs::create_dir_all(&dir).with_context(|| format!("creating {}", dir.display()))?;
        eprintln!("{id}: writing its sessions…");
        if let Err(e) = integration.sessions(&dir) {
            // What a failed run wrote may be part of what the agent holds.
            remove_dir(&dir)?;
            eprintln!("{id}: {e:#}: its sessions stay as stored");
            failed.push(id);
        }
    }
    let files: Vec<PathBuf> = jsonl::iter_jsonl_files(&given)
        .into_iter()
        .filter(|f| funes_jsonl::is_turns_file(f))
        .collect();
    if files.is_empty() {
        bail!("no integration gave a session back: the memory stays as it was");
    }

    let Rebuilt {
        mut memory,
        tally,
        given_back,
        changed,
    } = rebuild(&old, model, files, &dataset::table_uri(&work.0)).await?;
    let (embedded, owed) = index::finish_memory(&mut memory, |session| changed.contains(session)).await?;
    drop((old, memory));
    let before = swap(&work.0)?;
    if let Err(e) = remove_dir(&before) {
        eprintln!("the memory as it was is left, for you to delete before the next reindex: {e:#}");
    }
    let superseded: Vec<(String, String)> = waiting
        .into_iter()
        .filter(|file| !file.sessions.is_empty() && file.sessions.is_subset(&given_back))
        .map(|file| (file.key, file.sig))
        .collect();
    let drained = index::drain_spool_files(&superseded);

    if owed > 0 {
        eprintln!("{owed} chunk(s) wait to be embedded: per-turn indexing (or `funes index`) embeds them");
    }
    if drained > 0 {
        eprintln!("removed {drained} spool file(s) older than the sessions given back");
    }
    let unless_zero = |name: &str, n: usize| if n == 0 { String::new() } else { format!(" {name}={n}") };
    println!(
        "reindexed sessions={} kept={} chunks={} reused={} embedded={embedded}{}{}",
        tally.rebuilt,
        tally.kept,
        tally.rows,
        tally.reused,
        unless_zero("dropped", tally.dropped),
        unless_zero("rejected", tally.rejected),
    );
    if !failed.is_empty() {
        bail!(
            "the sessions of {} were not given back and stay as stored: `funes update` brings each \
             integration to its newest release",
            failed.join(", ")
        );
    }
    if tally.rejected > 0 {
        bail!(
            "{} turns file(s) rejected: their sessions stay as stored",
            tally.rejected
        );
    }
    Ok(())
}

/// The memory a rebuild built, and what it found the turns files give back.
struct Rebuilt {
    memory: Dataset,
    tally: Tally,
    /// The sessions given back.
    given_back: HashSet<String>,
    /// The sessions given back that did not come back as stored.
    changed: HashSet<String>,
}

/// Build at `uri` the memory a reindex leaves: each session the turns `files` hold, from those
/// files, and every other session of `old` as stored.
async fn rebuild(old: &Dataset, model: EmbeddingModel, files: Vec<PathBuf>, uri: &str) -> Result<Rebuilt> {
    let mut tally = Tally::default();
    let stamp = dataset::indexed_now();
    // The old memory's first row of each id, and the rows of each turn of each session.
    let mut row_of: HashMap<String, u64> = HashMap::new();
    let mut stored_turns: HashMap<String, HashMap<String, StoredTurn>> = HashMap::new();
    let mut columns = vec!["id", "session_id", "turn_uuid"];
    if dataset::has_column(old, "repo") {
        columns.push("repo");
    }
    for batch in dataset::scan_rows_with_ids(old, &columns, None).await? {
        let (ids, sessions) = (dataset::strs(&batch, "id"), dataset::strs(&batch, "session_id"));
        let (turns, repos) = (dataset::strs(&batch, "turn_uuid"), dataset::strs(&batch, "repo"));
        let row_ids = dataset::row_ids(&batch)?;
        for i in 0..batch.num_rows() {
            row_of.entry(ids.get(i).to_string()).or_insert(row_ids.get(i));
            let turn = stored_turns
                .entry(sessions.get(i).to_string())
                .or_default()
                .entry(turns.get(i).to_string())
                .or_default();
            turn.rows.push(row_ids.get(i));
            if turn.repo.is_empty() {
                turn.repo = repos.get(i).to_string();
            }
        }
    }

    let mut new = dataset::create_empty(uri, model).await?;
    let mut pending = Pending::default();
    let mut given_back: HashSet<String> = HashSet::new();
    let mut changed: HashSet<String> = HashSet::new();
    let mut produced: HashSet<String> = HashSet::new();
    let mut produced_turns: HashMap<String, HashSet<String>> = HashMap::new();
    let mut repo_cache: HashMap<String, String> = HashMap::new();
    eprintln!("rebuilding the memory from {} turns files…", files.len());
    for file in files {
        let mut turns = match funes_jsonl::read_turns(&file) {
            Ok(turns) => turns,
            Err(e) => {
                eprintln!("rejected: {e:#}");
                tally.rejected += 1;
                continue;
            }
        };
        index::elide_turns(&mut turns);
        let chunks = index::chunks_with_repos(&turns, true, |cwd| {
            repo_cache
                .entry(cwd.to_string())
                .or_insert_with(|| repo::of_cwd(cwd))
                .clone()
        });
        given_back.extend(turns.iter().map(|t| t.session_id.clone()));
        // A block is taken whole from its first occurrence, as `funes index` takes it.
        let mut new_block = false;
        let mut chunks: Vec<Chunk> = chunks
            .into_iter()
            .filter(|c| {
                if c.split_idx == 0 {
                    new_block = !produced.contains(&c.id);
                }
                if new_block {
                    produced.insert(c.id.clone());
                }
                new_block
            })
            .collect();
        for c in &mut chunks {
            produced_turns
                .entry(c.session_id.clone())
                .or_default()
                .insert(c.turn_uuid.clone());
            if c.repo.is_empty() {
                // A checkout gone since keeps the repo it resolved to then.
                if let Some(turn) = stored_turns.get(&c.session_id).and_then(|t| t.get(&c.turn_uuid)) {
                    c.repo = turn.repo.clone();
                }
            }
        }
        let matched: Vec<u64> = chunks.iter().filter_map(|c| row_of.get(&c.id).copied()).collect();
        let mut before = stored_rows(old, &matched).await?;
        let as_stored = sessions_as_stored(&chunks, &before, &stored_turns);
        changed.extend(
            chunks
                .iter()
                .filter(|c| !as_stored.contains(&c.session_id))
                .map(|c| c.session_id.clone()),
        );
        for mut chunk in chunks {
            let (chunk, vector) = match before.remove(&chunk.id) {
                Some(stored) if as_stored.contains(&chunk.session_id) => (stored.chunk, stored.vector),
                stored => {
                    chunk.indexed_at = Some(stamp.clone());
                    let vector = stored.and_then(|s| (s.chunk.text == chunk.text).then_some(s.vector).flatten());
                    (chunk, vector)
                }
            };
            tally.reused += usize::from(vector.is_some());
            pending.push(chunk, vector);
        }
        if pending.len() >= WRITE_ROWS {
            tally.rows += pending.write(&mut new, model).await?;
        }
    }
    if given_back.is_empty() {
        bail!("no session given back could be read: the memory stays as it was");
    }
    tally.rows += pending.write(&mut new, model).await?;

    // Kept as stored: a session no turns file gives back.
    let mut kept: Vec<u64> = Vec::new();
    for (session, turns) in &stored_turns {
        if given_back.contains(session) {
            let produced = produced_turns.get(session);
            tally.dropped += turns
                .keys()
                .filter(|uuid| !produced.is_some_and(|produced| produced.contains(*uuid)))
                .count();
        } else {
            tally.kept += 1;
            kept.extend(turns.values().flat_map(|turn| &turn.rows));
        }
    }
    tally.rebuilt = produced_turns.len();
    // In storage order, so each take reads neighbouring rows.
    kept.sort_unstable();
    let schema = dataset::schema(model);
    for rows in kept.chunks(WRITE_ROWS) {
        let stored = dataset::take_rows(old, rows, &[]).await?;
        for batch in dataset::restamped(&schema, vec![stored])? {
            tally.rows += batch.num_rows();
            dataset::append(&mut new, batch).await?;
        }
    }
    Ok(Rebuilt {
        memory: new,
        tally,
        given_back,
        changed,
    })
}

/// A turn of the old memory: its rows, and the repo it was stored with.
#[derive(Default)]
struct StoredTurn {
    rows: Vec<u64>,
    repo: String,
}

/// What a rebuilt row may take from the row the old memory holds under its id.
struct Stored {
    chunk: Chunk,
    vector: Option<Vec<f32>>,
}

/// The rows of `old` at `row_ids`, by id.
async fn stored_rows(old: &Dataset, row_ids: &[u64]) -> Result<HashMap<String, Stored>> {
    if row_ids.is_empty() {
        return Ok(HashMap::new());
    }
    let batch = dataset::take_rows(old, row_ids, &[]).await?;
    let vectors = dataset::vectors(&batch, "vector");
    Ok(dataset::chunks(std::slice::from_ref(&batch))
        .into_iter()
        .enumerate()
        .map(|(i, chunk)| {
            let vector = vectors.get(i);
            (chunk.id.clone(), Stored { chunk, vector })
        })
        .collect())
}

/// The sessions of `rebuilt` that keep every row the old memory holds of them (`stored`, read as
/// `before`): each one comes back unchanged, and any row added is of a turn the old memory does not
/// hold. A session that only gained turns is one of them.
fn sessions_as_stored(
    rebuilt: &[Chunk],
    before: &HashMap<String, Stored>,
    stored: &HashMap<String, HashMap<String, StoredTurn>>,
) -> HashSet<String> {
    // Per session, the rows rebuilt unchanged, and whether a stored turn gained a row: a new piece of
    // a stored block goes up only with the rest of its block, which the secret gate reads whole.
    let mut counts: HashMap<&str, (usize, bool)> = HashMap::new();
    for c in rebuilt {
        let (same, turn_grew) = counts.entry(&c.session_id).or_default();
        match before.get(&c.id) {
            Some(s) => *same += usize::from(unchanged(c, &s.chunk)),
            None => {
                *turn_grew |= stored
                    .get(&c.session_id)
                    .is_some_and(|turns| turns.contains_key(&c.turn_uuid))
            }
        }
    }
    counts
        .into_iter()
        .filter(|(session, (same, turn_grew))| {
            let expected: usize = stored
                .get(*session)
                .map_or(0, |turns| turns.values().map(|turn| turn.rows.len()).sum());
            !turn_grew && expected == *same
        })
        .map(|(session, _)| session.to_string())
        .collect()
}

/// Whether `rebuilt` holds what `stored` does, apart from when indexing wrote it and from which
/// turns file: a rebuild reads every session from a file of its own.
fn unchanged(rebuilt: &Chunk, stored: &Chunk) -> bool {
    *rebuilt
        == Chunk {
            source_path: rebuilt.source_path.clone(),
            indexed_at: rebuilt.indexed_at.clone(),
            ..stored.clone()
        }
}

/// Rebuilt rows waiting to be appended: those with a vector apart from those still owing one.
#[derive(Default)]
struct Pending {
    embedded: Vec<Chunk>,
    vectors: Vec<Vec<f32>>,
    unembedded: Vec<Chunk>,
}

impl Pending {
    fn push(&mut self, chunk: Chunk, vector: Option<Vec<f32>>) {
        match vector {
            Some(vector) => {
                self.embedded.push(chunk);
                self.vectors.push(vector);
            }
            None => self.unembedded.push(chunk),
        }
    }

    fn len(&self) -> usize {
        self.embedded.len() + self.unembedded.len()
    }

    /// Append the rows to `ds` and empty the queue. Returns the rows appended.
    async fn write(&mut self, ds: &mut Dataset, model: EmbeddingModel) -> Result<usize> {
        let written = self.len();
        if !self.embedded.is_empty() {
            dataset::append(ds, dataset::build_batch(model, &self.embedded, Some(&self.vectors))?).await?;
        }
        if !self.unembedded.is_empty() {
            dataset::append(ds, dataset::build_batch(model, &self.unembedded, None)?).await?;
        }
        *self = Pending::default();
        Ok(written)
    }
}

/// Put the memory rebuilt under `work` in place of the local one, and return where the local one
/// now is.
fn swap(work: &Path) -> Result<PathBuf> {
    let current = PathBuf::from(dataset::table_uri(home::memory_dir()));
    let rebuilt = PathBuf::from(dataset::table_uri(work));
    // Not cleared first: a memory an earlier run left here may be the only copy of it, and the
    // rename refuses to replace it.
    let before = home::memory_dir().join("chunks.before-reindex.lance");
    std::fs::rename(&current, &before)
        .with_context(|| format!("moving {} to {}", current.display(), before.display()))?;
    if let Err(e) = std::fs::rename(&rebuilt, &current) {
        std::fs::rename(&before, &current)
            .with_context(|| format!("putting {} back after a failed swap", current.display()))?;
        return Err(e).with_context(|| format!("moving {} to {}", rebuilt.display(), current.display()));
    }
    Ok(before)
}

/// A turns file waiting in a spool: its key and signature, and the sessions it holds.
struct Waiting {
    key: String,
    sig: String,
    sessions: HashSet<String>,
}

/// The turns files waiting in the spools of the integrations `ids`. Each is signed before it is
/// read, so what drains it drops the bytes read and no later ones.
fn waiting_spool_files(ids: &[String]) -> Vec<Waiting> {
    ids.iter()
        .flat_map(|id| jsonl::iter_jsonl_files(&spool::spool_dir(id)))
        .filter(|file| funes_jsonl::is_turns_file(file) && spool::is_spool(file))
        .filter_map(|file| {
            let sig = source::file_sig(&file)?;
            let turns = funes_jsonl::read_turns(&file).ok()?;
            Some(Waiting {
                key: file.to_str()?.to_string(),
                sig,
                sessions: turns.into_iter().map(|t| t.session_id).collect(),
            })
        })
        .collect()
}

/// Where a reindex gathers the sessions given back and builds the new memory. Removed when the
/// reindex ends, so a failed one leaves the memory as it was and nothing beside it.
struct Work(PathBuf);

impl Drop for Work {
    fn drop(&mut self) {
        let _ = remove_dir(&self.0);
    }
}

/// Remove `dir` and everything in it, if it is there.
fn remove_dir(dir: &Path) -> Result<()> {
    match std::fs::remove_dir_all(dir) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => {
            Err(e).with_context(|| format!("removing {}", dir.display()))
        }
        _ => Ok(()),
    }
}

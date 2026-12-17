//! The remote side of a memory: how its Lance dataset is read from and written to a Hub repo.
//!
//! [`write`] adds or replaces rows in one `create_commit` on the branch, guarded by a
//! `parent_commit` against the head it read, so it is atomic. A write of more files than a commit
//! takes goes in several, each guarded by the one before and the manifests last, so its rows still
//! appear at once. If the head moved first, it reports [`Written::Conflict`] and the caller retries
//! against the new head.
//!
//! [`compact`] folds the unindexed backlog into the FTS/IVF indexes, building any the dataset
//! lacks, compacts the fragments and deletes the old versions, in several commits.
//!
//! Lance, left to write straight to `hf://`, would commit each file on its own: that store is
//! OpenDAL's HuggingFace service, where every `put` is its own git commit.
//!
//! ```text
//!   Lance Dataset → object_store → OpenDAL hf service → HF Hub
//!       put = XET upload + one git commit, per file
//! ```
//!
//! So each op runs through a [`CaptureStore`](super::capture_store::CaptureStore) installed via
//! Lance's [`WrappingObjectStore`] seam: Lance's writes are captured in memory instead of hitting
//! the Hub, and we choose the commits that ship them.
//!
//! # Why this shape
//!
//! **Intercept at the object-store layer.** Every file an append or optimize produces — data
//! fragment, manifest, transaction, index — is written through `object_store`, so it is the one
//! hook that captures the *whole* write set with no knowledge of Lance's on-disk layout. A
//! narrower seam can't do it: a custom `CommitHandler` only governs the final manifest commit and
//! never sees the data fragments, which are written earlier.
//!
//! **Decorate Lance's object store rather than inject our own.** Lance does support dependency injection
//! (`DatasetBuilder::with_object_store`, now deprecated, or an `ObjectStoreProvider`), but both
//! make *us* construct the HF object store — reproducing Lance's OpenDAL-hf setup, XET wiring, and
//! token/revision plumbing, and keeping it in lockstep. [`WrappingObjectStore`] instead hands us
//! the object store Lance already built (`wrap`'s `original`), so we decorate it and never reconstruct
//! anything. It is also the non-deprecated seam.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{anyhow, ensure, Context, Result};
use arrow_array::{RecordBatch, RecordBatchIterator};
use async_trait::async_trait;
use bytes::Bytes;
use hf_hub::progress::{Progress, ProgressEvent, ProgressHandler, UploadEvent};
use hf_hub::repository::{CommitInfo, CommitOperation, RepoTreeEntry};
use hf_hub::{HFError, HFRepository, RepoTypeDataset};
use lance::dataset::builder::DatasetBuilder;
use lance::dataset::transaction::{Operation, Transaction};
use lance::dataset::{CommitBuilder, Dataset, NewColumnTransform, WriteParams};
use lance::Error as LanceError;
use lance_io::object_store::WrappingObjectStore;
use object_store::list::PaginatedListStore;
use object_store::ObjectStore as OSObjectStore;

use super::capture_store::{CaptureStore, Captured};
use super::dataset::{self, IndexBuildEvent};
use super::fetch_store::{FetchStore, FileFetcher};
use crate::hub;
use crate::inference::EmbeddingModel;

/// A staged file's path as the Hub names it: `/` between its components, whatever separates them
/// on the disk it was staged on.
fn repo_path(staged: &Path) -> String {
    staged
        .components()
        .map(|part| part.as_os_str().to_string_lossy())
        .collect::<Vec<_>>()
        .join("/")
}

/// Outcome of a [`write`] commit.
pub(crate) enum Written {
    /// The data was committed; carries the new commit oid, the resulting unindexed-row backlog, and
    /// whether the dataset has a text index at all.
    Committed {
        oid: String,
        unindexed: u64,
        text_indexed: bool,
    },
    /// The branch head moved before our commit; the caller may retry against the new head.
    Conflict,
}

/// Outcome of a [`compact`].
pub(crate) enum Compacted {
    /// Committed, with the last commit oid.
    Committed(String),
    /// The new version landed, with its commit oid, but deleting the old ones failed. The next
    /// compaction deletes them.
    Uncleaned(String, anyhow::Error),
    /// Nothing to optimize or delete.
    AlreadyCompact,
    /// The head moved in a way the compaction can't build on. The caller may retry against the new
    /// head.
    Conflict,
}

/// Append `batches` to the remote Lance dataset at `dataset_uri` (an `hf://…/<table>.lance` URI)
/// and land them in one `create_commit` on branch `rev`, guarded by the current head, or in several
/// when one would take too many files ([`commit_parts`]). With `gone`, merge them by id instead
/// ([`dataset::merge`]). It writes only data and the language counts, and leaves the new rows
/// unindexed (refresh the index separately with [`compact`]). `extra_files` (repo path → bytes,
/// e.g. the dataset card) ride the commit of the manifests; cloned per attempt, so a conflict retry
/// re-attaches them. Returns [`Written::Committed`] with the new commit oid, the resulting
/// unindexed-row backlog (the largest across the dataset's indexes — what `push` thresholds on) and
/// whether a text index exists, or [`Written::Conflict`] if the head moved first — a single
/// attempt against the head it read, so the caller drives the retry.
#[allow(clippy::too_many_arguments)] // internal orchestration, one call site (`push`)
pub(crate) async fn write(
    repo: &HFRepository<RepoTypeDataset>,
    dataset_uri: &str,
    storage_options: HashMap<String, String>,
    rev: &str,
    message: String,
    batches: Vec<RecordBatch>,
    gone: Option<&HashSet<String>>,
    model: EmbeddingModel,
    extra_files: &BTreeMap<String, Bytes>,
) -> Result<Written> {
    let parent = head_oid(repo, rev).await?;
    let (mut ds, wrapper) = open_pinned(dataset_uri, &storage_options, &parent).await?;
    same_model(&ds, model)?;
    write_rows(&mut ds, batches, gone, model).await?;

    let files = captured_files(&wrapper);
    let unindexed = dataset::max_unindexed_rows(&ds).await;
    let text_indexed = dataset::sub_index_counts(&ds).await?.contains_key(dataset::FTS_INDEX);

    let parts = commit_parts(files, extra_files);
    if parts.len() > 1 {
        let files: usize = parts.iter().map(BTreeMap::len).sum();
        eprintln!("committing {files} files in {} parts…", parts.len());
    }
    Ok(match commit_chain(repo, rev, parts, parent, &message).await? {
        Some(oid) => Written::Committed {
            oid,
            unindexed,
            text_indexed,
        },
        None => Written::Conflict,
    })
}

/// The files a write captured from Lance, `lance`, and the `extra` ones, in commits of at most
/// [`MAX_COMMIT_OPS`]: one when they fit, else the data and deletion files first and the manifests,
/// transactions and `extra` together last, so no manifest is committed before the files it names.
fn commit_parts(lance: BTreeMap<String, Bytes>, extra: &BTreeMap<String, Bytes>) -> Vec<BTreeMap<String, Bytes>> {
    let extra = extra.iter().map(|(path, body)| (path.clone(), body.clone()));
    if lance.len() + extra.len() <= MAX_COMMIT_OPS {
        return vec![lance.into_iter().chain(extra).collect()];
    }
    let (mut last, data): (BTreeMap<_, _>, BTreeMap<_, _>) =
        lance.into_iter().partition(|(path, _)| is_version_file(path));
    last.extend(extra);
    let mut parts = Vec::new();
    let mut data = data.into_iter().peekable();
    while data.peek().is_some() {
        parts.push(data.by_ref().take(MAX_COMMIT_OPS).collect());
    }
    parts.push(last);
    parts
}

/// Commit `parts` in order on `rev`, each guarded by the commit before it and the first by
/// `parent`, so no other commit comes between them. The oid of the last, or `None` if the head
/// moved. Every part but the last holds files no manifest names yet ([`commit_parts`]), so a moved
/// head or a failed part discards those that reached the branch. A last part that fails may have
/// gone through anyway: nothing is discarded then.
async fn commit_chain(
    repo: &HFRepository<RepoTypeDataset>,
    rev: &str,
    parts: Vec<BTreeMap<String, Bytes>>,
    mut parent: String,
    message: &str,
) -> Result<Option<String>> {
    let total = parts.len();
    let mut staged: Vec<String> = Vec::new();
    let mut parts = parts.into_iter().enumerate().peekable();
    while let Some((i, part)) = parts.next() {
        let last = parts.peek().is_none();
        if !last {
            staged.extend(part.keys().cloned());
        }
        let message = match total {
            1 => message.to_string(),
            _ => format!("{message} ({}/{total})", i + 1),
        };
        let (ops, _dir) = write_ops(&part)?;
        let failed = match send_commit(repo, ops, Some(parent.clone()), rev, message.clone()).await {
            Ok(info) => match info.commit_oid {
                Some(oid) => {
                    parent = oid;
                    continue;
                }
                None if last => return Ok(Some("?".to_string())),
                None => anyhow!("the Hub did not name the commit it made"),
            },
            Err(e) if head_moved(&e) => {
                discard(repo, rev, staged, &message).await;
                return Ok(None);
            }
            Err(e) if last => return Err(anyhow::Error::new(e).context("data commit failed")),
            Err(e) => anyhow::Error::new(e).context("data commit failed"),
        };
        discard(repo, rev, staged, &message).await;
        return Err(failed);
    }
    Ok(Some(parent))
}

/// Write `batches` into `ds`: appended, or with `gone` merged by id ([`dataset::merge`]). Either
/// way the language counts follow.
async fn write_rows(
    ds: &mut Dataset,
    batches: Vec<RecordBatch>,
    gone: Option<&HashSet<String>>,
    model: EmbeddingModel,
) -> Result<()> {
    let schema = dataset::schema(model);
    let batches = dataset::restamped(&schema, batches)?;
    if let Some(gone) = gone {
        dataset::merge(ds, schema, batches, gone)
            .await
            .context("merging into the remote dataset")?;
        // A merge does not tell which rows it replaced or deleted: count the languages anew.
        let languages = dataset::scan_languages(ds).await?;
        return dataset::stamp_languages(ds, &languages).await;
    }
    // Counts that miss rows stay as they are: recounting them would read the whole remote.
    let rows = dataset::count_rows(ds, None).await? as u64;
    let mut languages = dataset::languages(ds).filter(|languages| languages.rows == rows);
    if let Some(languages) = &mut languages {
        for batch in &batches {
            languages.add(batch);
        }
    }
    dataset::ensure_columns(ds, &schema).await?;
    let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema);
    ds.append(reader, None)
        .await
        .context("appending to the remote dataset")?;
    if let Some(languages) = &languages {
        dataset::stamp_languages(ds, languages).await?;
    }
    Ok(())
}

/// Refuse `model` when it differs from `ds`'s embedding model.
fn same_model(ds: &Dataset, model: EmbeddingModel) -> Result<()> {
    let there = dataset::embedding_model(ds)?;
    ensure!(
        model == there,
        "the remote memory is embedded with {}, and the rows to write with {}: a memory takes one embedding model",
        there.id(),
        model.id()
    );
    Ok(())
}

/// Build the whole dataset locally (data + indexes) and upload it in one `create_commit` — unlike
/// [`write`]/[`compact`], no head to guard against, since the dataset doesn't exist yet. `None` if
/// the build produced no files.
#[allow(clippy::too_many_arguments)] // internal orchestration, one call site (`push`)
pub(crate) async fn first_publish(
    repo: &HFRepository<RepoTypeDataset>,
    prefix: &str,
    batches: Vec<RecordBatch>,
    model: EmbeddingModel,
    rev: &str,
    message: String,
    extra_files: &BTreeMap<String, Bytes>,
    on_event: impl Fn(IndexBuildEvent),
) -> Result<Option<String>> {
    let staging = tempfile::tempdir()?;
    // Empty prefix = dataset at the repo root; joining "" would leave a stray trailing separator.
    let db_dir = if prefix.is_empty() {
        staging.path().to_path_buf()
    } else {
        staging.path().join(prefix)
    };
    std::fs::create_dir_all(&db_dir)?;
    let table_uri = dataset::table_uri(&db_dir);
    let schema = dataset::schema(model);
    let batches = dataset::restamped(&schema, batches)?;
    let mut languages = dataset::Languages::default();
    for batch in &batches {
        languages.add(batch);
    }
    let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema);
    let mut ds = Dataset::write(reader, &table_uri, Some(WriteParams::default()))
        .await
        .context("building the dataset for first publish")?;
    dataset::stamp_languages(&mut ds, &languages).await?;
    dataset::build_indexes(&mut ds, on_event).await?;

    let mut ops = Vec::new();
    for entry in walkdir::WalkDir::new(&db_dir).into_iter().filter_map(|e| e.ok()) {
        if !entry.file_type().is_file() {
            continue;
        }
        let rel = entry.path().strip_prefix(staging.path()).unwrap_or(entry.path());
        ops.push(CommitOperation::add_file(repo_path(rel), entry.path().to_path_buf()));
    }
    if ops.is_empty() {
        return Ok(None);
    }
    let (extra_ops, _extra_dir) = write_ops(extra_files)?;
    ops.extend(extra_ops);

    let info = repo
        .create_commit()
        .operations(ops)
        .commit_message(message)
        .revision(rev.to_string())
        .progress(upload_progress(0))
        .send()
        .await
        .map_err(|e| anyhow::Error::new(e).context("create_commit failed"))?;
    Ok(Some(info.commit_oid.unwrap_or_else(|| "?".to_string())))
}

/// Compact the remote dataset's fragments, refresh its indexes, building any it lacks, and delete
/// its old versions, on branch `rev`. The work can take minutes, so it doesn't hold the head it
/// read: it reserves the fragment ids its compaction takes, uploads the new files, replays its Lance
/// commits onto the head as it is then, and deletes the old files.
///
/// `repo` must not retry HTTP requests: a manifest commit retried after a lost response reports a
/// conflict, and the files of the version it landed would be discarded.
pub(crate) async fn compact(
    repo: &HFRepository<RepoTypeDataset>,
    dataset_uri: &str,
    storage_options: HashMap<String, String>,
    rev: &str,
    message: String,
    on_event: impl Fn(IndexBuildEvent),
) -> Result<Compacted> {
    let head = head_oid(repo, rev).await?;
    let (mut ds, wrapper) = open_pinned(dataset_uri, &storage_options, &head).await?;
    let read = ds.version().version;

    // A push landing meanwhile takes the fragment ids past the reserved ones.
    let compacted = dataset::fragments_to_compact(&ds).await?;
    if compacted > 0 {
        let (reserving, reserved) = open_pinned(dataset_uri, &storage_options, &head).await?;
        let reserve = Operation::ReserveFragments {
            num_fragments: compacted as u32,
        };
        CommitBuilder::new(Arc::new(reserving))
            .execute(Transaction::new(read, reserve, None))
            .await
            .context("reserving the fragment ids")?;
        let (ops, _dir) = write_ops(&captured_files(&reserved))?;
        match send_commit(repo, ops, Some(head), rev, message.clone()).await {
            Ok(_) => {}
            Err(e) if head_moved(&e) => return Ok(Compacted::Conflict),
            Err(e) => return Err(anyhow::Error::new(e).context("reservation commit failed")),
        }
    }

    let txns = refresh(&mut ds, read, on_event).await?;
    let written = rewritten_fragments(&txns);
    ensure!(
        written <= compacted,
        "the compaction wrote {written} fragments for {compacted} reserved ids"
    );
    if txns.is_empty() {
        // Nothing to replay, but a cleanup that failed may have left old versions.
        let oid = clean(repo, dataset_uri, &storage_options, rev, &message).await?;
        return Ok(oid.map_or(Compacted::AlreadyCompact, Compacted::Committed));
    }
    let mut files = captured_files(&wrapper);
    files.retain(|path, _| !is_version_file(path));
    let staged: Vec<String> = files.keys().cloned().collect();
    let (ops, _dir) = write_ops(&files)?;
    if let Err(e) = commit_in_parts(repo, rev, ops, &message).await {
        discard(repo, rev, staged, &message).await;
        return Err(e);
    }

    let oid = match replay(repo, dataset_uri, &storage_options, rev, read, &txns, &message).await {
        Ok(Replayed::Landed(oid)) => oid,
        Ok(Replayed::Refused) => {
            discard(repo, rev, staged, &message).await;
            return Ok(Compacted::Conflict);
        }
        Ok(Replayed::Uncertain(e)) => return Err(e),
        Err(e) => {
            discard(repo, rev, staged, &message).await;
            return Err(e);
        }
    };
    match clean(repo, dataset_uri, &storage_options, rev, &message).await {
        Ok(deleted) => Ok(Compacted::Committed(deleted.unwrap_or(oid))),
        Err(e) => Ok(Compacted::Uncleaned(oid, e)),
    }
}

/// Delete the old versions at the head of `rev`. The oid of the last delete commit, if any.
async fn clean(
    repo: &HFRepository<RepoTypeDataset>,
    dataset_uri: &str,
    storage_options: &HashMap<String, String>,
    rev: &str,
    message: &str,
) -> Result<Option<String>> {
    let head = head_oid(repo, rev).await?;
    let (ds, wrapper) = open_pinned(dataset_uri, storage_options, &head).await?;
    delete_old_versions_keeping_uploads(&ds).await?;
    let deletes = captured_deletes(&wrapper);
    if !deletes.is_empty() {
        eprintln!("deleting {} old files…", deletes.len());
    }
    commit_in_parts(repo, rev, deletes, message).await
}

/// Compact a remote dataset and refresh its indexes, returning the commits made after version
/// `read`. Compacting first keeps the rewritten fragments outside every index.
async fn refresh(ds: &mut Dataset, read: u64, on_event: impl Fn(IndexBuildEvent)) -> Result<Vec<Transaction>> {
    dataset::compact_fragments(ds, &on_event).await?;
    dataset::build_indexes(ds, on_event)
        .await
        .context("refreshing the remote indexes")?;
    transactions_since(ds, read).await
}

/// Delete the old versions and the files only they reference. A file no version references is kept
/// for 7 days, as another host may have uploaded it ahead of its manifest.
async fn delete_old_versions_keeping_uploads(ds: &Dataset) -> Result<()> {
    ds.cleanup_old_versions(chrono::Duration::zero(), Some(false), None)
        .await
        .context("deleting the old versions")?;
    Ok(())
}

/// Open the remote dataset at the commit `sha`, so a session sees one head however long it runs,
/// with a [`CaptureStore`] installed. Reads are whole-file downloads: the Hub can cut short a range
/// covering a whole file.
async fn open_pinned(
    dataset_uri: &str,
    storage_options: &HashMap<String, String>,
    sha: &str,
) -> Result<(Dataset, Arc<CaptureWrapper>)> {
    let (owner, name, _) = hub::parse_hf(dataset_uri)?;
    // A client of its own: reads may retry, commits must not.
    let token = storage_options.get("hf_token").map(String::as_str);
    let repo = Arc::new(hub::client(token, true)?.dataset(owner, name));
    let fetch = Arc::new(FetchWrapper::new(repo, sha.to_string()));
    let mut options = storage_options.clone();
    options.insert("hf_revision".to_string(), sha.to_string());
    let ds = dataset::open_wrapped(dataset_uri, options, fetch).await?;
    let wrapper = Arc::new(CaptureWrapper {
        captured: Captured::default(),
    });
    let ds = ds.with_object_store_wrappers([wrapper.clone() as Arc<dyn WrappingObjectStore>]);
    Ok((ds, wrapper))
}

/// The commits made after version `read`, but for the fragment reservation: the compaction makes
/// its own on the Hub.
async fn transactions_since(ds: &Dataset, read: u64) -> Result<Vec<Transaction>> {
    let mut txns = Vec::new();
    for version in read + 1..=ds.version().version {
        let txn = ds
            .read_transaction_by_version(version)
            .await?
            .context("a version without its transaction")?;
        if !matches!(txn.operation, Operation::ReserveFragments { .. }) {
            txns.push(txn);
        }
    }
    Ok(txns)
}

/// The fragments `txns` write in place of others.
fn rewritten_fragments(txns: &[Transaction]) -> usize {
    txns.iter()
        .map(|txn| match &txn.operation {
            Operation::Rewrite { groups, .. } => groups.iter().map(|group| group.new_fragments.len()).sum(),
            _ => 0,
        })
        .sum()
}

/// A manifest or a transaction: what a replay writes anew.
fn is_version_file(path: &str) -> bool {
    path.contains("/_versions/") || path.contains("/_transactions/")
}

/// How a [`replay`] ended.
enum Replayed {
    /// The manifest commit landed, with its oid.
    Landed(String),
    /// [`replay_onto`] refused, or pushes kept landing past [`MAX_REPLAYS`].
    Refused,
    /// The manifest commit failed, and may have landed anyway.
    Uncertain(anyhow::Error),
}

/// Replays tried while pushes keep landing between a head read and the commit.
const MAX_REPLAYS: usize = 10;

/// Commit `txns` onto the head of `rev` as it is now.
async fn replay(
    repo: &HFRepository<RepoTypeDataset>,
    dataset_uri: &str,
    storage_options: &HashMap<String, String>,
    rev: &str,
    read: u64,
    txns: &[Transaction],
    message: &str,
) -> Result<Replayed> {
    for _ in 0..MAX_REPLAYS {
        let head = head_oid(repo, rev).await?;
        let (ds, wrapper) = open_pinned(dataset_uri, storage_options, &head).await?;
        if replay_onto(ds, read, txns).await?.is_none() {
            return Ok(Replayed::Refused);
        }
        let (ops, _dir) = write_ops(&captured_files(&wrapper))?;
        match send_commit(repo, ops, Some(head), rev, message.to_string()).await {
            Ok(info) => return Ok(Replayed::Landed(info.commit_oid.unwrap_or_else(|| "?".to_string()))),
            Err(e) if head_moved(&e) => continue,
            Err(e) => {
                return Ok(Replayed::Uncertain(
                    anyhow::Error::new(e).context("compaction commit failed"),
                ))
            }
        }
    }
    Ok(Replayed::Refused)
}

/// `txns` committed onto `ds`, or `None` if a commit other than a push or a fragment reservation
/// landed after version `read`. Lance takes a compaction or an index refresh after a push.
async fn replay_onto(mut ds: Dataset, read: u64, txns: &[Transaction]) -> Result<Option<Dataset>> {
    for version in read + 1..=ds.version().version {
        let landed = match ds.read_transaction_by_version(version).await {
            Ok(landed) => landed,
            // Only a compaction deletes versions, once its own landed.
            Err(e) if matches!(e, LanceError::DatasetNotFound { .. }) || e.is_not_found() => return Ok(None),
            Err(e) => return Err(e.into()),
        };
        if !matches!(
            landed.map(|txn| txn.operation),
            Some(Operation::Append { .. } | Operation::UpdateConfig { .. } | Operation::ReserveFragments { .. })
        ) {
            return Ok(None);
        }
    }
    for txn in txns {
        let mut txn = txn.clone();
        txn.read_version = ds.version().version;
        ds = CommitBuilder::new(Arc::new(ds))
            .execute(txn)
            .await
            .context("replaying the compaction")?;
    }
    Ok(Some(ds))
}

/// Delete those of the `staged` files that reached the branch, which no version references yet. Asks
/// the Hub which did, since a commit that failed may still have landed. Best-effort: the next
/// cleanup takes any left once they are 7 days old.
async fn discard(repo: &HFRepository<RepoTypeDataset>, rev: &str, staged: Vec<String>, message: &str) {
    let mut deletes = Vec::new();
    for part in staged.chunks(MAX_COMMIT_OPS) {
        let Ok(landed) = repo
            .get_paths_info()
            .paths(part.to_vec())
            .revision(rev.to_string())
            .send()
            .await
        else {
            return;
        };
        deletes.extend(landed.into_iter().filter_map(|entry| match entry {
            RepoTreeEntry::File { path, .. } => Some(CommitOperation::delete(path)),
            RepoTreeEntry::Directory { .. } => None,
        }));
    }
    let _ = commit_in_parts(repo, rev, deletes, message).await;
}

/// Operations per Hub commit: the Hub checks each within a 60 s request timeout and advises 50 to
/// 100.
const MAX_COMMIT_OPS: usize = 100;

/// Commit `ops` in parts of at most [`MAX_COMMIT_OPS`], unguarded: new files and deletes of
/// unreferenced ones hold whatever landed meanwhile. The oid of the last part.
async fn commit_in_parts(
    repo: &HFRepository<RepoTypeDataset>,
    rev: &str,
    ops: Vec<CommitOperation>,
    message: &str,
) -> Result<Option<String>> {
    let mut oid = None;
    let mut ops = ops.into_iter().peekable();
    while ops.peek().is_some() {
        let part = ops.by_ref().take(MAX_COMMIT_OPS).collect();
        let info = send_commit(repo, part, None, rev, message.to_string())
            .await
            .map_err(|e| anyhow::Error::new(e).context("compaction commit failed"))?;
        oid = info.commit_oid;
    }
    Ok(oid)
}

/// Add a column to the remote dataset via `add_columns`, landing the new column's files in one
/// head-guarded commit. `transform` produces the new column per batch (a UDF over `read_columns`).
/// Writes real per-fragment column data, shipped as one captured commit; data, vectors, and
/// indexes are untouched. Returns the new oid. A moved head is an error — a single guarded
/// attempt, not retried.
pub async fn add_column(
    repo: &HFRepository<RepoTypeDataset>,
    dataset_uri: &str,
    storage_options: HashMap<String, String>,
    rev: &str,
    message: String,
    transform: NewColumnTransform,
    read_columns: Vec<String>,
) -> Result<String> {
    let parent = head_oid(repo, rev).await?;
    let (mut ds, wrapper) = open_capturing(dataset_uri, storage_options).await?;
    ds.add_columns(transform, Some(read_columns), None)
        .await
        .context("adding the remote column")?;
    let files = captured_files(&wrapper);
    ensure!(!files.is_empty(), "add_columns produced no files to commit");
    let (ops, _dir) = write_ops(&files)?;
    let info = send_commit(repo, ops, Some(parent), rev, message)
        .await
        .map_err(|e| anyhow::Error::new(e).context("add_column commit failed"))?;
    Ok(info.commit_oid.unwrap_or_else(|| "?".to_string()))
}

/// Count the remote dataset's languages over all of its rows and record them in one head-guarded
/// commit, returning the counts and the new oid. A moved head is an error: a single guarded
/// attempt, not retried.
pub async fn count_languages(
    repo: &HFRepository<RepoTypeDataset>,
    dataset_uri: &str,
    storage_options: HashMap<String, String>,
    rev: &str,
    message: String,
) -> Result<(dataset::Languages, String)> {
    let parent = head_oid(repo, rev).await?;
    let (mut ds, wrapper) = open_pinned(dataset_uri, &storage_options, &parent).await?;
    let languages = dataset::scan_languages(&ds).await?;
    dataset::stamp_languages(&mut ds, &languages).await?;
    let (ops, _dir) = write_ops(&captured_files(&wrapper))?;
    let info = send_commit(repo, ops, Some(parent), rev, message)
        .await
        .map_err(|e| anyhow::Error::new(e).context("language count commit failed"))?;
    Ok((languages, info.commit_oid.unwrap_or_else(|| "?".to_string())))
}

/// Open the remote dataset with a [`CaptureStore`] installed, returning the wrapped dataset and the
/// wrapper that holds the shared capture map.
async fn open_capturing(
    dataset_uri: &str,
    storage_options: HashMap<String, String>,
) -> Result<(Dataset, Arc<CaptureWrapper>)> {
    let wrapper = Arc::new(CaptureWrapper {
        captured: Captured::default(),
    });
    let ds = DatasetBuilder::from_uri(dataset_uri)
        .with_storage_options(storage_options)
        .load()
        .await
        .context("opening the remote dataset")?;
    let ds = ds.with_object_store_wrappers([wrapper.clone() as Arc<dyn WrappingObjectStore>]);
    Ok((ds, wrapper))
}

/// The captured writes as repo-path → bytes — the files Lance wrote, ready to commit.
fn captured_files(wrapper: &CaptureWrapper) -> BTreeMap<String, Bytes> {
    wrapper
        .captured
        .lock()
        .unwrap()
        .iter()
        .filter_map(|(p, b)| b.as_ref().map(|b| (p.to_string(), b.clone())))
        .collect()
}

/// The captured deletes as commit operations: the existing files Lance removed. The Hub lists
/// folders as entries too, but rejects a commit deleting one, so a delete with others under it is
/// left out: the folder goes with its last file.
fn captured_deletes(wrapper: &CaptureWrapper) -> Vec<CommitOperation> {
    let deleted: BTreeSet<String> = wrapper
        .captured
        .lock()
        .unwrap()
        .iter()
        .filter(|(_, b)| b.is_none())
        .map(|(p, _)| p.to_string())
        .collect();
    deleted
        .iter()
        .filter(|path| {
            let folder = format!("{path}/");
            !deleted
                .range(folder.clone()..)
                .next()
                .is_some_and(|next| next.starts_with(&folder))
        })
        .map(|path| CommitOperation::delete(path.clone()))
        .collect()
}

/// Cap on CAS-conflict retries (the data write, and a forced compaction) when the branch head
/// keeps moving under us, so a busy remote can't spin forever.
pub(crate) const MAX_COMMIT_RETRIES: u32 = 10;

/// A remote memory opened for a write: its repo handle, with no HTTP retries as [`compact`]
/// requires, the branch reads pin to, its table's URI and the storage options a Lance open of it
/// takes.
pub(crate) struct Writable {
    pub(crate) repo: HFRepository<RepoTypeDataset>,
    /// `<owner>/<name>`.
    pub(crate) repo_id: String,
    /// Where the memory sits inside the repo; empty at its root.
    pub(crate) prefix: String,
    pub(crate) rev: String,
    pub(crate) dataset_uri: String,
    pub(crate) opts: HashMap<String, String>,
}

/// The remote memory at `uri`, opened for a write. Writing needs a Hugging Face token.
pub(crate) fn writable(uri: &str) -> Result<Writable> {
    let (owner, name, prefix) = hub::parse_hf(uri)?;
    let token = hub::hf_token().with_context(|| format!("no HF token (set HF_TOKEN) — writing to {uri} needs one"))?;
    let repo_id = format!("{owner}/{name}");
    let repo = hub::client(Some(token.as_str()), false)?.dataset(owner, name);
    let rev = super::READ_BRANCH.to_string();
    let opts = HashMap::from([("hf_token".to_string(), token), ("revision".to_string(), rev.clone())]);
    Ok(Writable {
        repo,
        repo_id,
        prefix,
        rev,
        dataset_uri: dataset::table_uri(uri),
        opts,
    })
}

/// Read the commit at the tip of branch `rev` — the parent-commit guard for the next commit.
async fn head_oid(repo: &HFRepository<RepoTypeDataset>, rev: &str) -> Result<String> {
    let refs = repo.list_refs().send().await.context("listing remote refs")?;
    refs.branches
        .iter()
        .find(|b| b.name == rev)
        .map(|b| b.target_commit.clone())
        .context("target branch not found on the remote")
}

/// Write captured files (path → bytes) to a scratch dir and turn them into add-file commit
/// operations — hf-hub uploads from local paths. The returned `TempDir` must outlive the commit.
fn write_ops(files: &BTreeMap<String, Bytes>) -> Result<(Vec<CommitOperation>, tempfile::TempDir)> {
    let dir = tempfile::tempdir()?;
    let mut ops = Vec::with_capacity(files.len());
    for (i, (repo_path, body)) in files.iter().enumerate() {
        let local = dir.path().join(format!("f{i}"));
        std::fs::write(&local, body)?;
        ops.push(CommitOperation::add_file(repo_path.clone(), local));
    }
    Ok((ops, dir))
}

/// The repo's `README.md` at `rev`, or `None` when it has none — fetched straight to bytes,
/// never the shared cache, so a push always classifies the dataset card against the branch
/// head it targets.
pub(crate) async fn fetch_readme(repo: &HFRepository<RepoTypeDataset>, rev: &str) -> Result<Option<String>> {
    let fetched = repo
        .download_file_to_bytes()
        .filename("README.md")
        .revision(rev.to_string())
        .send()
        .await;
    match fetched {
        Ok(bytes) => Ok(Some(String::from_utf8_lossy(&bytes).into_owned())),
        Err(HFError::EntryNotFound { .. }) => Ok(None),
        Err(e) => Err(anyhow::Error::new(e).context("reading the remote dataset card")),
    }
}

/// How many times a commit the Hub refused as busy is sent again, waiting 1, 2, 4… seconds.
const BUSY_RESENDS: u32 = 5;

/// One `create_commit` of `ops` on branch `rev`, guarded by `parent` when there is one. Returns the
/// raw hf-hub result so callers can tell a head-moved [`HFError::Conflict`] from other failures.
/// A commit the Hub refuses as busy did not land, so it is sent again after a wait.
async fn send_commit(
    repo: &HFRepository<RepoTypeDataset>,
    ops: Vec<CommitOperation>,
    parent: Option<String>,
    rev: &str,
    message: String,
) -> std::result::Result<CommitInfo, HFError> {
    let deletes = ops
        .iter()
        .filter(|op| matches!(op, CommitOperation::Delete { .. }))
        .count();
    let mut resends = 0;
    loop {
        let sent = repo
            .create_commit()
            .operations(ops.clone())
            .commit_message(message.clone())
            .maybe_parent_commit(parent.clone())
            .revision(rev.to_string())
            .progress(upload_progress(deletes))
            .send()
            .await;
        match sent {
            Err(e) if repo_busy(&e) && resends < BUSY_RESENDS => {
                tokio::time::sleep(Duration::from_secs(1 << resends)).await;
                resends += 1;
            }
            result => return result,
        }
    }
}

/// Whether the Hub refused a commit because another is in progress on the repo, in its own words.
fn repo_busy(e: &HFError) -> bool {
    matches!(e, HFError::Conflict { context } if context.body.contains("Another commit operation is in progress"))
}

/// Whether a [`send_commit`] failure is the Hub rejecting a stale `parent_commit`: the commit API
/// answers a moved head with 412 Precondition Failed, which hf-hub leaves as a generic
/// [`HFError::Http`] (only 409 is typed as [`HFError::Conflict`]). A busy repo's 409 is not one:
/// [`send_commit`] has already waited it out.
fn head_moved(e: &HFError) -> bool {
    match e {
        HFError::Conflict { .. } => !repo_busy(e),
        HFError::Http { context } => context.status.as_u16() == 412,
        _ => false,
    }
}

/// A live stderr byte-bar for an upload `create_commit`, redrawn in place (`\r`) as xet streams the
/// data. Small commits skip the byte phase (no `Progress` events) — then nothing is drawn and the
/// caller's "uploading…" line is the only trace. A commit that deletes files says how many.
/// `Send + Sync`: hf-hub calls it off the main thread.
struct UploadBar {
    files: AtomicUsize,
    deletes: usize,
}

impl ProgressHandler for UploadBar {
    fn on_progress(&self, event: &ProgressEvent) {
        let ProgressEvent::Upload(e) = event else {
            return;
        };
        match e {
            UploadEvent::Progress {
                bytes_completed,
                total_bytes,
                bytes_per_sec,
                ..
            } => {
                let pct = if *total_bytes > 0 {
                    100.0 * *bytes_completed as f64 / *total_bytes as f64
                } else {
                    0.0
                };
                let rate = bytes_per_sec
                    .map(|r| format!(" ({}/s)", human_bytes(r as u64)))
                    .unwrap_or_default();
                eprint!(
                    "\r    uploaded {} / {}  {pct:.0}%{rate}   ",
                    human_bytes(*bytes_completed),
                    human_bytes(*total_bytes),
                );
                let _ = std::io::stderr().flush();
            }
            UploadEvent::Start { total_files, .. } => self.files.store(*total_files, Ordering::Relaxed),
            UploadEvent::Committing => {
                eprint!("\r    committing…                                        ");
                let _ = std::io::stderr().flush();
            }
            UploadEvent::Complete => {
                if self.files.load(Ordering::Relaxed) > 0 {
                    eprintln!("\r    upload complete                                     ");
                }
                if self.deletes > 0 {
                    eprintln!(
                        "\r    deleted {} files                                     ",
                        self.deletes
                    );
                }
            }
        }
    }
}

/// The upload progress handler for a `create_commit` deleting `deletes` files, shared by
/// [`send_commit`] and [`first_publish`]. See [`UploadBar`].
pub(crate) fn upload_progress(deletes: usize) -> Progress {
    Progress::new(UploadBar {
        files: AtomicUsize::new(0),
        deletes,
    })
}

/// Human-readable byte count (binary units), for the upload bar.
fn human_bytes(n: u64) -> String {
    const UNITS: [&str; 4] = ["B", "KiB", "MiB", "GiB"];
    let mut v = n as f64;
    let mut i = 0;
    while v >= 1024.0 && i < UNITS.len() - 1 {
        v /= 1024.0;
        i += 1;
    }
    if i == 0 {
        format!("{n} B")
    } else {
        format!("{v:.1} {}", UNITS[i])
    }
}

/// Installs a [`CaptureStore`] in front of the store Lance built for the dataset URI, and holds the
/// shared capture map so the operation that created it can read the files back once Lance is done.
#[derive(Debug)]
struct CaptureWrapper {
    captured: Captured,
}

impl WrappingObjectStore for CaptureWrapper {
    fn wrap(&self, _prefix: &str, original: Arc<dyn OSObjectStore>) -> Arc<dyn OSObjectStore> {
        Arc::new(CaptureStore::new(original, self.captured.clone()))
    }

    /// A pushed-down listing would walk past the capture: it would miss the files written here and
    /// still list the ones deleted here.
    fn wrap_paginated(
        &self,
        _prefix: &str,
        _original: Arc<dyn PaginatedListStore>,
    ) -> Option<Arc<dyn PaginatedListStore>> {
        None
    }
}

/// Fetches a repo file whole at the pinned revision, returning its path in hf-hub's local cache.
/// Pinning to a commit SHA (not a branch) is what makes a warm read zero-network — hf-hub serves the
/// cached blob without a request — and fixes every read at one immutable revision.
#[derive(Debug)]
struct HubFetcher {
    repo: Arc<HFRepository<RepoTypeDataset>>,
    revision: String,
}

#[async_trait]
impl FileFetcher for HubFetcher {
    async fn fetch(&self, filename: &str) -> Result<PathBuf> {
        self.repo
            .download_file()
            .filename(filename)
            .revision(self.revision.clone())
            .send()
            .await
            .with_context(|| format!("caching {filename}@{}", self.revision))
    }

    /// A cache entry links to a blob named by the object's expected hash rather than by the bytes
    /// on disk, so dropping the entry alone would resolve to those same bytes again.
    async fn discard(&self, path: &Path) -> Result<()> {
        let blob = std::fs::read_link(path).ok().map(|target| match path.parent() {
            Some(dir) if target.is_relative() => dir.join(target),
            _ => target,
        });
        std::fs::remove_file(path).with_context(|| format!("discarding {}", path.display()))?;
        if let Some(blob) = blob {
            let _ = std::fs::remove_file(blob);
        }
        Ok(())
    }
}

/// Installs a [`FetchStore`] backed by a [`HubFetcher`] in front of the store Lance built for a
/// remote read. The read mirror of [`CaptureWrapper`]; built by the caller, where the repo handle
/// and head SHA are known, because `wrap` is handed only the built store and an opendal-internal
/// prefix.
#[derive(Debug)]
pub(crate) struct FetchWrapper {
    fetcher: Arc<dyn FileFetcher>,
}

impl FetchWrapper {
    /// A wrapper that serves reads from `repo` at the pinned `revision` (a commit SHA).
    pub(crate) fn new(repo: Arc<HFRepository<RepoTypeDataset>>, revision: String) -> Self {
        Self {
            fetcher: Arc::new(HubFetcher { repo, revision }),
        }
    }
}

impl WrappingObjectStore for FetchWrapper {
    fn wrap(&self, _prefix: &str, original: Arc<dyn OSObjectStore>) -> Arc<dyn OSObjectStore> {
        Arc::new(FetchStore::new(original, self.fetcher.clone()))
    }

    /// [`FetchStore`] serves reads alone and passes listings through, so the pushdown can stay.
    fn wrap_paginated(
        &self,
        _prefix: &str,
        original: Arc<dyn PaginatedListStore>,
    ) -> Option<Arc<dyn PaginatedListStore>> {
        Some(original)
    }
}

/// Resolve the head commit of `branch` for `owner/name` and build a [`FetchWrapper`] pinned to it,
/// returning the wrapper and that SHA. The SHA is the read pin: the caller puts it in the dataset's
/// `hf_revision` so Lance reads the exact commit the wrapper serves, and a commit SHA is what makes
/// warm reads zero-network. A fresh repo handle is built from `token` and shared into the wrapper.
pub(crate) async fn fetch_wrapper(
    owner: &str,
    name: &str,
    token: Option<&str>,
    branch: &str,
) -> Result<(Arc<FetchWrapper>, String)> {
    let repo = Arc::new(hub::client(token, true)?.dataset(owner, name));
    let sha = head_oid(&repo, branch).await?;
    Ok((Arc::new(FetchWrapper::new(repo, sha.clone())), sha))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inference::EmbeddingModel;
    use arrow_array::StringArray;
    use arrow_schema::{DataType, Field, Schema};
    use futures::TryStreamExt;
    use lance::dataset::transaction::{Operation, Transaction};
    use lance::dataset::CommitBuilder;
    use lance::index::DatasetIndexExt;
    use lance_index::scalar::{FullTextSearchQuery, InvertedIndexParams};
    use lance_index::IndexType;
    use lance_io::object_store::ObjectStore as LanceObjectStore;
    use object_store::path::Path as OPath;
    use object_store::ObjectStoreExt;

    /// A first publish names what it staged the Hub's way, from a disk that separates otherwise.
    #[test]
    fn a_staged_file_is_named_with_the_hubs_separator() {
        let staged = PathBuf::from("prefix 中文")
            .join("chunks.lance")
            .join("_versions")
            .join("1.manifest");
        assert_eq!(repo_path(&staged), "prefix 中文/chunks.lance/_versions/1.manifest");
        assert_eq!(
            repo_path(Path::new("chunks.lance/data/0.lance")),
            "chunks.lance/data/0.lance"
        );
    }

    /// Every object in `store`: path → size.
    async fn objects(store: &dyn OSObjectStore) -> BTreeMap<String, u64> {
        store
            .list(None)
            .map_ok(|m| (m.location.to_string(), m.size))
            .try_collect()
            .await
            .unwrap()
    }

    /// An in-memory store, not a local dataset: Lance writes part of a local dataset straight to
    /// disk, around the wrapper. Every Hub write goes through it.
    #[tokio::test]
    async fn refresh_through_the_capture_writes_nothing_to_the_store() {
        let uri = "shared-memory://capture-refresh/chunks.lance";
        let (store, _) = LanceObjectStore::from_uri(uri).await.unwrap();
        let schema = Arc::new(Schema::new(vec![Field::new("text", DataType::Utf8, false)]));
        let rows = |text: &str| {
            let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(StringArray::from(vec![text]))]).unwrap();
            RecordBatchIterator::new([Ok(batch)], schema.clone())
        };
        let mut ds = Dataset::write(rows("base"), uri, None).await.unwrap();
        dataset::build_indexes(&mut ds, |_| {}).await.unwrap();
        for text in ["one", "two", "three"] {
            ds.append(rows(text), None).await.unwrap();
        }
        let before = objects(store.inner.as_ref()).await;

        let (mut ds, wrapper) = open_capturing(uri, HashMap::new()).await.unwrap();
        let read = ds.version().version;
        refresh(&mut ds, read, |_| {}).await.unwrap();
        assert_eq!(objects(store.inner.as_ref()).await, before, "nothing reaches the store");

        // Apply the captured writes as the commit would.
        let captured = wrapper.captured.lock().unwrap().clone();
        for (path, body) in captured {
            store.inner.put(&path, body.unwrap().into()).await.unwrap();
        }
        let ds = Dataset::open(uri).await.unwrap();
        assert_eq!(ds.get_fragments().len(), 2, "the appended fragments are merged");
        assert_eq!(ds.count_rows(None).await.unwrap(), 4);
        assert!(!dataset::fts_needs_refresh(&ds).await.unwrap());
    }

    fn text_rows(text: &str) -> impl arrow_array::RecordBatchReader + Send + 'static {
        let schema = Arc::new(Schema::new(vec![Field::new("text", DataType::Utf8, false)]));
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(StringArray::from(vec![text]))]).unwrap();
        RecordBatchIterator::new([Ok(batch)], schema)
    }

    /// A Hub at `hub/` holding an indexed row and three pushed ones, and a frozen copy of it at
    /// `snap/`, as a pinned revision reads it. Returns the store, the dataset and its version.
    async fn hub_and_snapshot(
        authority: &str,
        fts: Option<&InvertedIndexParams>,
    ) -> (Arc<LanceObjectStore>, Dataset, u64) {
        let hub_uri = format!("shared-memory://{authority}/hub/chunks.lance");
        let (store, _) = LanceObjectStore::from_uri(&hub_uri).await.unwrap();
        let mut ds = Dataset::write(text_rows("base"), &hub_uri, None).await.unwrap();
        match fts {
            Some(params) => {
                let name = Some(dataset::FTS_INDEX.to_string());
                ds.create_index(&["text"], IndexType::Inverted, name, params, true)
                    .await
                    .unwrap();
            }
            None => dataset::build_indexes(&mut ds, |_| {}).await.unwrap(),
        }
        for text in ["one", "two", "three"] {
            ds.append(text_rows(text), None).await.unwrap();
        }
        for (path, _) in objects(store.inner.as_ref()).await {
            let body = store
                .inner
                .get(&path.as_str().into())
                .await
                .unwrap()
                .bytes()
                .await
                .unwrap();
            let copy = path.replacen("hub/", "snap/", 1);
            store.inner.put(&copy.as_str().into(), body.into()).await.unwrap();
        }
        let read = ds.version().version;
        (store, ds, read)
    }

    /// Compact the copy at `snap/`, upload its new files to `hub/`, and return its commits.
    async fn compact_snapshot(authority: &str, store: &LanceObjectStore, read: u64) -> Vec<Transaction> {
        let wrapper = Arc::new(CaptureWrapper {
            captured: Captured::default(),
        });
        let mut session = Dataset::open(&format!("shared-memory://{authority}/snap/chunks.lance"))
            .await
            .unwrap()
            .with_object_store_wrappers([wrapper.clone() as Arc<dyn WrappingObjectStore>]);
        let txns = refresh(&mut session, read, |_| {}).await.unwrap();
        let captured = wrapper.captured.lock().unwrap().clone();
        for (path, body) in captured {
            let path = path.as_ref().replacen("snap/", "hub/", 1);
            if let Some(body) = body.filter(|_| !is_version_file(&path)) {
                store.inner.put(&path.as_str().into(), body.into()).await.unwrap();
            }
        }
        txns
    }

    #[tokio::test]
    async fn the_cleanup_spares_a_file_uploaded_ahead_of_its_manifest() {
        let uri = "shared-memory://staged/m/chunks.lance";
        let (store, _) = LanceObjectStore::from_uri(uri).await.unwrap();
        let mut ds = Dataset::write(text_rows("base"), uri, None).await.unwrap();
        let staged = OPath::from("m/chunks.lance/data/staged.lance");
        store.inner.put(&staged, "x".into()).await.unwrap();
        ds.append(text_rows("one"), None).await.unwrap();

        delete_old_versions_keeping_uploads(&ds).await.unwrap();

        assert_eq!(ds.versions().await.unwrap().len(), 1);
        assert!(store.inner.head(&staged).await.is_ok(), "the staged file is kept");
    }

    #[tokio::test]
    async fn a_compaction_replays_onto_a_push_that_landed_meanwhile() {
        let (store, ds, read) = hub_and_snapshot("replay", None).await;
        let compacted = dataset::fragments_to_compact(&ds).await.unwrap();
        assert_eq!(compacted, 3);

        // On the Hub: the compaction reserves its ids, then another host pushes.
        let reserve = Operation::ReserveFragments {
            num_fragments: compacted as u32,
        };
        let mut hub = CommitBuilder::new(Arc::new(ds))
            .execute(Transaction::new(read, reserve, None))
            .await
            .unwrap();
        hub.append(text_rows("pushed"), None).await.unwrap();

        let txns = compact_snapshot("replay", &store, read).await;
        let head = replay_onto(hub, read, &txns)
            .await
            .unwrap()
            .expect("only a push landed");
        delete_old_versions_keeping_uploads(&head).await.unwrap();

        head.validate().await.unwrap();
        assert_eq!(
            head.versions().await.unwrap().len(),
            1,
            "the cleanup leaves one version"
        );
        assert_eq!(head.count_rows(None).await.unwrap(), 5);
        let ids: Vec<usize> = head.get_fragments().iter().map(|f| f.id()).collect();
        assert_eq!(ids.len(), 3, "the indexed row, the merged ones, the push: {ids:?}");
        let mut indexed = head.scan();
        indexed
            .full_text_search(FullTextSearchQuery::new("two".to_string()))
            .unwrap()
            .fast_search();
        assert_eq!(indexed.count_rows().await.unwrap(), 1, "the index finds a merged row");
        let mut unindexed = head.scan();
        unindexed
            .full_text_search(FullTextSearchQuery::new("pushed".to_string()))
            .unwrap();
        assert_eq!(
            unindexed.count_rows().await.unwrap(),
            1,
            "the pushed row is still found"
        );
    }

    #[tokio::test]
    async fn a_compaction_rebuilds_a_text_index_that_leaves_its_stop_words_to_lance_onto_a_push() {
        // As a funes that left the stop words to lance built the index.
        let older = InvertedIndexParams::default();
        let (store, ds, read) = hub_and_snapshot("retokenize", Some(&older)).await;
        assert!(dataset::fts_needs_rebuild(&ds).await.unwrap());
        let reserve = Operation::ReserveFragments {
            num_fragments: dataset::fragments_to_compact(&ds).await.unwrap() as u32,
        };
        let mut hub = CommitBuilder::new(Arc::new(ds))
            .execute(Transaction::new(read, reserve, None))
            .await
            .unwrap();
        hub.append(text_rows("pushed"), None).await.unwrap();

        let txns = compact_snapshot("retokenize", &store, read).await;
        let head = replay_onto(hub, read, &txns)
            .await
            .unwrap()
            .expect("only a push landed");

        head.validate().await.unwrap();
        let segments = dataset::sub_index_counts(&head).await.unwrap()[dataset::FTS_INDEX];
        assert_eq!(segments, 1, "the text index is built whole");
        assert!(!dataset::fts_needs_rebuild(&head).await.unwrap());
        for (query, indexed) in [("base", true), ("two", true), ("pushed", false)] {
            let mut scan = head.scan();
            scan.full_text_search(FullTextSearchQuery::new(query.to_string()))
                .unwrap();
            if indexed {
                scan.fast_search();
            }
            assert_eq!(scan.count_rows().await.unwrap(), 1, "{query}");
        }
    }

    #[tokio::test]
    async fn a_compaction_replays_onto_a_push_that_counted_its_languages() {
        let (store, ds, read) = hub_and_snapshot("languages", None).await;
        let reserve = Operation::ReserveFragments {
            num_fragments: dataset::fragments_to_compact(&ds).await.unwrap() as u32,
        };
        let mut hub = CommitBuilder::new(Arc::new(ds))
            .execute(Transaction::new(read, reserve, None))
            .await
            .unwrap();
        hub.append(text_rows("pushed"), None).await.unwrap();
        let counts = dataset::Languages {
            rows: 5,
            counts: BTreeMap::from([("eng".to_string(), 5)]),
        };
        dataset::stamp_languages(&mut hub, &counts).await.unwrap();

        let txns = compact_snapshot("languages", &store, read).await;
        let head = replay_onto(hub, read, &txns)
            .await
            .unwrap()
            .expect("only a push landed");
        assert_eq!(dataset::languages(&head), Some(counts));
    }

    #[tokio::test]
    async fn a_compaction_does_not_replay_over_deleted_history() {
        let (store, mut hub, read) = hub_and_snapshot("history", None).await;
        hub.append(text_rows("pushed"), None).await.unwrap();
        hub.append(text_rows("again"), None).await.unwrap();
        // Another compaction landed, then its cleanup deleted the versions in between.
        let manifest = format!("hub/chunks.lance/_versions/{}.manifest", u64::MAX - (read + 1));
        store.inner.delete(&manifest.as_str().into()).await.unwrap();

        let txns = compact_snapshot("history", &store, read).await;
        assert!(replay_onto(hub, read, &txns).await.unwrap().is_none());
    }

    #[tokio::test]
    async fn a_compaction_does_not_replay_onto_another_compaction() {
        let (store, mut ds, read) = hub_and_snapshot("refuse", None).await;
        dataset::compact_fragments(&mut ds, |_| {}).await.unwrap();

        let txns = compact_snapshot("refuse", &store, read).await;
        assert!(replay_onto(ds, read, &txns).await.unwrap().is_none());
    }

    #[tokio::test]
    async fn an_append_refuses_rows_of_another_model() {
        let (e5, bge) = (EmbeddingModel::MultilingualE5Small, EmbeddingModel::BgeSmallEn);
        let rows = RecordBatchIterator::new(std::iter::empty(), dataset::schema(e5));
        let ds = Dataset::write(rows, "shared-memory://model/chunks.lance", None)
            .await
            .unwrap();
        assert!(same_model(&ds, e5).is_ok());
        let err = same_model(&ds, bge).unwrap_err().to_string();
        assert!(err.contains(e5.id()) && err.contains(bge.id()), "{err}");
    }

    #[tokio::test]
    async fn captured_append_adds_missing_nullable_columns() {
        let uri = "shared-memory://upgrade-remote/chunks.lance";
        let (store, _) = LanceObjectStore::from_uri(uri).await.unwrap();
        let bge = EmbeddingModel::BgeSmallEn;
        let turn = |seq: i64, model: Option<&str>, call: Option<&str>, err: Option<bool>| crate::traces::Turn {
            format: crate::traces::FORMAT_VERSION,
            session_id: "s".into(),
            cwd: None,
            workdir: "w".into(),
            turn_uuid: format!("t{seq}"),
            parent_uuid: None,
            seq,
            ts: "2026-01-01T00:00:00Z".into(),
            role: "tool".into(),
            model: model.map(str::to_string),
            blocks: vec![crate::traces::Block {
                block_type: "tool_result".into(),
                text: format!("output {seq}"),
                tool_name: Some("bash".into()),
                tool_use_id: call.map(str::to_string),
                is_error: err,
            }],
            source_path: String::new(),
            harness: "pi".into(),
        };
        let batch_of = |t: crate::traces::Turn| {
            let c = crate::chunk::chunks_from_turns(&[t], true);
            let v = vec![vec![0.1f32; dataset::DIM as usize]; c.len()];
            dataset::build_batch(bge, &c, Some(&v)).unwrap()
        };

        let first = batch_of(turn(0, None, None, None));
        let mut base = Dataset::write(RecordBatchIterator::new([Ok(first)], dataset::schema(bge)), uri, None)
            .await
            .unwrap();
        base.drop_columns(&["tool_use_id", "model", "is_error", "cwd"])
            .await
            .unwrap();
        let before = objects(store.inner.as_ref()).await;

        let (mut ds, wrapper) = open_capturing(uri, HashMap::new()).await.unwrap();
        let schema = dataset::schema(bge);
        let second = batch_of(turn(1, Some("Qwen/Qwen3.8-27B"), Some("c1"), Some(true)));
        dataset::ensure_columns(&mut ds, &schema).await.unwrap();
        ds.append(RecordBatchIterator::new([Ok(second)], schema), None)
            .await
            .unwrap();
        assert_eq!(objects(store.inner.as_ref()).await, before, "all writes captured");

        for (path, body) in captured_files(&wrapper) {
            store.inner.put(&path.as_str().into(), body.into()).await.unwrap();
        }
        let reopened = Dataset::open(uri).await.unwrap();
        let rows = dataset::chunks(&dataset::scan_rows(&reopened, &[], None, None).await.unwrap());
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].tool_use_id, None);
        assert_eq!(rows[1].tool_use_id.as_deref(), Some("c1"));
        assert_eq!(rows[1].model.as_deref(), Some("Qwen/Qwen3.8-27B"));
        assert_eq!(rows[1].is_error, Some(true));
    }

    #[tokio::test]
    async fn a_captured_merge_replaces_adds_and_deletes_rows() {
        let uri = "shared-memory://merge-remote/chunks.lance";
        let (store, _) = LanceObjectStore::from_uri(uri).await.unwrap();
        let bge = EmbeddingModel::BgeSmallEn;
        let turn = |seq: i64, text: &str| crate::traces::Turn {
            format: crate::traces::FORMAT_VERSION,
            session_id: "s".into(),
            cwd: None,
            workdir: "w".into(),
            turn_uuid: format!("t{seq}"),
            parent_uuid: None,
            seq,
            ts: "2026-01-01T00:00:00Z".into(),
            role: "assistant".into(),
            model: None,
            blocks: vec![crate::traces::Block {
                block_type: "text".into(),
                text: text.into(),
                tool_name: None,
                tool_use_id: None,
                is_error: None,
            }],
            source_path: String::new(),
            harness: "pi".into(),
        };
        let stored = crate::chunk::chunks_from_turns(
            &[
                turn(0, "The parser reads every line of the transcript."),
                turn(1, "The index keeps one row per piece of a block."),
                turn(2, "A block split in three pieces before the fix."),
            ],
            true,
        );
        let v = vec![vec![0.1f32; dataset::DIM as usize]; stored.len()];
        let batch = dataset::build_batch(bge, &stored, Some(&v)).unwrap();
        let mut base = Dataset::write(RecordBatchIterator::new([Ok(batch)], dataset::schema(bge)), uri, None)
            .await
            .unwrap();
        base.drop_columns(&["indexed_at"]).await.unwrap();
        let before = objects(store.inner.as_ref()).await;

        let stamp = Some(dataset::indexed_now());
        let mut rows = crate::chunk::chunks_from_turns(
            &[
                turn(1, "The index keeps one row per piece of a block, rebuilt."),
                turn(3, "The push replaces the rows the remote holds an older version of."),
            ],
            true,
        );
        for row in &mut rows {
            row.indexed_at = stamp.clone();
        }
        let v = vec![vec![0.2f32; dataset::DIM as usize]; rows.len()];
        let batch = dataset::build_batch(bge, &rows, Some(&v)).unwrap();
        let gone = HashSet::from([stored[2].id.clone()]);
        let (mut ds, wrapper) = open_capturing(uri, HashMap::new()).await.unwrap();
        write_rows(&mut ds, vec![batch], Some(&gone), bge).await.unwrap();
        assert_eq!(objects(store.inner.as_ref()).await, before, "all writes captured");

        for (path, body) in captured_files(&wrapper) {
            store.inner.put(&path.as_str().into(), body.into()).await.unwrap();
        }
        let reopened = Dataset::open(uri).await.unwrap();
        let mut after = dataset::chunks(&dataset::scan_rows(&reopened, &[], None, None).await.unwrap());
        after.sort_by_key(|c| c.seq);
        let after: Vec<(&str, Option<&str>)> = after
            .iter()
            .map(|c| (c.text.as_str(), c.indexed_at.as_deref()))
            .collect();
        assert_eq!(
            after,
            [
                (stored[0].text.as_str(), None),
                (rows[0].text.as_str(), stamp.as_deref()),
                (rows[1].text.as_str(), stamp.as_deref()),
            ]
        );
        assert_eq!(
            dataset::languages(&reopened).map(|languages| languages.rows),
            Some(3),
            "the counts cover the rows the merge left"
        );
    }

    #[test]
    fn a_write_of_too_many_files_for_one_commit_goes_in_parts_manifests_last() {
        let file = |path: &str| (path.to_string(), Bytes::from_static(b"x"));
        let card = BTreeMap::from([file("README.md")]);
        let lance = |deletions: usize| -> BTreeMap<String, Bytes> {
            (0..deletions)
                .map(|i| file(&format!("lancedb/chunks.lance/_deletions/{i}-1-x.arrow")))
                .chain([
                    file("lancedb/chunks.lance/data/a.lance"),
                    file("lancedb/chunks.lance/_versions/2.manifest"),
                    file("lancedb/chunks.lance/_transactions/1-a.txn"),
                ])
                .collect()
        };

        let one = commit_parts(lance(10), &card);
        assert_eq!(one.len(), 1, "files that fit in one commit go in one");
        assert_eq!(one[0].len(), 14);

        let parts = commit_parts(lance(150), &card);
        assert!(parts.iter().all(|part| part.len() <= MAX_COMMIT_OPS));
        let (last, data) = parts.split_last().unwrap();
        assert_eq!(
            last.keys().collect::<Vec<_>>(),
            [
                "README.md",
                "lancedb/chunks.lance/_transactions/1-a.txn",
                "lancedb/chunks.lance/_versions/2.manifest"
            ],
            "the manifests go last, with the card"
        );
        let data: Vec<&String> = data.iter().flat_map(BTreeMap::keys).collect();
        assert_eq!(data.len(), 151);
        assert!(data.iter().all(|path| !is_version_file(path)));
    }

    #[test]
    fn captured_deletes_leave_out_the_folders() {
        let wrapper = CaptureWrapper {
            captured: Captured::default(),
        };
        for path in [
            "m/_indices/u",
            "m/_indices/u/a.lance",
            "m/_indices/u-2.lance",
            "m/_versions/1.manifest",
        ] {
            wrapper.captured.lock().unwrap().insert(path.into(), None);
        }
        let paths: Vec<String> = captured_deletes(&wrapper)
            .into_iter()
            .map(|op| match op {
                CommitOperation::Delete { path_in_repo } => path_in_repo,
                CommitOperation::Add { .. } => unreachable!(),
            })
            .collect();
        assert_eq!(
            paths,
            ["m/_indices/u-2.lance", "m/_indices/u/a.lance", "m/_versions/1.manifest"]
        );
    }

    #[test]
    fn human_bytes_scales_to_binary_units() {
        assert_eq!(human_bytes(0), "0 B");
        assert_eq!(human_bytes(512), "512 B");
        assert_eq!(human_bytes(1023), "1023 B");
        assert_eq!(human_bytes(1024), "1.0 KiB");
        assert_eq!(human_bytes(1536), "1.5 KiB");
        assert_eq!(human_bytes(5 * 1024 * 1024), "5.0 MiB");
        assert_eq!(human_bytes(3 * 1024 * 1024 * 1024), "3.0 GiB");
    }
}

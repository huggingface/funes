//! Every Lance call funes makes: the local memory location, the `chunks` table's schema and rows,
//! opening a dataset, scans and searches, the columns of what they return, writes, and building
//! the FTS/IVF indexes. A command holds the [`Dataset`] and [`RecordBatch`] values these hand out
//! and hands them back; it names no Lance or arrow API itself.

use super::stop_words;
use crate::chunk::{self, Chunk};
use crate::inference::EmbeddingModel;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;

use anyhow::{anyhow, Context, Result};
use arrow_array::types::Float32Type;
use arrow_array::{
    new_null_array, Array, BooleanArray, FixedSizeListArray, Float32Array, Int64Array, RecordBatchIterator,
    StringArray, UInt64Array,
};
use arrow_schema::{DataType, Field, Schema};
use arrow_select::filter::filter_record_batch;
use chrono::{DateTime, SecondsFormat, Utc};
use futures::TryStreamExt;
use lance::dataset::builder::DatasetBuilder;
use lance::dataset::index::LanceIndexStoreExt;
use lance::dataset::optimize::{compact_files, plan_compaction, CompactionOptions};
use lance::dataset::scanner::Scanner;
use lance::dataset::{
    Dataset, MergeInsertBuilder, MergeInsertWriteMode, NewColumnTransform, SourceDedupeBehavior, WhenMatched,
    WhenNotMatched, WhenNotMatchedBySource, WriteMode, WriteParams, ROW_ID,
};
use lance::index::vector::VectorIndexParams;
use lance::index::{DatasetIndexExt, DatasetIndexInternalExt};
use lance::table::format::IndexMetadata;
use lance_index::optimize::OptimizeOptions;
use lance_index::scalar::inverted::{METADATA_FILE, SCORE_COL};
use lance_index::scalar::lance_format::LanceIndexStore;
use lance_index::scalar::{FullTextSearchQuery, IndexStore, InvertedIndexParams};
use lance_index::vector::ivf::IvfBuildParams;
use lance_index::vector::pq::PQBuildParams;
use lance_index::vector::DIST_COL;
use lance_index::{IndexParams, IndexType};
use lance_io::object_store::{ObjectStoreParams, WrappingObjectStore};
use lance_linalg::distance::MetricType;
use serde::{Deserialize, Serialize};

/// The rows a scan hands out and a write takes back, as a command holds them.
pub use arrow_array::RecordBatch;

/// The table (Lance dataset) name within a memory.
pub const TABLE: &str = "chunks";

/// The embedding models a new memory's vectors are built with, each by the id pinned in the schema
/// metadata and enforced on open ([`super::Memory::open`]): a memory built with a model funes
/// doesn't run can't be queried.
pub mod model {
    use super::stored;
    use crate::inference::EmbeddingModel;

    pub const ENGLISH: EmbeddingModel = stored("BAAI/bge-small-en-v1.5");
    pub const MULTILINGUAL: EmbeddingModel = stored("intfloat/multilingual-e5-small");
}

/// The width of every model's vectors.
pub const DIM: i32 = 384;

const fn stored(id: &str) -> EmbeddingModel {
    match EmbeddingModel::from_id(id) {
        Some(model) => model,
        None => panic!("a memory stores an embedding model funes does not run"),
    }
}

/// The `chunks` dataset URI under a memory base (a local directory or a remote URI prefix).
pub fn table_uri(base: impl AsRef<Path>) -> String {
    format!("{}/{TABLE}.lance", base.as_ref().display())
}

/// Open the `chunks` dataset at `uri`; `storage_options` carries the backend credentials/revision a
/// remote needs (empty for a local memory).
pub async fn open(uri: &str, storage_options: HashMap<String, String>) -> Result<Dataset> {
    DatasetBuilder::from_uri(uri)
        .with_storage_options(storage_options)
        .load()
        .await
        .context("opening the dataset")
}

/// Open the `chunks` dataset at `uri` with `wrapper` decorating its object store. It is installed
/// before load, so it sees every read Lance issues, including those during load. `storage_options`
/// carries the backend credentials/revision a remote needs; the caller supplies the wrapper.
pub async fn open_wrapped(
    uri: &str,
    storage_options: HashMap<String, String>,
    wrapper: Arc<dyn WrappingObjectStore>,
) -> Result<Dataset> {
    // Order matters: `with_store_params` replaces the params wholesale, so install the wrapper
    // first, then layer the storage options on top (`with_storage_options` merges into them).
    DatasetBuilder::from_uri(uri)
        .with_store_params(ObjectStoreParams {
            object_store_wrapper: Some(wrapper),
            ..Default::default()
        })
        .with_storage_options(storage_options)
        .load()
        .await
        .context("opening the wrapped dataset")
}

/// Project `columns` (empty = all columns; optionally filtered by a SQL predicate, optionally
/// limited) and collect the matching rows. Plain scans aren't limit-capped, so callers pass `None`
/// to read everything.
pub async fn scan_rows(
    ds: &Dataset,
    columns: &[&str],
    filter: Option<&str>,
    limit: Option<i64>,
) -> Result<Vec<RecordBatch>> {
    let mut scan = ds.scan();
    if !columns.is_empty() {
        scan.project(columns)?;
    }
    if let Some(f) = filter {
        scan.filter(f)?;
    }
    scan.limit(limit, None)?;
    collect(scan).await
}

/// [`scan_rows`], every row with its Lance row id ([`row_ids`]), the handle [`take_rows`] and
/// [`fill_vectors`] take.
pub async fn scan_rows_with_ids(ds: &Dataset, columns: &[&str], filter: Option<&str>) -> Result<Vec<RecordBatch>> {
    let mut scan = ds.scan();
    scan.project(columns)?;
    scan.with_row_id();
    if let Some(f) = filter {
        scan.filter(f)?;
    }
    collect(scan).await
}

/// The vector index's PQ codes shortlist this many times the rows asked for, and the stored vectors
/// rank the shortlist: the codes alone misorder close neighbours.
const REFINE_FACTOR: u32 = 10;

/// The share of the vector index's partitions a search probes: all of them to avoid misses in large memories.
const SEARCH_EFFORT: f64 = 1.0;

/// The `limit` rows nearest to `query` by vector distance, nearest first, each with its row id and
/// its distance ([`search_scores`]). `filter` is applied before the search, not to its result: a
/// selective filter would otherwise drop most of a globally-nearest pool and return far fewer than
/// `limit` rows when matches exist.
pub async fn nearest(
    ds: &Dataset,
    query: &[f32],
    limit: usize,
    filter: Option<&str>,
    columns: &[&str],
) -> Result<Vec<RecordBatch>> {
    let query = Float32Array::from(query.to_vec());
    let mut scan = ds.scan();
    scan.nearest("vector", &query, limit)?;
    scan.refine(REFINE_FACTOR);
    scan.search_effort(SEARCH_EFFORT)?;
    if let Some(f) = filter {
        scan.prefilter(true);
        scan.filter(f)?;
    }
    scan.project(&[columns, &[DIST_COL]].concat())?;
    scan.with_row_id();
    collect(scan).await
}

/// The `limit` rows best matching `query` by BM25, best first, each with its row id and its score
/// ([`search_scores`]). `filter` is applied before the search, as in [`nearest`]. Errors on a memory
/// with no text index.
pub async fn full_text(
    ds: &Dataset,
    query: &str,
    limit: usize,
    filter: Option<&str>,
    columns: &[&str],
) -> Result<Vec<RecordBatch>> {
    let mut scan = ds.scan();
    scan.full_text_search(FullTextSearchQuery::new(query.to_string()))?;
    if let Some(f) = filter {
        scan.prefilter(true);
        scan.filter(f)?;
    }
    scan.project(&[columns, &[SCORE_COL]].concat())?;
    scan.with_row_id();
    scan.limit(Some(limit as i64), None)?;
    collect(scan).await
}

/// Drain `scan` in its order.
async fn collect(scan: Scanner) -> Result<Vec<RecordBatch>> {
    let mut stream = scan.try_into_stream().await?;
    let mut batches = Vec::new();
    while let Some(batch) = stream.try_next().await? {
        batches.push(batch);
    }
    Ok(batches)
}

/// [`scan_rows`] with the batches folded in as they stream — the caller's accumulator sees one
/// batch at a time instead of a collected `Vec`, so a whole-table scan peaks at the in-flight
/// batches plus the fold state rather than the full result.
pub async fn scan_fold<T>(
    ds: &Dataset,
    columns: &[&str],
    filter: Option<&str>,
    limit: Option<i64>,
    init: T,
    mut fold: impl FnMut(T, RecordBatch) -> T,
) -> Result<T> {
    let mut scan = ds.scan();
    if !columns.is_empty() {
        scan.project(columns)?;
    }
    if let Some(f) = filter {
        scan.filter(f)?;
    }
    scan.limit(limit, None)?;
    let mut stream = scan.try_into_stream().await?;
    let mut acc = init;
    while let Some(batch) = stream.try_next().await? {
        acc = fold(acc, batch);
    }
    Ok(acc)
}

/// The rows at `row_ids`, projected to `columns` (every column for `&[]`).
pub async fn take_rows(ds: &Dataset, row_ids: &[u64], columns: &[&str]) -> Result<RecordBatch> {
    let projection = if columns.is_empty() {
        ds.schema().clone()
    } else {
        ds.schema().project(columns)?
    };
    ds.take_rows(row_ids, projection).await.context("reading rows by id")
}

/// How many rows `filter` keeps (all rows for `None`).
pub async fn count_rows(ds: &Dataset, filter: Option<&str>) -> Result<usize> {
    ds.count_rows(filter.map(str::to_string)).await.context("counting rows")
}

/// When the memory was last written, from its head version; `None` when the version records no
/// time.
pub fn last_write(ds: &Dataset) -> Option<DateTime<Utc>> {
    let t = ds.version().timestamp;
    (t.timestamp() > 0).then_some(t)
}

/// Whether the memory carries `column`: one from before a migration lacks it, and projecting it
/// would error, so every migrated column is asked for before it is read.
pub fn has_column(ds: &Dataset, column: &str) -> bool {
    Schema::from(ds.schema()).column_with_name(column).is_some()
}

/// The most rows any index leaves unindexed, or 0 when the manifest can't be read.
pub async fn max_unindexed_rows(ds: &Dataset) -> u64 {
    let Ok(indices) = ds.load_indices().await else {
        return 0;
    };
    let names: HashSet<&str> = indices.iter().map(|idx| idx.name.as_str()).collect();
    let mut max = 0u64;
    for name in names {
        let Ok(fragments) = ds.unindexed_fragments(name).await else {
            continue;
        };
        if let Some(rows) = fragments
            .iter()
            .map(|fragment| fragment.num_rows())
            .sum::<Option<usize>>()
        {
            max = max.max(rows as u64);
        }
    }
    max
}

// ---- filters ----------------------------------------------------------------------------------

/// Rows awaiting a vector.
pub const UNEMBEDDED: &str = "vector IS NULL";
/// Rows holding a vector.
pub const EMBEDDED: &str = "vector IS NOT NULL";

/// `value` as a filter literal: quoted, a quote in it doubled.
pub fn quoted(value: &str) -> String {
    format!("'{}'", value.replace('\'', "''"))
}

/// The filter clause `column = 'value'`.
pub fn eq(column: &str, value: &str) -> String {
    format!("{column} = {}", quoted(value))
}

/// The filter clause `column IN ('…', …)`. `values` must not be empty.
pub fn in_list<'a>(column: &str, values: impl IntoIterator<Item = &'a str>) -> String {
    let list: Vec<String> = values.into_iter().map(quoted).collect();
    debug_assert!(!list.is_empty(), "an IN list needs a value");
    format!("{column} IN ({})", list.join(", "))
}

/// The filter clause keeping rows whose `column`, words joined by single spaces, holds `word` as
/// one of them. `word` must be non-empty and spaceless. A `%`, `_` or `\` in it matches only
/// itself (`\` is the escape of Lance's `LIKE`).
pub fn has_word(column: &str, word: &str) -> String {
    debug_assert!(
        !word.is_empty() && !word.contains(char::is_whitespace),
        "a word is non-empty and spaceless"
    );
    let literal = word.replace('\\', "\\\\").replace('%', "\\%").replace('_', "\\_");
    format!("concat(' ', {column}, ' ') LIKE {}", quoted(&format!("% {literal} %")))
}

// ---- columns ----------------------------------------------------------------------------------
//
// A column a batch lacks reads as all-null: a memory from before a column existed reads like one
// where the column is unset.

/// A string column of a scanned batch, read by row.
pub struct Strs<'a>(Option<&'a StringArray>);

/// The string column `name` of `batch`.
pub fn strs<'a>(batch: &'a RecordBatch, name: &str) -> Strs<'a> {
    Strs(batch.column_by_name(name).and_then(|c| c.as_any().downcast_ref()))
}

impl<'a> Strs<'a> {
    /// The value at `i`, `""` for a null.
    pub fn get(&self, i: usize) -> &'a str {
        self.opt(i).unwrap_or_default()
    }

    /// The value at `i`, `None` for a null.
    pub fn opt(&self, i: usize) -> Option<&'a str> {
        self.0.filter(|c| !c.is_null(i)).map(|c| c.value(i))
    }
}

/// An integer column of a scanned batch, read by row.
pub struct Ints<'a>(Option<&'a Int64Array>);

/// The integer column `name` of `batch`.
pub fn ints<'a>(batch: &'a RecordBatch, name: &str) -> Ints<'a> {
    Ints(batch.column_by_name(name).and_then(|c| c.as_any().downcast_ref()))
}

impl Ints<'_> {
    /// The value at `i`, 0 for a null.
    pub fn get(&self, i: usize) -> i64 {
        self.0.filter(|c| !c.is_null(i)).map(|c| c.value(i)).unwrap_or(0)
    }
}

/// A boolean column of a scanned batch, read by row.
pub struct Bools<'a>(Option<&'a BooleanArray>);

/// The boolean column `name` of `batch`.
pub fn bools<'a>(batch: &'a RecordBatch, name: &str) -> Bools<'a> {
    Bools(batch.column_by_name(name).and_then(|c| c.as_any().downcast_ref()))
}

impl Bools<'_> {
    /// The value at `i`, or `None` when null or absent.
    pub fn opt(&self, i: usize) -> Option<bool> {
        self.0.filter(|c| !c.is_null(i)).map(|c| c.value(i))
    }
}

/// The vector column of a scanned batch, read by row.
pub struct Vectors<'a>(Option<&'a FixedSizeListArray>);

/// The vector column `name` of `batch`.
pub fn vectors<'a>(batch: &'a RecordBatch, name: &str) -> Vectors<'a> {
    Vectors(batch.column_by_name(name).and_then(|c| c.as_any().downcast_ref()))
}

impl Vectors<'_> {
    /// The vector at `i`, `None` for a null or one with a null element.
    pub fn get(&self, i: usize) -> Option<Vec<f32>> {
        let col = self.0.filter(|c| !c.is_null(i))?;
        let value = col.value(i);
        let floats = value.as_any().downcast_ref::<Float32Array>()?;
        if floats.null_count() > 0 {
            return None;
        }
        Some(floats.values().to_vec())
    }
}

/// The score of each row of a batch from [`nearest`] (its distance) or [`full_text`] (its BM25
/// score), in batch order.
pub(crate) fn search_scores(batch: &RecordBatch) -> Result<&[f32]> {
    [DIST_COL, SCORE_COL]
        .into_iter()
        .find_map(|name| batch.column_by_name(name))
        .and_then(|c| c.as_any().downcast_ref::<Float32Array>())
        .filter(|c| c.null_count() == 0)
        .map(|c| c.values().as_ref())
        .context("a search result without scores")
}

/// The row ids of a batch scanned with them.
pub struct RowIds<'a>(&'a UInt64Array);

/// The row ids of `batch`; an error for a batch scanned without them.
pub fn row_ids(batch: &RecordBatch) -> Result<RowIds<'_>> {
    batch
        .column_by_name(ROW_ID)
        .and_then(|c| c.as_any().downcast_ref())
        .map(RowIds)
        .context("a scan without row ids")
}

impl RowIds<'_> {
    /// The row id at `i`.
    pub fn get(&self, i: usize) -> u64 {
        self.0.value(i)
    }
}

/// The `id` of every row of `batches`.
pub fn ids_in(batches: &[RecordBatch]) -> HashSet<String> {
    let mut out = HashSet::new();
    for batch in batches {
        let ids = strs(batch, "id");
        out.extend((0..batch.num_rows()).map(|i| ids.get(i).to_string()));
    }
    out
}

/// The `id` of every row `filter` keeps (all rows for `None`).
pub async fn ids(ds: &Dataset, filter: Option<&str>) -> Result<HashSet<String>> {
    Ok(ids_in(&scan_rows(ds, &["id"], filter, None).await?))
}

/// Every distinct value of `column` among the rows `filter` keeps.
pub async fn distinct(ds: &Dataset, column: &str, filter: Option<&str>) -> Result<HashSet<String>> {
    let mut out = HashSet::new();
    for batch in scan_rows(ds, &[column], filter, None).await? {
        let values = strs(&batch, column);
        out.extend((0..batch.num_rows()).map(|i| values.get(i).to_string()));
    }
    Ok(out)
}

/// Every row's `id`, grouped by its session, in scan order.
pub async fn ids_by_session(ds: &Dataset) -> Result<HashMap<String, Vec<String>>> {
    let mut by_session: HashMap<String, Vec<String>> = HashMap::new();
    for batch in scan_rows(ds, &["id", "session_id"], None, None).await? {
        let (ids, sessions) = (strs(&batch, "id"), strs(&batch, "session_id"));
        for i in 0..batch.num_rows() {
            by_session
                .entry(sessions.get(i).to_string())
                .or_default()
                .push(ids.get(i).to_string());
        }
    }
    Ok(by_session)
}

/// The stamp a row gets when indexing writes it. Its width is fixed, so string order is time order.
pub fn indexed_now() -> String {
    Utc::now().to_rfc3339_opts(SecondsFormat::Micros, true)
}

/// The `indexed_at` stamp of every row `filter` keeps, by `id`.
pub async fn stamps(ds: &Dataset, filter: Option<&str>) -> Result<HashMap<String, Option<String>>> {
    let columns: &[&str] = if has_column(ds, "indexed_at") {
        &["id", "indexed_at"]
    } else {
        &["id"]
    };
    let mut out: HashMap<String, Option<String>> = HashMap::new();
    for batch in scan_rows(ds, columns, filter, None).await? {
        let (ids, stamps) = (strs(&batch, "id"), strs(&batch, "indexed_at"));
        for i in 0..batch.num_rows() {
            let latest = out.entry(ids.get(i).to_string()).or_default();
            if stamps.opt(i) > latest.as_deref() {
                *latest = stamps.opt(i).map(str::to_string);
            }
        }
    }
    Ok(out)
}

/// The [`Chunk`]s of `batches` (all columns), so a memory can be rewritten without its source.
/// The `vector` column is dropped — rewritten rows are re-embedded.
pub fn chunks(batches: &[RecordBatch]) -> Vec<Chunk> {
    let mut out = Vec::new();
    for b in batches {
        let s = |name: &str| strs(b, name);
        let n = |name: &str| ints(b, name);
        let (
            id,
            text,
            session_id,
            workdir,
            turn_uuid,
            parent_uuid,
            ts,
            role,
            block_type,
            tool_name,
            source_path,
            harness,
            repo,
            tool_use_id,
            model,
            cwd,
            indexed_at,
        ) = (
            s("id"),
            s("text"),
            s("session_id"),
            s("workdir"),
            s("turn_uuid"),
            s("parent_uuid"),
            s("ts"),
            s("role"),
            s("block_type"),
            s("tool_name"),
            s("source_path"),
            s("harness"),
            s("repo"),
            s("tool_use_id"),
            s("model"),
            s("cwd"),
            s("indexed_at"),
        );
        let (seq, block_idx, split_idx) = (n("seq"), n("block_idx"), n("split_idx"));
        let is_error = bools(b, "is_error");
        for i in 0..b.num_rows() {
            out.push(Chunk {
                id: id.get(i).to_string(),
                text: text.get(i).to_string(),
                session_id: session_id.get(i).to_string(),
                workdir: workdir.get(i).to_string(),
                turn_uuid: turn_uuid.get(i).to_string(),
                parent_uuid: parent_uuid.opt(i).map(str::to_string),
                seq: seq.get(i),
                ts: ts.get(i).to_string(),
                role: role.get(i).to_string(),
                block_type: block_type.get(i).to_string(),
                tool_name: tool_name.opt(i).map(str::to_string),
                source_path: source_path.get(i).to_string(),
                block_idx: block_idx.get(i),
                split_idx: split_idx.get(i),
                harness: harness.get(i).to_string(),
                repo: repo.get(i).to_string(),
                tool_use_id: tool_use_id.opt(i).map(str::to_string),
                model: model.opt(i).map(str::to_string),
                is_error: is_error.opt(i),
                cwd: cwd.opt(i).map(str::to_string),
                indexed_at: indexed_at.opt(i).map(str::to_string),
            });
        }
    }
    out
}

/// Every [`Chunk`] of `ds` that `filter` keeps, without reading `vector`. Absent migrated
/// columns read as null.
pub async fn scan_chunks(ds: &Dataset, filter: Option<&str>) -> Result<Vec<Chunk>> {
    let schema = Schema::from(ds.schema());
    let cols: Vec<&str> = schema
        .fields()
        .iter()
        .map(|f| f.name().as_str())
        .filter(|&name| name != "vector")
        .collect();
    Ok(chunks(&scan_rows(ds, &cols, filter, None).await?))
}

// ---- writes -----------------------------------------------------------------------------------

/// Add any columns of `target` that `ds` lacks, filled with nulls across existing fragments.
pub(crate) async fn ensure_columns(ds: &mut Dataset, target: &Schema) -> Result<()> {
    let existing = Schema::from(ds.schema());
    let missing: Vec<Field> = target
        .fields()
        .iter()
        .filter(|f| existing.column_with_name(f.name()).is_none())
        .map(|f| (**f).clone())
        .collect();
    if missing.is_empty() {
        return Ok(());
    }
    Box::pin(ds.add_columns(NewColumnTransform::AllNulls(Arc::new(Schema::new(missing))), None, None))
        .await
        .context("adding missing schema columns")?;
    Ok(())
}

/// Append `batch`'s rows, adding any nullable columns `ds` lacks first.
pub async fn append(ds: &mut Dataset, batch: RecordBatch) -> Result<()> {
    let schema = batch.schema();
    ensure_columns(ds, &schema).await?;
    ds.append(RecordBatchIterator::new([Ok(batch)], schema), None)
        .await
        .context("appending rows")?;
    Ok(())
}

/// Write `batches` into `ds` by `id` in one commit, and delete the rows whose id `gone` holds. A
/// row replaces the rows of its id. An id `batches` hold twice is written once, from its first row:
/// a memory indexed before a block was stored once can hold a turn logged twice.
pub(crate) async fn merge(
    ds: &mut Dataset,
    schema: Arc<Schema>,
    batches: Vec<RecordBatch>,
    gone: &HashSet<String>,
) -> Result<()> {
    ensure_columns(ds, &schema).await?;
    let mut merge = MergeInsertBuilder::try_new(Arc::new(ds.clone()), vec!["id".to_string()])?;
    merge
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::InsertAll)
        .source_dedupe_behavior(SourceDedupeBehavior::FirstSeen);
    if !gone.is_empty() {
        let gone = in_list("id", gone.iter().map(String::as_str));
        merge.when_not_matched_by_source(WhenNotMatchedBySource::delete_if(ds, &gone)?);
    }
    let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema);
    let (merged, _) = merge
        .try_build()?
        .execute_reader(reader)
        .await
        .context("merging rows")?;
    *ds = Arc::try_unwrap(merged).unwrap_or_else(|shared| (*shared).clone());
    Ok(())
}

/// Create the dataset at `uri` holding `batch`'s rows.
pub async fn create(uri: &str, batch: RecordBatch) -> Result<Dataset> {
    let schema = batch.schema();
    Dataset::write(RecordBatchIterator::new([Ok(batch)], schema), uri, None)
        .await
        .context("creating the memory")
}

/// Rewrite the memory at `uri` as `batches`, every row re-stamped with `model`'s schema, in one
/// commit.
pub async fn overwrite(uri: &str, batches: Vec<RecordBatch>, model: EmbeddingModel) -> Result<Dataset> {
    let schema = schema(model);
    let batches = restamped(&schema, batches)?;
    let params = WriteParams {
        mode: WriteMode::Overwrite,
        ..Default::default()
    };
    Dataset::write(
        RecordBatchIterator::new(batches.into_iter().map(Ok), schema),
        uri,
        Some(params),
    )
    .await
    .context("rewriting the memory")
}

/// `batches` carrying `schema` (metadata included), filling any absent nullable columns with nulls.
pub(crate) fn restamped(schema: &Arc<Schema>, batches: Vec<RecordBatch>) -> Result<Vec<RecordBatch>> {
    batches
        .into_iter()
        .map(|b| {
            let n = b.num_rows();
            let cols = schema
                .fields()
                .iter()
                .map(|f| match b.column_by_name(f.name()) {
                    Some(c) => Ok(c.clone()),
                    None if f.is_nullable() => Ok(new_null_array(f.data_type(), n)),
                    None => Err(anyhow!("batch lacks non-nullable column {}", f.name())),
                })
                .collect::<Result<Vec<_>>>()?;
            RecordBatch::try_new(schema.clone(), cols).context("re-stamping rows")
        })
        .collect()
}

/// The rows of `batch` that `keep` accepts, by position.
pub fn keep_rows(batch: &RecordBatch, keep: impl Fn(usize) -> bool) -> Result<RecordBatch> {
    let mask: BooleanArray = (0..batch.num_rows()).map(keep).collect();
    filter_record_batch(batch, &mask).context("filtering rows")
}

/// What a version cleanup freed.
pub struct Reclaimed {
    pub bytes: u64,
    pub versions: u64,
}

/// Delete the versions older than `age` and the files only they reference.
pub async fn delete_versions_before(ds: &Dataset, age: chrono::Duration) -> Result<Reclaimed> {
    let stats = ds
        .cleanup_old_versions(age, None, None)
        .await
        .context("deleting old versions")?;
    Ok(Reclaimed {
        bytes: stats.bytes_removed,
        versions: stats.old_versions,
    })
}

/// lance's default `<column>_idx` names, so an index lance named is refreshed, not rebuilt beside.
pub(crate) const FTS_INDEX: &str = "text_idx";
pub(crate) const VECTOR_INDEX: &str = "vector_idx";

/// Progress from an index build, and a failure of its optional vector index.
#[derive(Debug)]
pub enum IndexBuildEvent {
    Building(&'static str),
    Retokenizing(&'static str),
    MergingFragments(usize),
    MergingDeltas { index: String, deltas: usize },
    VectorIndexFailed(anyhow::Error),
}

const UNSTAMPED: EmbeddingModel = stored("BAAI/bge-small-en-v1.5");

/// A memory from before the model was recorded holds bge-small-en vectors.
pub fn embedding_model(ds: &Dataset) -> Result<EmbeddingModel> {
    stamped_model(&Schema::from(ds.schema()))
}

/// The model a memory's `schema` records, as [`embedding_model`] reads it.
fn stamped_model(schema: &Schema) -> Result<EmbeddingModel> {
    match schema.metadata().get("embedding_model") {
        None => Ok(UNSTAMPED),
        Some(id) => EmbeddingModel::from_id(id)
            .ok_or_else(|| anyhow!("memory built with embedding model {id:?}, which funes does not run")),
    }
}

/// A memory's text counted per language.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Languages {
    /// How many of the memory's rows the counts cover.
    pub rows: u64,
    /// Text blocks per ISO 639-3 code.
    pub counts: BTreeMap<String, u64>,
}

impl Languages {
    /// Count `batch`'s rows in.
    pub fn add(&mut self, batch: &RecordBatch) {
        self.rows += batch.num_rows() as u64;
        count_blocks(&mut self.counts, batch);
    }
}

const LANGUAGES: &str = "languages";

/// The language counts `ds` records, `None` for counts in a shape it cannot read.
pub fn languages(ds: &Dataset) -> Option<Languages> {
    Schema::from(ds.schema())
        .metadata()
        .get(LANGUAGES)
        .and_then(|counts| serde_json::from_str(counts).ok())
}

/// Record `counts` as the memory's language counts.
pub async fn stamp_languages(ds: &mut Dataset, counts: &Languages) -> Result<()> {
    let counts = serde_json::to_string(counts)?;
    ds.update_schema_metadata([(LANGUAGES, counts.as_str())])
        .await
        .context("recording the memory's language counts")?;
    Ok(())
}

fn count_blocks(counts: &mut BTreeMap<String, u64>, batch: &RecordBatch) {
    let (role, block_type, text) = (strs(batch, "role"), strs(batch, "block_type"), strs(batch, "text"));
    let split_idx = ints(batch, "split_idx");
    for i in 0..batch.num_rows() {
        if let Some(code) = chunk::language(role.get(i), block_type.get(i), split_idx.get(i), text.get(i)) {
            *counts.entry(code.to_string()).or_default() += 1;
        }
    }
}

/// The language counts of every row of `ds`.
pub async fn scan_languages(ds: &Dataset) -> Result<Languages> {
    // The only rows `chunk::language` reads, so no other row's text is fetched.
    let filter = "role IN ('user', 'assistant') AND block_type = 'text' AND split_idx = 0";
    let mut counts = BTreeMap::new();
    for batch in scan_rows(ds, &["role", "block_type", "split_idx", "text"], Some(filter), None).await? {
        count_blocks(&mut counts, &batch);
    }
    Ok(Languages {
        rows: count_rows(ds, None).await? as u64,
        counts,
    })
}

/// The text index params of a memory embedded with `model`.
fn fts_params(model: EmbeddingModel) -> InvertedIndexParams {
    let (analyzer, stop_words) = match model {
        EmbeddingModel::BgeSmallEn => ("simple", stop_words::ENGLISH),
        // "simple" splits only on spaces and punctuation, so a Chinese clause would be one token.
        EmbeddingModel::MultilingualE5Small => ("icu", stop_words::MULTILINGUAL),
    };
    InvertedIndexParams::default()
        .base_tokenizer(analyzer.to_string())
        // lance's own lists change between versions.
        .custom_stop_words(Some(stop_words.iter().map(|word| word.to_string()).collect()))
}

/// Build or refresh the required text index and optional vector index.
/// Fewer than 256 non-null vectors cannot train IVF_PQ and use brute-force search.
pub async fn build_indexes(ds: &mut Dataset, on_event: impl Fn(IndexBuildEvent)) -> Result<()> {
    let mut existing = sub_index_counts(ds).await?;
    let fts = fts_params(embedding_model(ds)?);
    if existing.contains_key(FTS_INDEX) && fts_needs_rebuild(ds).await? {
        on_event(IndexBuildEvent::Retokenizing(FTS.label));
        existing.remove(FTS_INDEX); // so it is built whole
    }
    refresh_or_build(ds, &FTS, &existing, &fts, &on_event).await?;
    if let Some(ivf_pq) = ivf_pq_params(ds) {
        let result: Result<()> = async {
            let embedded = ds
                .count_rows(Some("vector IS NOT NULL".into()))
                .await
                .context("counting embedded rows for the vector index")?;
            if embedded < 256 {
                return Ok(());
            }
            refresh_or_build(ds, &VECTOR, &existing, &ivf_pq, &on_event).await
        }
        .await;
        if let Err(error) = result {
            on_event(IndexBuildEvent::VectorIndexFailed(error));
        }
    }
    Ok(())
}

/// One of the two indexes a memory carries.
struct IndexSpec {
    name: &'static str,
    column: &'static str,
    index_type: IndexType,
    label: &'static str,
}

const FTS: IndexSpec = IndexSpec {
    name: FTS_INDEX,
    column: "text",
    index_type: IndexType::Inverted,
    label: "text search index",
};

const VECTOR: IndexSpec = IndexSpec {
    name: VECTOR_INDEX,
    column: "vector",
    index_type: IndexType::Vector,
    label: "vector index",
};

/// Refresh `index` if `existing` lists it, else build it whole with `params`. A refresh that fails,
/// or leaves rows out, also builds it whole, so those rows don't stay unindexed.
async fn refresh_or_build(
    ds: &mut Dataset,
    index: &IndexSpec,
    existing: &BTreeMap<String, usize>,
    params: &dyn IndexParams,
    on_event: impl Fn(IndexBuildEvent),
) -> Result<()> {
    if let Some(&subs) = existing.get(index.name) {
        // When lance cannot open one of the index's segments, it skips the refresh and still
        // returns Ok, so only an index that now covers every fragment was refreshed.
        if optimize_index(ds, index.name, subs, &on_event).await.is_ok()
            && ds.unindexed_fragments(index.name).await.is_ok_and(|f| f.is_empty())
        {
            return Ok(());
        }
    }
    on_event(IndexBuildEvent::Building(index.label));
    ds.create_index(
        &[index.column],
        index.index_type,
        Some(index.name.to_string()),
        params,
        true,
    )
    .await
    .with_context(|| format!("building the {}", index.label))?;
    Ok(())
}

/// Whether any fragments lack text-search index coverage.
pub(crate) async fn fts_needs_refresh(ds: &Dataset) -> Result<bool> {
    Ok(!ds
        .unindexed_fragments(FTS_INDEX)
        .await
        .context("checking text search index coverage")?
        .is_empty())
}

/// Whether the text index must be built whole.
pub(crate) async fn fts_needs_rebuild(ds: &Dataset) -> Result<bool> {
    let indices = ds.load_indices().await.context("listing the indexes")?;
    for segment in indices.iter().filter(|i| i.name == FTS_INDEX) {
        // A segment that leaves its stop words to lance doesn't record which list tokenized its rows.
        let named = stored_fts_params(ds, segment)
            .await
            .is_ok_and(|stored| names_stop_words(&stored));
        // Any named list will do: two funes versions sharing a memory would rebuild it in turn.
        if !named {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Whether `params` name their stop words, rather than leave them to lance's list for their language.
fn names_stop_words(params: &InvertedIndexParams) -> bool {
    !params.same_tokenization(&params.clone().custom_stop_words(None))
}

/// The params lance stored with a text index segment.
async fn stored_fts_params(ds: &Dataset, segment: &IndexMetadata) -> Result<InvertedIndexParams> {
    let store = LanceIndexStore::from_dataset_for_existing(ds, segment).await?;
    // Opening the segment would also load the token dictionary of every partition.
    let metadata = store.open_index_file(METADATA_FILE).await?;
    let params = metadata
        .schema()
        .metadata
        .get("params")
        .context("a text index segment without its params")?;
    Ok(serde_json::from_str(params)?)
}

/// Fold an index's delta sub-indexes back into one once this many pile up. Queries fan out across
/// every delta (and per-segment BM25 stats drift), so the pile must stay bounded. Only the deltas
/// are merged — the base is never re-read, which would be the full-index rewrite [`optimize_index`]
/// exists to avoid.
pub(crate) const MERGE_DELTAS: usize = 8;

/// Sub-index count per index name (the base plus its deltas, which share the index's name), from
/// the index metadata alone: `index_statistics` can write a stats migration.
pub(crate) async fn sub_index_counts(ds: &Dataset) -> Result<BTreeMap<String, usize>> {
    let indices = ds.load_indices().await.context("listing the indexes")?;
    let mut counts = BTreeMap::new();
    for idx in indices.iter() {
        *counts.entry(idx.name.clone()).or_default() += 1;
    }
    Ok(counts)
}

/// Add a delta sub-index over the rows appended since `name` was last built, or at
/// [`MERGE_DELTAS`] deltas merge them into one, sparing the base. `subs` is base + deltas.
/// `on_event` gets [`IndexBuildEvent::MergingDeltas`] before a merge.
pub(crate) async fn optimize_index(
    ds: &mut Dataset,
    name: &str,
    subs: usize,
    on_event: impl Fn(IndexBuildEvent),
) -> Result<()> {
    let deltas = subs.saturating_sub(1);
    let opts = if deltas >= MERGE_DELTAS {
        on_event(IndexBuildEvent::MergingDeltas {
            index: name.to_string(),
            deltas,
        });
        OptimizeOptions::merge(deltas)
    } else {
        OptimizeOptions::append()
    };
    ds.optimize_indices(&opts.index_names(vec![name.to_string()]))
        .await
        .with_context(|| format!("optimizing {name}"))?;
    Ok(())
}

/// Rows per fragment a compaction writes. A remote read fetches whole data files, so a fragment
/// stays a few MB.
const FRAGMENT_ROWS: usize = 4096;

/// Past this many indexed fragments under [`FRAGMENT_ROWS`] rows, a compaction rewrites every
/// fragment. A recall pays about 0.5 ms per fragment.
const MAX_SMALL_FRAGMENTS: usize = 256;

/// Merge the fragments no index covers yet, or all of them past [`MAX_SMALL_FRAGMENTS`]. Rewriting
/// an indexed fragment rewrites every index covering it.
pub(crate) async fn compact_fragments(ds: &mut Dataset, on_event: impl Fn(IndexBuildEvent)) -> Result<()> {
    compact_fragments_past(ds, MAX_SMALL_FRAGMENTS, on_event).await
}

/// How many fragments [`compact_fragments`] would merge.
pub(crate) async fn fragments_to_compact(ds: &Dataset) -> Result<usize> {
    let options = compaction_options(ds, MAX_SMALL_FRAGMENTS).await?;
    planned_fragments(ds, &options).await
}

/// [`compact_fragments`], rewriting every fragment past `max_small` small indexed ones.
async fn compact_fragments_past(ds: &mut Dataset, max_small: usize, on_event: impl Fn(IndexBuildEvent)) -> Result<()> {
    let options = compaction_options(ds, max_small).await?;
    let fragments = planned_fragments(ds, &options).await?;
    if fragments == 0 {
        return Ok(());
    }
    on_event(IndexBuildEvent::MergingFragments(fragments));
    compact_files(ds, options, None)
        .await
        .context("compacting the fragments")?;
    Ok(())
}

async fn planned_fragments(ds: &Dataset, options: &CompactionOptions) -> Result<usize> {
    let plan = plan_compaction(ds, options).await.context("planning the compaction")?;
    Ok(plan.tasks.iter().map(|task| task.fragments.len()).sum())
}

async fn compaction_options(ds: &Dataset, max_small: usize) -> Result<CompactionOptions> {
    let indices = ds.load_indices().await.context("listing the indexes")?;
    let indexed: Vec<_> = ds
        .get_fragments()
        .into_iter()
        .filter(|f| {
            let id = f.id() as u32;
            indices
                .iter()
                .any(|idx| idx.fragment_bitmap.as_ref().is_none_or(|b| b.contains(id)))
        })
        .collect();
    let small = indexed
        .iter()
        .filter(|f| f.metadata().physical_rows.unwrap_or(0) < FRAGMENT_ROWS)
        .count();
    let excluded_fragment_ids = if small > max_small {
        Vec::new()
    } else {
        indexed.iter().map(|f| f.id() as u32).collect()
    };
    // Only fragments under FRAGMENT_ROWS merge, so a compaction writes no more fragments than it
    // reads.
    Ok(CompactionOptions {
        target_rows_per_fragment: FRAGMENT_ROWS,
        excluded_fragment_ids,
        materialize_deletions: false,
        max_overlays_per_fragment: None,
        ..Default::default()
    })
}

/// Delete every version but the current one, and the files no version references. Needs the memory
/// lock: without it, those files may belong to a write still in progress.
pub(crate) async fn delete_old_versions(ds: &Dataset) -> Result<()> {
    ds.cleanup_old_versions(chrono::Duration::zero(), Some(true), None)
        .await
        .context("deleting the old versions")?;
    Ok(())
}

/// IVF_PQ parameters sized from the `vector` column's dimension (matching lancedb's defaults).
/// `None` if there is no fixed-size `vector` column.
fn ivf_pq_params(ds: &Dataset) -> Option<VectorIndexParams> {
    let arrow = arrow_schema::Schema::from(ds.schema());
    let arrow_schema::DataType::FixedSizeList(_, dim) = arrow.field_with_name("vector").ok()?.data_type() else {
        return None;
    };
    let dim = *dim as usize;
    let num_sub_vectors = if dim.is_multiple_of(16) {
        dim / 16
    } else if dim.is_multiple_of(8) {
        dim / 8
    } else {
        1
    };
    let mut pq = PQBuildParams::new(num_sub_vectors, 8);
    pq.max_iters = 50;
    Some(VectorIndexParams::with_ivf_pq_params(
        MetricType::L2,
        IvfBuildParams::default(),
        pq,
    ))
}

pub(crate) async fn create_empty(uri: &str, model: EmbeddingModel) -> Result<Dataset> {
    create(uri, build_batch(model, &[], None)?).await
}

/// The table schema (column order is load-bearing for Lance).
pub(crate) fn schema(model: EmbeddingModel) -> Arc<Schema> {
    let utf8 = |name: &str| Field::new(name, DataType::Utf8, true);
    let i64f = |name: &str| Field::new(name, DataType::Int64, true);
    Arc::new(Schema::new_with_metadata(
        vec![
            utf8("id"),
            utf8("text"),
            utf8("session_id"),
            utf8("workdir"),
            utf8("turn_uuid"),
            utf8("parent_uuid"),
            i64f("seq"),
            utf8("ts"),
            utf8("role"),
            utf8("block_type"),
            utf8("tool_name"),
            utf8("source_path"),
            i64f("block_idx"),
            i64f("split_idx"),
            Field::new(
                "vector",
                DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), DIM),
                true,
            ),
            // After `vector`: `add_columns` appends a migrated column at the end, so a
            // freshly-built memory must match that order (the tripwire test pins it). `harness`
            // came first, then `repo` — each appended in turn.
            utf8("harness"),
            utf8("repo"),
            utf8("tool_use_id"),
            utf8("model"),
            Field::new("is_error", DataType::Boolean, true),
            utf8("cwd"),
            utf8("indexed_at"),
        ],
        HashMap::from([("embedding_model".to_string(), model.id().to_string())]),
    ))
}

/// `None` writes every row with a null `vector`.
pub(crate) fn build_batch(
    model: EmbeddingModel,
    chunks: &[chunk::Chunk],
    vectors: Option<&[Vec<f32>]>,
) -> Result<RecordBatch> {
    let s = |f: &dyn Fn(&chunk::Chunk) -> Option<String>| -> StringArray { chunks.iter().map(f).collect() };
    let i = |f: &dyn Fn(&chunk::Chunk) -> i64| -> Int64Array { chunks.iter().map(|c| Some(f(c))).collect() };
    let b = |f: &dyn Fn(&chunk::Chunk) -> Option<bool>| -> BooleanArray { chunks.iter().map(f).collect() };
    let vector = match vectors {
        Some(vectors) => vector_array(vectors),
        None => FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(
            chunks.iter().map(|_| None::<Vec<Option<f32>>>),
            DIM,
        ),
    };
    Ok(RecordBatch::try_new(
        schema(model),
        vec![
            Arc::new(s(&|c| Some(c.id.clone()))),
            Arc::new(s(&|c| Some(c.text.clone()))),
            Arc::new(s(&|c| Some(c.session_id.clone()))),
            Arc::new(s(&|c| Some(c.workdir.clone()))),
            Arc::new(s(&|c| Some(c.turn_uuid.clone()))),
            Arc::new(s(&|c| c.parent_uuid.clone())),
            Arc::new(i(&|c| c.seq)),
            Arc::new(s(&|c| Some(c.ts.clone()))),
            Arc::new(s(&|c| Some(c.role.clone()))),
            Arc::new(s(&|c| Some(c.block_type.clone()))),
            Arc::new(s(&|c| c.tool_name.clone())),
            Arc::new(s(&|c| Some(c.source_path.clone()))),
            Arc::new(i(&|c| c.block_idx)),
            Arc::new(i(&|c| c.split_idx)),
            Arc::new(vector),
            Arc::new(s(&|c| Some(c.harness.clone()))),
            Arc::new(s(&|c| Some(c.repo.clone()))),
            Arc::new(s(&|c| c.tool_use_id.clone())),
            Arc::new(s(&|c| c.model.clone())),
            Arc::new(b(&|c| c.is_error)),
            Arc::new(s(&|c| c.cwd.clone())),
            Arc::new(s(&|c| c.indexed_at.clone())),
        ],
    )?)
}

fn vector_array(vectors: &[Vec<f32>]) -> FixedSizeListArray {
    FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(
        vectors
            .iter()
            .map(|v| Some(v.iter().map(|&x| Some(x)).collect::<Vec<_>>())),
        DIM,
    )
}

/// Fill the vectors of rows written unembedded, in place: `RewriteColumns` rewrites only the vector
/// column of the touched fragments, so no row moves. Fail-closed on an id the dataset doesn't hold —
/// that is a lost row, not a no-op.
pub(crate) async fn fill_vectors(ds: &Dataset, ids: &[&str], vectors: &[Vec<f32>]) -> Result<Dataset> {
    let fields = Schema::from(ds.schema());
    let source_schema = Arc::new(Schema::new(vec![
        fields.field_with_name("id")?.clone(),
        fields.field_with_name("vector")?.clone(),
    ]));
    let source = RecordBatch::try_new(
        source_schema.clone(),
        vec![
            Arc::new(StringArray::from(ids.to_vec())),
            Arc::new(vector_array(vectors)),
        ],
    )?;
    let reader = RecordBatchIterator::new(vec![Ok(source)], source_schema);
    let (ds, stats) = MergeInsertBuilder::try_new(Arc::new(ds.clone()), vec!["id".to_string()])?
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::DoNothing)
        .write_mode(MergeInsertWriteMode::RewriteColumns)
        .try_build()?
        .execute_reader(reader)
        .await
        .context("filling vectors")?;
    if stats.num_updated_rows != ids.len() as u64 {
        anyhow::bail!(
            "filled {} vector(s) but {} were given — the memory has lost the other rows",
            stats.num_updated_rows,
            ids.len()
        );
    }
    Ok(Arc::try_unwrap(ds).unwrap_or_else(|shared| (*shared).clone()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_filter_literal_doubles_its_quotes() {
        assert_eq!(quoted("o'brien"), "'o''brien'");
        assert_eq!(eq("role", "user"), "role = 'user'");
        assert_eq!(in_list("harness", ["claude", "pi"]), "harness IN ('claude', 'pi')");
    }
    use crate::traces::{Block, Turn, FORMAT_VERSION};
    use arrow_array::RecordBatchIterator;
    use lance::dataset::transaction::{Operation, Transaction};
    use lance::dataset::{CommitBuilder, WriteParams};
    use lance_index::metrics::NoOpMetricsCollector;
    use lance_index::progress::NoopIndexBuildProgress;
    use lance_index::scalar::inverted::InvertedIndex;
    use lance_index::scalar::FullTextSearchQuery;
    use std::cell::RefCell;

    /// `n` one-block turns with distinct text, so each is its own chunk.
    fn turns(from: usize, n: usize) -> Vec<Turn> {
        (from..from + n)
            .map(|i| Turn {
                format: FORMAT_VERSION,
                session_id: "sess".into(),
                cwd: None,
                workdir: "proj".into(),
                turn_uuid: format!("turn{i}"),
                parent_uuid: None,
                seq: i as i64,
                ts: "2026-01-01T00:00:00Z".into(),
                role: "assistant".into(),
                model: None,
                blocks: vec![Block {
                    block_type: "text".into(),
                    text: format!("turn {i} about parsing transcripts and lance indexing"),
                    tool_name: None,
                    tool_use_id: None,
                    is_error: None,
                }],
                source_path: "/x.jsonl".into(),
                harness: "claude_code".into(),
            })
            .collect()
    }

    /// Pseudo-random vectors: IVF_PQ can't train on identical ones.
    fn vectors(n: usize) -> Vec<Vec<f32>> {
        let mut seed = 0x9e37_79b9u32;
        (0..n)
            .map(|_| {
                (0..DIM)
                    .map(|_| {
                        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                        (seed >> 8) as f32 / (1u32 << 24) as f32
                    })
                    .collect()
            })
            .collect()
    }

    fn embedded(turns: &[Turn]) -> RecordBatch {
        let chunks = chunk::chunks_from_turns(turns, true);
        build_batch(model::ENGLISH, &chunks, Some(&vectors(chunks.len()))).unwrap()
    }

    fn reader(batch: RecordBatch) -> impl arrow_array::RecordBatchReader + Send + 'static {
        RecordBatchIterator::new(vec![Ok(batch)], schema(model::ENGLISH))
    }

    /// Enough rows to train IVF_PQ (lance wants 256 per PQ codebook).
    const TRAINABLE: usize = 300;

    #[tokio::test]
    async fn build_indexes_reports_an_fts_creation_failure() {
        let dir = tempfile::tempdir().unwrap();
        let uri = table_uri(dir.path());
        let schema = Arc::new(Schema::new(vec![Field::new("text", DataType::Int64, false)]));
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(Int64Array::from(vec![1]))]).unwrap();
        let mut ds = Dataset::write(RecordBatchIterator::new([Ok(batch)], schema), &uri, None)
            .await
            .unwrap();

        let err = build_indexes(&mut ds, |_| {}).await.unwrap_err();
        assert!(err.to_string().contains("building the text search index"), "{err:#}");
        assert!(sub_index_counts(&ds).await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn fts_coverage_detects_rows_left_by_an_unfinished_finalization() {
        let dir = tempfile::tempdir().unwrap();
        let uri = table_uri(dir.path());
        let chunks = chunk::chunks_from_turns(&turns(0, 2), true);
        let mut ds = Dataset::write(
            reader(build_batch(model::ENGLISH, &chunks[..1], None).unwrap()),
            &uri,
            None,
        )
        .await
        .unwrap();
        assert!(fts_needs_refresh(&ds).await.unwrap(), "no FTS index was committed");
        build_indexes(&mut ds, |_| {}).await.unwrap();
        assert!(!fts_needs_refresh(&ds).await.unwrap());

        ds.append(reader(build_batch(model::ENGLISH, &chunks[1..], None).unwrap()), None)
            .await
            .unwrap();
        assert!(
            fts_needs_refresh(&ds).await.unwrap(),
            "the appended row still needs FTS"
        );
        build_indexes(&mut ds, |_| {}).await.unwrap();
        assert!(!fts_needs_refresh(&ds).await.unwrap());

        let version = ds.version().version;
        build_indexes(&mut ds, |event| {
            assert!(
                !matches!(event, IndexBuildEvent::Building(_)),
                "a current index must not be rebuilt"
            );
        })
        .await
        .unwrap();
        assert_eq!(ds.version().version, version, "a current index adds no version");
    }

    #[tokio::test]
    async fn vector_training_threshold_counts_embedded_rows() {
        let dir = tempfile::tempdir().unwrap();
        let uri = table_uri(dir.path());
        let mut ds = Dataset::write(reader(embedded(&turns(0, 255))), &uri, None)
            .await
            .unwrap();
        let pending = chunk::chunks_from_turns(&turns(255, 3), true);
        ds.append(reader(build_batch(model::ENGLISH, &pending, None).unwrap()), None)
            .await
            .unwrap();

        let events = RefCell::new(Vec::new());
        build_indexes(&mut ds, |event| events.borrow_mut().push(event))
            .await
            .unwrap();
        assert!(matches!(
            events.borrow().as_slice(),
            [IndexBuildEvent::Building("text search index")]
        ));
        let indexes = sub_index_counts(&ds).await.unwrap();
        assert_eq!(indexes[FTS_INDEX], 1);
        assert!(
            !indexes.contains_key(VECTOR_INDEX),
            "258 total rows include only 255 vectors"
        );

        let vector = vectors(256).pop().unwrap();
        ds = fill_vectors(&ds, &[pending[0].id.as_str()], &[vector]).await.unwrap();
        build_indexes(&mut ds, |_| {}).await.unwrap();
        assert_eq!(ds.count_rows(Some("vector IS NOT NULL".into())).await.unwrap(), 256);
        assert_eq!(ds.count_rows(Some("vector IS NULL".into())).await.unwrap(), 2);
        assert_eq!(sub_index_counts(&ds).await.unwrap()[VECTOR_INDEX], 1);
    }

    #[tokio::test]
    async fn nearest_measures_distances_on_the_stored_vectors() {
        let dir = tempfile::tempdir().unwrap();
        let uri = table_uri(dir.path());
        // Far more rows than a PQ codebook's 256 centroids, so the codes can't hold the vectors exactly.
        let n = 2000;
        let mut ds = Dataset::write(reader(embedded(&turns(0, n))), &uri, None)
            .await
            .unwrap();
        build_indexes(&mut ds, |_| {}).await.unwrap();
        assert_eq!(sub_index_counts(&ds).await.unwrap()[VECTOR_INDEX], 1);

        let batches = nearest(&ds, &vectors(n)[7], 10, None, &["turn_uuid"]).await.unwrap();
        let distance = batches[0]
            .column_by_name("_distance")
            .and_then(|c| c.as_any().downcast_ref::<Float32Array>())
            .unwrap()
            .value(0);
        assert_eq!(strs(&batches[0], "turn_uuid").get(0), "turn7");
        assert_eq!(distance, 0.0, "measured on the PQ codes instead of the stored vector");
    }

    #[tokio::test]
    async fn nearest_probes_every_partition_of_the_vector_index() {
        let dir = tempfile::tempdir().unwrap();
        let uri = table_uri(dir.path());
        let n = 4096;
        let mut ds = Dataset::write(reader(embedded(&turns(0, n))), &uri, None)
            .await
            .unwrap();
        // More partitions than the 38 lance's adaptive default probes first at a limit of 30.
        let params = VectorIndexParams::ivf_flat(64, MetricType::L2);
        ds.create_index(&["vector"], IndexType::Vector, Some(VECTOR_INDEX.into()), &params, true)
            .await
            .unwrap();

        let mut rows = vectors(n + 1);
        let query = rows.pop().unwrap();
        let mut by_distance: Vec<(f32, usize)> = rows
            .iter()
            .enumerate()
            .map(|(i, v)| (v.iter().zip(&query).map(|(a, b)| (a - b) * (a - b)).sum(), i))
            .collect();
        by_distance.sort_by(|a, b| a.0.total_cmp(&b.0));
        let exact: HashSet<String> = by_distance[..30].iter().map(|(_, i)| format!("turn{i}")).collect();

        let batches = nearest(&ds, &query, 30, None, &["turn_uuid"]).await.unwrap();
        let found = batches
            .iter()
            .flat_map(|b| (0..b.num_rows()).map(move |i| strs(b, "turn_uuid").get(i).to_string()))
            .filter(|id| exact.contains(id))
            .count();
        // With no quantization, probing every partition finds the exact nearest rows.
        assert_eq!(found, 30, "{found} of the 30 nearest rows found");
    }

    #[tokio::test]
    async fn build_indexes_refreshes_an_existing_index_instead_of_rebuilding_it() {
        let dir = tempfile::tempdir().unwrap();
        let uri = table_uri(dir.path());
        let mut ds = Dataset::write(
            reader(embedded(&turns(0, TRAINABLE))),
            &uri,
            Some(WriteParams::default()),
        )
        .await
        .unwrap();
        build_indexes(&mut ds, |_| {}).await.unwrap();
        let built = sub_index_counts(&ds).await.unwrap();
        assert_eq!(built[FTS_INDEX], 1);
        assert_eq!(built[VECTOR_INDEX], 1, "300 rows train an IVF_PQ index");
        let base: Vec<_> = ds.load_indices().await.unwrap().iter().map(|i| i.uuid).collect();
        assert_eq!(base.len(), 2);

        let appended = embedded(&turns(TRAINABLE, 4));
        let probe = appended
            .column_by_name("vector")
            .unwrap()
            .as_any()
            .downcast_ref::<FixedSizeListArray>()
            .unwrap()
            .value(0);
        ds.append(reader(appended), None).await.unwrap();
        let pending = chunk::chunks_from_turns(&turns(TRAINABLE + 4, 1), true);
        ds.append(reader(build_batch(model::ENGLISH, &pending, None).unwrap()), None)
            .await
            .unwrap();
        build_indexes(&mut ds, |event| {
            if let IndexBuildEvent::Building(phase) = event {
                panic!("built {phase} whole instead of refreshing it");
            }
        })
        .await
        .unwrap();
        let refreshed = sub_index_counts(&ds).await.unwrap();
        assert_eq!(refreshed[FTS_INDEX], 2, "one delta over the appended rows");
        assert_eq!(refreshed[VECTOR_INDEX], 2);
        let after = ds.load_indices().await.unwrap();
        for uuid in base {
            assert!(after.iter().any(|i| i.uuid == uuid), "base index {uuid} was rebuilt");
        }

        // fast_search reads the indexes alone, so a hit proves the delta covers the appended rows.
        let first = format!("turn{TRAINABLE}");
        let mut fts = ds.scan();
        fts.full_text_search(FullTextSearchQuery::new(TRAINABLE.to_string()))
            .unwrap()
            .fast_search();
        assert!(turn_uuids(fts).await.contains(&first), "FTS misses the appended rows");
        let mut ann = ds.scan();
        ann.nearest("vector", probe.as_ref(), 10)
            .unwrap()
            .refine(10)
            .fast_search();
        assert!(
            turn_uuids(ann).await.contains(&first),
            "the vector index misses the appended rows"
        );

        let text_indexes: Vec<_> = after
            .iter()
            .filter(|i| i.name == FTS_INDEX)
            .map(|i| (i.uuid, i.fragment_bitmap.clone()))
            .collect();
        assert!(ds.unindexed_fragments(VECTOR_INDEX).await.unwrap().is_empty());
        ds = fill_vectors(&ds, &[pending[0].id.as_str()], &[vec![0.5; DIM as usize]])
            .await
            .unwrap();
        assert_eq!(ds.count_rows(None).await.unwrap(), TRAINABLE + 5, "a fill adds no rows");
        assert!(!fts_needs_refresh(&ds).await.unwrap(), "filling vectors preserves FTS");
        assert_eq!(ds.unindexed_fragments(VECTOR_INDEX).await.unwrap().len(), 1);

        build_indexes(&mut ds, |event| {
            if let IndexBuildEvent::Building(phase) = event {
                panic!("built {phase} whole after only filling vectors");
            }
        })
        .await
        .unwrap();
        assert!(ds.unindexed_fragments(VECTOR_INDEX).await.unwrap().is_empty());
        let refreshed_text: Vec<_> = ds
            .load_indices()
            .await
            .unwrap()
            .iter()
            .filter(|i| i.name == FTS_INDEX)
            .map(|i| (i.uuid, i.fragment_bitmap.clone()))
            .collect();
        assert_eq!(
            refreshed_text, text_indexes,
            "filling vectors preserves every FTS segment"
        );
    }

    /// Two indexed fragments of the same index set, then three unindexed ones.
    async fn indexed_then_appended(dir: &std::path::Path) -> Dataset {
        let params = WriteParams {
            max_rows_per_file: TRAINABLE / 2,
            ..Default::default()
        };
        let uri = table_uri(dir);
        let mut ds = Dataset::write(reader(embedded(&turns(0, TRAINABLE))), &uri, Some(params))
            .await
            .unwrap();
        build_indexes(&mut ds, |_| {}).await.unwrap();
        for i in 0..3 {
            ds.append(reader(embedded(&turns(TRAINABLE + i, 1))), None)
                .await
                .unwrap();
        }
        assert_eq!(ds.get_fragments().len(), 5);
        ds
    }

    fn fragment_ids(ds: &Dataset) -> Vec<usize> {
        ds.get_fragments().iter().map(|f| f.id()).collect()
    }

    #[tokio::test]
    async fn max_unindexed_rows_counts_the_live_rows_the_indexes_miss() {
        let dir = tempfile::tempdir().unwrap();
        let mut ds = indexed_then_appended(dir.path()).await;
        assert_eq!(max_unindexed_rows(&ds).await, 3);

        // A deleted row is never searched, so it is not owed an index.
        ds.append(reader(embedded(&turns(TRAINABLE + 3, 2))), None)
            .await
            .unwrap();
        assert_eq!(max_unindexed_rows(&ds).await, 5);
        ds.delete(&eq("turn_uuid", &format!("turn{}", TRAINABLE + 3)))
            .await
            .unwrap();
        assert_eq!(ds.get_fragments().len(), 6, "the fragment keeps its other row");
        assert_eq!(max_unindexed_rows(&ds).await, 4);
        for name in [VECTOR_INDEX, FTS_INDEX] {
            let stats: serde_json::Value = serde_json::from_str(&ds.index_statistics(name).await.unwrap()).unwrap();
            assert_eq!(
                stats["num_unindexed_rows"].as_u64(),
                Some(4),
                "lance's own count for {name}"
            );
        }

        build_indexes(&mut ds, |_| {}).await.unwrap();
        assert_eq!(max_unindexed_rows(&ds).await, 0);
    }

    #[tokio::test]
    async fn compact_fragments_merges_only_the_unindexed_fragments() {
        let dir = tempfile::tempdir().unwrap();
        let mut ds = indexed_then_appended(dir.path()).await;
        let indexes: Vec<_> = ds.load_indices().await.unwrap().iter().map(|i| i.uuid).collect();

        let merging = RefCell::new(Vec::new());
        compact_fragments(&mut ds, |event| {
            if let IndexBuildEvent::MergingFragments(n) = event {
                merging.borrow_mut().push(n);
            }
        })
        .await
        .unwrap();

        assert_eq!(merging.into_inner(), [3], "the merge is announced once, with its size");
        let ids = fragment_ids(&ds);
        assert_eq!(ids.len(), 3, "the three appended fragments become one: {ids:?}");
        assert_eq!(ids[..2], [0, 1], "the indexed fragments are left alone");
        let after: Vec<_> = ds.load_indices().await.unwrap().iter().map(|i| i.uuid).collect();
        assert_eq!(after, indexes, "no index is rewritten");
        assert_eq!(ds.count_rows(None).await.unwrap(), TRAINABLE + 3);
    }

    #[tokio::test]
    async fn compact_fragments_leaves_a_large_fragment_with_deletions_alone() {
        let dir = tempfile::tempdir().unwrap();
        let uri = table_uri(dir.path());
        let schema = Arc::new(Schema::new(vec![Field::new("text", DataType::Utf8, false)]));
        let text: Vec<String> = (0..3 * FRAGMENT_ROWS).map(|i| format!("row {i}")).collect();
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(StringArray::from(text))]).unwrap();
        let mut ds = Dataset::write(RecordBatchIterator::new([Ok(batch)], schema), &uri, None)
            .await
            .unwrap();
        ds.delete("text LIKE 'row 1%'").await.unwrap();

        assert_eq!(fragments_to_compact(&ds).await.unwrap(), 0);
    }

    #[tokio::test]
    async fn compact_fragments_rewrites_every_fragment_past_the_small_fragment_limit() {
        let dir = tempfile::tempdir().unwrap();
        let mut ds = indexed_then_appended(dir.path()).await;

        compact_fragments_past(&mut ds, 0, |_| {}).await.unwrap();

        let ids = fragment_ids(&ds);
        assert_eq!(ids.len(), 2, "one fragment per index set: {ids:?}");
        assert!(!ids.contains(&0), "the indexed fragments are rewritten too");
        let mut fts = ds.scan();
        fts.full_text_search(FullTextSearchQuery::new("7".to_string()))
            .unwrap()
            .fast_search();
        assert!(
            turn_uuids(fts).await.contains(&"turn7".to_string()),
            "the index follows the rewritten fragments"
        );
    }

    #[tokio::test]
    async fn an_e5_memory_indexes_chinese_words() {
        let mut zh = turns(0, 1);
        zh[0].blocks[0].text = "我们修改了向量索引的构建方式".into();
        let chunks = chunk::chunks_from_turns(&zh, true);
        for (model, found) in [(model::ENGLISH, false), (EmbeddingModel::MultilingualE5Small, true)] {
            let dir = tempfile::tempdir().unwrap();
            let uri = table_uri(dir.path());
            let batch = build_batch(model, &chunks, None).unwrap();
            let mut ds = Dataset::write(RecordBatchIterator::new(vec![Ok(batch)], schema(model)), &uri, None)
                .await
                .unwrap();
            build_indexes(&mut ds, |_| {}).await.unwrap();
            let mut fts = ds.scan();
            fts.full_text_search(FullTextSearchQuery::new("向量".to_string()))
                .unwrap();
            assert_eq!(!turn_uuids(fts).await.is_empty(), found, "{}", model.id());
        }
    }

    /// `n` chunks, one per turn, each saying "this does not parse".
    fn negated(n: usize) -> Vec<Chunk> {
        let mut negated = turns(0, n);
        for turn in &mut negated {
            turn.blocks[0].text = "this does not parse".into();
        }
        chunk::chunks_from_turns(&negated, true)
    }

    /// How many rows a full-text search for `query` finds.
    async fn text_hits(ds: &Dataset, query: &str) -> usize {
        let mut fts = ds.scan();
        fts.full_text_search(FullTextSearchQuery::new(query.to_string()))
            .unwrap();
        turn_uuids(fts).await.len()
    }

    #[tokio::test]
    async fn a_memory_drops_the_stop_words_it_names_in_every_segment() {
        let chunks = negated(2);
        for (model, named) in [
            (model::ENGLISH, stop_words::ENGLISH),
            (model::MULTILINGUAL, stop_words::MULTILINGUAL),
        ] {
            let dir = tempfile::tempdir().unwrap();
            let first = build_batch(model, &chunks[..1], None).unwrap();
            let mut ds = create(&table_uri(dir.path()), first).await.unwrap();
            build_indexes(&mut ds, |_| {}).await.unwrap();
            append(&mut ds, build_batch(model, &chunks[1..], None).unwrap())
                .await
                .unwrap();
            build_indexes(&mut ds, |event| {
                if let IndexBuildEvent::Building(phase) = event {
                    panic!("built {phase} whole instead of refreshing it");
                }
            })
            .await
            .unwrap();

            let segments: Vec<_> = ds
                .load_indices()
                .await
                .unwrap()
                .iter()
                .filter(|i| i.name == FTS_INDEX)
                .map(|i| i.uuid)
                .collect();
            assert_eq!(segments.len(), 2, "{}: a base and a delta", model.id());
            // lance keeps the list private: it is read from the params' JSON.
            let pinned = serde_json::json!(named);
            for uuid in segments {
                let index = ds
                    .open_scalar_index("text", &uuid, &NoOpMetricsCollector)
                    .await
                    .unwrap();
                let params = index.as_any().downcast_ref::<InvertedIndex>().unwrap().params();
                let stored = serde_json::to_value(params).unwrap();
                assert_eq!(stored["custom_stop_words"], pinned, "{}: segment {uuid}", model.id());
            }
            // "not" is a stop word in funes's lists and not in lance 15's own.
            for (query, hits) in [("not", 0), ("parse", 2)] {
                assert_eq!(text_hits(&ds, query).await, hits, "{}: {query}", model.id());
            }
        }
    }

    /// The text index params of a funes that left the stop words to lance.
    fn older_fts_params(model: EmbeddingModel) -> InvertedIndexParams {
        match model {
            EmbeddingModel::BgeSmallEn => InvertedIndexParams::default(),
            EmbeddingModel::MultilingualE5Small => InvertedIndexParams::default().base_tokenizer("icu".into()),
        }
    }

    #[tokio::test]
    async fn build_indexes_rebuilds_a_text_index_that_leaves_its_stop_words_to_lance() {
        let chunks = negated(2);
        for model in [model::ENGLISH, model::MULTILINGUAL] {
            let dir = tempfile::tempdir().unwrap();
            let first = build_batch(model, &chunks[..1], None).unwrap();
            let mut ds = create(&table_uri(dir.path()), first).await.unwrap();
            ds.create_index(
                &["text"],
                IndexType::Inverted,
                Some(FTS_INDEX.into()),
                &older_fts_params(model),
                true,
            )
            .await
            .unwrap();
            append(&mut ds, build_batch(model, &chunks[1..], None).unwrap())
                .await
                .unwrap();
            optimize_index(&mut ds, FTS_INDEX, 1, |_| {}).await.unwrap();
            assert_eq!(sub_index_counts(&ds).await.unwrap()[FTS_INDEX], 2, "a base and a delta");
            assert_eq!(text_hits(&ds, "not").await, 2, "{}", model.id());
            assert!(fts_needs_rebuild(&ds).await.unwrap(), "{}", model.id());

            let events = RefCell::new(Vec::new());
            build_indexes(&mut ds, |event| events.borrow_mut().push(event))
                .await
                .unwrap();
            assert!(
                matches!(
                    events.borrow().as_slice(),
                    [
                        IndexBuildEvent::Retokenizing("text search index"),
                        IndexBuildEvent::Building("text search index")
                    ]
                ),
                "{}: {:?}",
                model.id(),
                events.borrow()
            );
            assert_eq!(sub_index_counts(&ds).await.unwrap()[FTS_INDEX], 1, "built whole");
            assert!(!fts_needs_rebuild(&ds).await.unwrap(), "{}", model.id());
            for (query, hits) in [("not", 0), ("parse", 2)] {
                assert_eq!(text_hits(&ds, query).await, hits, "{}: {query}", model.id());
            }
        }
    }

    /// Commit a text index delta over fragment 1 of `ds`, built with `params` whatever the index's.
    async fn add_text_delta(mut ds: Dataset, params: &InvertedIndexParams) -> Dataset {
        let mut segment = ds
            .create_index_builder(&["text"], IndexType::Inverted, params)
            // lance refuses a name an index holds, so the delta is renamed before its commit.
            .name("delta".into())
            .fragments(vec![1])
            .execute_uncommitted()
            .await
            .unwrap();
        // A build over chosen fragments writes its metadata in parts.
        ds.merge_index_metadata(
            &segment.uuid,
            IndexType::Inverted,
            None,
            Arc::new(NoopIndexBuildProgress),
        )
        .await
        .unwrap();
        segment.name = FTS_INDEX.into();
        let added = Operation::CreateIndex {
            new_indices: vec![segment],
            removed_indices: vec![],
        };
        let read = ds.version().version;
        CommitBuilder::new(Arc::new(ds))
            .execute(Transaction::new(read, added, None))
            .await
            .unwrap()
    }

    #[tokio::test]
    async fn a_segment_that_leaves_its_stop_words_to_lance_anywhere_needs_a_rebuild() {
        let (funes, older) = (fts_params(model::ENGLISH), older_fts_params(model::ENGLISH));
        for (base, delta, which) in [(&older, &funes, "the base"), (&funes, &older, "the delta")] {
            let chunks = negated(2);
            let dir = tempfile::tempdir().unwrap();
            let first = build_batch(model::ENGLISH, &chunks[..1], None).unwrap();
            let mut ds = create(&table_uri(dir.path()), first).await.unwrap();
            ds.create_index(&["text"], IndexType::Inverted, Some(FTS_INDEX.into()), base, true)
                .await
                .unwrap();
            append(&mut ds, build_batch(model::ENGLISH, &chunks[1..], None).unwrap())
                .await
                .unwrap();
            let ds = add_text_delta(ds, delta).await;

            // Every segment's params read back, so the rebuild is owed to the stop words alone.
            let mut named = Vec::new();
            for segment in ds.load_indices().await.unwrap().iter().filter(|i| i.name == FTS_INDEX) {
                named.push(names_stop_words(&stored_fts_params(&ds, segment).await.unwrap()));
            }
            named.sort();
            assert_eq!(named, [false, true], "{which}");
            assert!(
                fts_needs_rebuild(&ds).await.unwrap(),
                "{which} leaves its stop words to lance"
            );
        }
    }

    #[tokio::test]
    async fn a_text_index_that_names_other_stop_words_is_kept() {
        // A list a newer funes may name.
        let other = InvertedIndexParams::default().custom_stop_words(Some(vec!["this".into()]));
        let chunks = negated(2);
        let dir = tempfile::tempdir().unwrap();
        let first = build_batch(model::ENGLISH, &chunks[..1], None).unwrap();
        let mut ds = create(&table_uri(dir.path()), first).await.unwrap();
        ds.create_index(&["text"], IndexType::Inverted, Some(FTS_INDEX.into()), &other, true)
            .await
            .unwrap();
        assert!(!fts_needs_rebuild(&ds).await.unwrap());

        append(&mut ds, build_batch(model::ENGLISH, &chunks[1..], None).unwrap())
            .await
            .unwrap();
        build_indexes(&mut ds, |event| {
            if let IndexBuildEvent::Building(phase) = event {
                panic!("built {phase} whole instead of refreshing it");
            }
        })
        .await
        .unwrap();
        assert_eq!(sub_index_counts(&ds).await.unwrap()[FTS_INDEX], 2, "a base and a delta");
        assert!(!fts_needs_rebuild(&ds).await.unwrap());
        // The delta tokenizes with the index's list, where funes's would drop "not".
        for (query, hits) in [("not", 2), ("this", 0)] {
            assert_eq!(text_hits(&ds, query).await, hits, "{query}");
        }
    }

    #[tokio::test]
    async fn a_text_index_funes_built_needs_no_rebuild() {
        let chunks = chunk::chunks_from_turns(&turns(0, 2), true);
        for model in [model::ENGLISH, model::MULTILINGUAL] {
            let dir = tempfile::tempdir().unwrap();
            let first = build_batch(model, &chunks[..1], None).unwrap();
            let mut ds = create(&table_uri(dir.path()), first).await.unwrap();
            build_indexes(&mut ds, |_| {}).await.unwrap();
            assert!(!fts_needs_rebuild(&ds).await.unwrap(), "{} base", model.id());

            append(&mut ds, build_batch(model, &chunks[1..], None).unwrap())
                .await
                .unwrap();
            build_indexes(&mut ds, |event| {
                if let IndexBuildEvent::Building(phase) = event {
                    panic!("{}: built {phase} whole instead of refreshing it", model.id());
                }
            })
            .await
            .unwrap();
            assert_eq!(sub_index_counts(&ds).await.unwrap()[FTS_INDEX], 2, "a base and a delta");
            assert!(!fts_needs_rebuild(&ds).await.unwrap(), "{} delta", model.id());
        }
    }

    #[tokio::test]
    async fn a_text_index_segment_whose_params_cant_be_read_needs_a_rebuild() {
        let dir = tempfile::tempdir().unwrap();
        let uri = table_uri(dir.path());
        let chunks = chunk::chunks_from_turns(&turns(0, 1), true);
        let mut ds = create(&uri, build_batch(model::ENGLISH, &chunks, None).unwrap())
            .await
            .unwrap();
        build_indexes(&mut ds, |_| {}).await.unwrap();
        let indices = ds.load_indices().await.unwrap();
        let segment = indices.iter().find(|i| i.name == FTS_INDEX).unwrap().uuid;
        let metadata = Path::new(&uri)
            .join("_indices")
            .join(segment.to_string())
            .join(METADATA_FILE);
        std::fs::write(metadata, b"corrupt").unwrap();

        // A fresh handle, which has not cached the file.
        let mut ds = open(&uri, HashMap::new()).await.unwrap();
        assert!(fts_needs_rebuild(&ds).await.unwrap());
        build_indexes(&mut ds, |_| {}).await.unwrap();
        assert!(!fts_needs_rebuild(&ds).await.unwrap());
        assert_eq!(text_hits(&ds, "parsing").await, 1);
    }

    #[tokio::test]
    async fn a_memory_names_its_embedding_model() {
        let chunks = chunk::chunks_from_turns(&turns(0, 1), true);
        let e5 = EmbeddingModel::MultilingualE5Small;
        let unstamped = Arc::new(Schema::new(schema(model::ENGLISH).fields().clone()));
        for (stamp, model) in [(schema(e5), e5), (unstamped, EmbeddingModel::BgeSmallEn)] {
            let dir = tempfile::tempdir().unwrap();
            let columns = build_batch(model, &chunks, None).unwrap().columns().to_vec();
            let batch = RecordBatch::try_new(stamp.clone(), columns).unwrap();
            let uri = table_uri(dir.path());
            let ds = Dataset::write(RecordBatchIterator::new(vec![Ok(batch)], stamp), &uri, None)
                .await
                .unwrap();
            assert_eq!(embedding_model(&ds).unwrap(), model);
        }
    }

    #[tokio::test]
    async fn an_empty_memory_is_stamped_with_its_model() {
        let dir = tempfile::tempdir().unwrap();
        let e5 = EmbeddingModel::MultilingualE5Small;
        let ds = create_empty(&table_uri(dir.path()), e5).await.unwrap();
        assert_eq!(ds.count_rows(None).await.unwrap(), 0);
        assert_eq!(embedding_model(&ds).unwrap(), e5);
    }

    #[tokio::test]
    async fn language_counts_survive_appends_and_vector_fills() {
        let dir = tempfile::tempdir().unwrap();
        let chunks = chunk::chunks_from_turns(&turns(0, 2), true);
        let first = build_batch(model::ENGLISH, &chunks[..1], None).unwrap();
        let mut ds = create(&table_uri(dir.path()), first).await.unwrap();
        assert_eq!(languages(&ds), None);
        let counts = Languages {
            rows: 1,
            counts: BTreeMap::from([("eng".to_string(), 3), ("por".to_string(), 1)]),
        };
        stamp_languages(&mut ds, &counts).await.unwrap();
        append(&mut ds, build_batch(model::ENGLISH, &chunks[1..], None).unwrap())
            .await
            .unwrap();
        let ds = fill_vectors(&ds, &[chunks[0].id.as_str()], &vectors(1)).await.unwrap();
        assert_eq!(languages(&ds), Some(counts));
    }

    #[tokio::test]
    async fn language_counts_it_cannot_read_are_none() {
        let dir = tempfile::tempdir().unwrap();
        let chunks = chunk::chunks_from_turns(&turns(0, 1), true);
        let batch = build_batch(model::ENGLISH, &chunks, None).unwrap();
        let mut ds = create(&table_uri(dir.path()), batch).await.unwrap();
        ds.update_schema_metadata([(LANGUAGES, r#"{"eng":1}"#)]).await.unwrap();
        assert_eq!(languages(&ds), None);
    }

    #[tokio::test]
    async fn scanning_languages_agrees_with_counting_every_row() {
        let block = |block_type: &str, text: &str| Block {
            block_type: block_type.into(),
            text: text.into(),
            tool_name: None,
            tool_use_id: None,
            is_error: None,
        };
        let english = "We decided to roll back the deploy first, then look into the configuration drift. ";
        let mut mixed = turns(0, 3);
        mixed[0].role = "user".into();
        mixed[0].blocks = vec![block(
            "text",
            "Precisamos decidir se o atalho apaga o caractere à frente do cursor no campo de texto.",
        )];
        mixed[1].blocks = vec![block("thinking", english), block("text", &english.repeat(30))];
        mixed[2].blocks = vec![block("tool_use", r#"{"command": "git revert HEAD"}"#)];
        let dir = tempfile::tempdir().unwrap();
        let batch = build_batch(model::ENGLISH, &chunk::chunks_from_turns(&mixed, true), None).unwrap();
        let ds = create(&table_uri(dir.path()), batch).await.unwrap();
        let mut counted = Languages::default();
        for batch in &scan_rows(&ds, &[], None, None).await.unwrap() {
            counted.add(batch);
        }
        let counts = BTreeMap::from([("eng".to_string(), 1), ("por".to_string(), 1)]);
        assert_eq!(counted.counts, counts);
        assert_eq!(scan_languages(&ds).await.unwrap(), counted);
    }

    async fn turn_uuids(mut scan: lance::dataset::scanner::Scanner) -> Vec<String> {
        scan.project(&["turn_uuid"]).unwrap();
        let batches: Vec<RecordBatch> = scan.try_into_stream().await.unwrap().try_collect().await.unwrap();
        batches
            .iter()
            .flat_map(|b| {
                let col = b
                    .column_by_name("turn_uuid")
                    .unwrap()
                    .as_any()
                    .downcast_ref::<StringArray>()
                    .unwrap();
                col.iter().flatten().map(str::to_string).collect::<Vec<_>>()
            })
            .collect()
    }

    #[tokio::test]
    async fn optimize_index_merges_only_its_own_deltas_once_they_reach_the_threshold() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("text", DataType::Utf8, false),
            Field::new("tag", DataType::Utf8, false),
        ]));
        let batch = |text: &str| {
            let cols: Vec<Arc<dyn arrow_array::Array>> = vec![
                Arc::new(StringArray::from(vec![text])),
                Arc::new(StringArray::from(vec!["t"])),
            ];
            RecordBatchIterator::new([RecordBatch::try_new(schema.clone(), cols)], schema.clone())
        };
        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().join("t.lance");
        let mut ds = Dataset::write(batch("alpha bravo"), uri.to_str().unwrap(), None)
            .await
            .unwrap();
        ds.create_index(
            &["text"],
            IndexType::Inverted,
            Some(FTS_INDEX.to_string()),
            &InvertedIndexParams::default(),
            true,
        )
        .await
        .unwrap();
        ds.create_index(
            &["tag"],
            IndexType::BTree,
            Some("tag_idx".to_string()),
            &lance_index::scalar::ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();
        let base = ds
            .load_indices()
            .await
            .unwrap()
            .iter()
            .find(|i| i.name == FTS_INDEX)
            .unwrap()
            .uuid;

        let compactions = std::sync::Mutex::new(Vec::new());
        for i in 0..=MERGE_DELTAS {
            if i == MERGE_DELTAS {
                assert_eq!(sub_index_counts(&ds).await.unwrap()[FTS_INDEX], 1 + MERGE_DELTAS);
                assert!(compactions.lock().unwrap().is_empty(), "merged below the threshold");
            }
            ds.append(batch(&format!("charlie delta {i}")), None).await.unwrap();
            let subs = sub_index_counts(&ds).await.unwrap()[FTS_INDEX];
            optimize_index(&mut ds, FTS_INDEX, subs, |event| {
                if let IndexBuildEvent::MergingDeltas { index, deltas } = event {
                    compactions.lock().unwrap().push((index, deltas));
                }
            })
            .await
            .unwrap();
        }
        let counts = sub_index_counts(&ds).await.unwrap();
        assert_eq!(counts[FTS_INDEX], 2, "the base and one merged delta");
        assert_eq!(counts["tag_idx"], 1, "another index was optimized too");
        assert!(
            ds.load_indices().await.unwrap().iter().any(|i| i.uuid == base),
            "the base was rewritten"
        );
        assert_eq!(
            compactions.into_inner().unwrap(),
            [(FTS_INDEX.to_string(), MERGE_DELTAS)]
        );
    }

    #[tokio::test]
    async fn build_indexes_rebuilds_an_index_whole_when_its_refresh_fails() {
        let dir = tempfile::tempdir().unwrap();
        let uri = table_uri(dir.path());
        let mut ds = Dataset::write(
            reader(embedded(&turns(0, TRAINABLE))),
            &uri,
            Some(WriteParams::default()),
        )
        .await
        .unwrap();
        build_indexes(&mut ds, |_| {}).await.unwrap();
        let base = ds
            .load_indices()
            .await
            .unwrap()
            .iter()
            .find(|i| i.name == FTS_INDEX)
            .unwrap()
            .uuid;
        for run in 0..MERGE_DELTAS {
            ds.append(reader(embedded(&turns(TRAINABLE + run, 1))), None)
                .await
                .unwrap();
            build_indexes(&mut ds, |_| {}).await.unwrap();
        }
        assert_eq!(sub_index_counts(&ds).await.unwrap()[FTS_INDEX], 1 + MERGE_DELTAS);
        // The next refresh merges the deltas, so it has to read this broken one.
        let indices = ds.load_indices().await.unwrap();
        let delta = indices
            .iter()
            .find(|i| i.name == FTS_INDEX && i.uuid != base)
            .unwrap()
            .uuid;
        let delta_dir = std::path::Path::new(&uri).join("_indices").join(delta.to_string());
        for file in std::fs::read_dir(&delta_dir).unwrap() {
            let file = file.unwrap();
            // Its params stay readable, so the refresh is what finds it broken.
            if file.file_name() != METADATA_FILE {
                std::fs::write(file.path(), b"corrupt").unwrap();
            }
        }

        // A fresh handle, as the next `funes index` opens: the delta is read from disk, not from
        // the cache of the handle that built it.
        let mut ds = open(&uri, HashMap::new()).await.unwrap();
        ds.append(reader(embedded(&turns(TRAINABLE + MERGE_DELTAS, 1))), None)
            .await
            .unwrap();
        let built = std::sync::Mutex::new(Vec::new());
        build_indexes(&mut ds, |event| built.lock().unwrap().push(event))
            .await
            .unwrap();
        assert!(matches!(
            built.into_inner().unwrap().as_slice(),
            [
                IndexBuildEvent::MergingDeltas { index: fts, deltas: MERGE_DELTAS },
                IndexBuildEvent::Building("text search index"),
                IndexBuildEvent::MergingDeltas { index: vector, deltas: MERGE_DELTAS },
            ] if fts == FTS_INDEX && vector == VECTOR_INDEX
        ));
        assert_eq!(
            sub_index_counts(&ds).await.unwrap()[FTS_INDEX],
            1,
            "one whole index, no delta left over"
        );
    }

    #[test]
    fn build_batch_preserves_rows_without_embeddings() {
        let chunks = chunk::chunks_from_turns(&turns(0, 3), true);
        let pending = build_batch(model::ENGLISH, &chunks, None).unwrap();
        let embedded = embedded(&turns(0, 3));
        assert_eq!(pending.num_rows(), 3);
        for (i, field) in pending.schema().fields().iter().enumerate() {
            if field.name() == "vector" {
                assert_eq!(pending.column(i).null_count(), 3);
                assert_eq!(embedded.column(i).null_count(), 0);
            } else {
                assert_eq!(pending.column(i), embedded.column(i), "{} changed", field.name());
            }
        }
    }

    #[tokio::test]
    async fn fill_vectors_lands_the_embeddings_without_moving_rows() {
        let dir = tempfile::tempdir().unwrap();
        let uri = table_uri(dir.path());
        let chunks = chunk::chunks_from_turns(&turns(0, 3), true);
        let unembedded = build_batch(model::ENGLISH, &chunks, None).unwrap();
        let ds = Dataset::write(reader(unembedded), &uri, Some(WriteParams::default()))
            .await
            .unwrap();
        assert_eq!(ds.count_rows(Some("vector IS NULL".into())).await.unwrap(), 3);

        let ids: Vec<&str> = chunks.iter().map(|c| c.id.as_str()).collect();
        let vectors: Vec<Vec<f32>> = (0..3).map(|i| vec![i as f32 + 1.0; DIM as usize]).collect();
        let ds = fill_vectors(&ds, &ids, &vectors).await.unwrap();

        assert_eq!(ds.count_rows(None).await.unwrap(), 3, "a fill adds no row");
        assert_eq!(ds.count_rows(Some("vector IS NULL".into())).await.unwrap(), 0);
        let rows = scan_rows(&ds, &["id", "vector"], None, None).await.unwrap();
        for batch in rows {
            let id = batch
                .column_by_name("id")
                .unwrap()
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap();
            let vec = batch
                .column_by_name("vector")
                .unwrap()
                .as_any()
                .downcast_ref::<FixedSizeListArray>()
                .unwrap();
            for row in 0..batch.num_rows() {
                let i = ids.iter().position(|x| *x == id.value(row)).expect("a stored id");
                let first = vec
                    .value(row)
                    .as_any()
                    .downcast_ref::<arrow_array::Float32Array>()
                    .unwrap()
                    .value(0);
                assert_eq!(first, i as f32 + 1.0, "row {} got another row's vector", id.value(row));
            }
        }

        let err = fill_vectors(&ds, &["not-a-row"], &vectors[..1]).await.unwrap_err();
        assert!(err.to_string().contains("lost"), "{err}");
    }

    #[tokio::test]
    async fn ids_by_session_groups_the_scan() {
        let dir = tempfile::tempdir().unwrap();
        let mut two = turns(0, 3);
        two[1].session_id = "other".into();
        let chunks = chunk::chunks_from_turns(&two, true);
        let batch = build_batch(model::ENGLISH, &chunks, None).unwrap();
        let ds = Dataset::write(reader(batch), &table_uri(dir.path()), None)
            .await
            .unwrap();
        let by_session = ids_by_session(&ds).await.unwrap();
        assert_eq!(by_session.len(), 2, "one entry per session");
        assert_eq!(by_session["sess"], [chunks[0].id.clone(), chunks[2].id.clone()]);
        assert_eq!(by_session["other"], [chunks[1].id.clone()]);
    }

    #[test]
    fn schema_column_order_is_load_bearing() {
        // Column order must match build_batch's array order exactly, or Lance writes the
        // wrong column. Pin it so a reorder can't slip through.
        let s = schema(model::ENGLISH);
        let names: Vec<&str> = s.fields().iter().map(|f| f.name().as_str()).collect();
        assert_eq!(
            names,
            vec![
                "id",
                "text",
                "session_id",
                "workdir",
                "turn_uuid",
                "parent_uuid",
                "seq",
                "ts",
                "role",
                "block_type",
                "tool_name",
                "source_path",
                "block_idx",
                "split_idx",
                "vector",
                "harness",
                "repo",
                "tool_use_id",
                "model",
                "is_error",
                "cwd",
                "indexed_at",
            ]
        );
    }

    #[test]
    fn a_stamp_has_a_fixed_width_so_string_order_is_time_order() {
        let stamp = indexed_now();
        assert_eq!(stamp.len(), "2026-12-16T09:41:07.000000Z".len(), "{stamp}");
        assert!(DateTime::parse_from_rfc3339(&stamp).is_ok(), "{stamp}");
    }

    #[tokio::test]
    async fn stamps_hold_the_latest_of_an_id_and_none_without_the_column() {
        let dir = tempfile::tempdir().unwrap();
        let mut stored = chunk::chunks_from_turns(&turns(0, 2), true);
        stored[0].indexed_at = Some("2026-12-01T00:00:00.000000Z".into());
        let batch = build_batch(model::ENGLISH, &stored, None).unwrap();
        let mut ds = create(&table_uri(dir.path()), batch).await.unwrap();
        let mut again = stored[0].clone();
        again.indexed_at = Some("2026-12-02T00:00:00.000000Z".into());
        let batch = build_batch(model::ENGLISH, std::slice::from_ref(&again), None).unwrap();
        append(&mut ds, batch).await.unwrap();

        assert_eq!(
            stamps(&ds, None).await.unwrap(),
            HashMap::from([
                (stored[0].id.clone(), again.indexed_at.clone()),
                (stored[1].id.clone(), None),
            ])
        );
        ds.drop_columns(&["indexed_at"]).await.unwrap();
        let unstamped = stamps(&ds, None).await.unwrap();
        assert_eq!(unstamped.len(), 2);
        assert!(unstamped.values().all(Option::is_none));
    }

    #[tokio::test]
    async fn merge_replaces_adds_and_deletes_rows_by_id() {
        let dir = tempfile::tempdir().unwrap();
        let stored = chunk::chunks_from_turns(&turns(0, 3), true);
        let batch = build_batch(model::ENGLISH, &stored, Some(&vectors(3))).unwrap();
        let mut ds = create(&table_uri(dir.path()), batch).await.unwrap();
        let batch = build_batch(model::ENGLISH, &stored[1..2], Some(&vectors(1))).unwrap();
        append(&mut ds, batch).await.unwrap();
        build_indexes(&mut ds, |_| {}).await.unwrap();
        ds.drop_columns(&["indexed_at"]).await.unwrap();

        let stamp = Some(indexed_now());
        let mut changed = stored[1].clone();
        changed.text = "turn 1 rebuilt with reconciled metadata".into();
        changed.indexed_at = stamp.clone();
        let mut added = chunk::chunks_from_turns(&turns(3, 1), true).remove(0);
        added.indexed_at = stamp.clone();
        let rows = [changed.clone(), added.clone(), added.clone()];
        let batch = build_batch(model::ENGLISH, &rows, Some(&vectors(3))).unwrap();
        let gone = HashSet::from([stored[2].id.clone()]);
        merge(&mut ds, schema(model::ENGLISH), vec![batch], &gone)
            .await
            .unwrap();

        let mut after = scan_chunks(&ds, None).await.unwrap();
        after.sort_by_key(|c| c.seq);
        let rows: Vec<(&str, &str, Option<&str>)> = after
            .iter()
            .map(|c| (c.id.as_str(), c.text.as_str(), c.indexed_at.as_deref()))
            .collect();
        assert_eq!(
            rows,
            [
                (stored[0].id.as_str(), stored[0].text.as_str(), None),
                (changed.id.as_str(), changed.text.as_str(), stamp.as_deref()),
                (changed.id.as_str(), changed.text.as_str(), stamp.as_deref()),
                (added.id.as_str(), added.text.as_str(), stamp.as_deref()),
            ]
        );
        let found = full_text(&ds, "reconciled", 10, None, &["id"]).await.unwrap();
        assert_eq!(ids_in(&found), HashSet::from([changed.id.clone()]));
    }

    #[tokio::test]
    async fn append_and_restamp_add_missing_nullable_columns() {
        let dir = tempfile::tempdir().unwrap();
        let uri = table_uri(dir.path());
        let mut ds = create(&uri, embedded(&turns(0, 2))).await.unwrap();
        build_indexes(&mut ds, |_| {}).await.unwrap();
        ds.drop_columns(&["tool_use_id", "model", "is_error", "cwd", "indexed_at"])
            .await
            .unwrap();
        assert!(!has_column(&ds, "tool_use_id"));

        let old_batches = scan_rows(&ds, &[], None, None).await.unwrap();
        let old_chunks = chunks(&old_batches);
        assert_eq!(old_chunks.len(), 2);
        assert_eq!(old_chunks[0].tool_use_id, None);
        assert_eq!(old_chunks[0].model, None);
        assert_eq!(old_chunks[0].is_error, None);
        assert_eq!(old_chunks[0].cwd, None);
        assert_eq!(old_chunks[0].indexed_at, None);
        assert_eq!(scan_chunks(&ds, None).await.unwrap()[0].cwd, None);
        let padded = restamped(&schema(model::ENGLISH), old_batches).unwrap();
        assert_eq!(padded[0].num_columns(), schema(model::ENGLISH).fields().len());

        let mut v2 = turns(2, 1);
        v2[0].model = Some("Qwen/Qwen3.8-27B".into());
        v2[0].cwd = Some("/home/me/llama.cpp".into());
        v2[0].blocks = vec![Block {
            block_type: "tool_result".into(),
            text: "Exit code 1".into(),
            tool_name: Some("bash".into()),
            tool_use_id: Some("call_42".into()),
            is_error: Some(true),
        }];
        let mut v2 = chunk::chunks_from_turns(&v2, true);
        v2[0].indexed_at = Some(indexed_now());
        append(&mut ds, build_batch(model::ENGLISH, &v2, Some(&vectors(1))).unwrap())
            .await
            .unwrap();

        let all = scan_chunks(&ds, None).await.unwrap();
        assert_eq!(all.len(), 3);
        assert_eq!(all[0].model, None);
        assert_eq!(all[0].indexed_at, None);
        assert_eq!(all[2].tool_use_id.as_deref(), Some("call_42"));
        assert_eq!(all[2].model.as_deref(), Some("Qwen/Qwen3.8-27B"));
        assert_eq!(all[2].is_error, Some(true));
        assert_eq!(all[2].cwd.as_deref(), Some("/home/me/llama.cpp"));
        assert_eq!(all[2].indexed_at, v2[0].indexed_at);
        assert!(sub_index_counts(&ds).await.unwrap().contains_key(FTS_INDEX));
    }

    #[tokio::test]
    async fn append_and_compact_accept_batches_missing_trailing_nullable_columns() {
        let dir = tempfile::tempdir().unwrap();
        let uri = table_uri(dir.path());
        let mut first = turns(0, 2);
        first[0].model = Some("Qwen/Qwen3.8-27B".into());
        first[0].blocks[0].tool_use_id = Some("call_1".into());
        first[0].blocks[0].is_error = Some(false);
        first[0].cwd = Some("/home/me/llama.cpp".into());
        let mut ds = create(&uri, embedded(&first)).await.unwrap();
        build_indexes(&mut ds, |_| {}).await.unwrap();

        let full = embedded(&turns(2, 1));
        let old_fields: Vec<Field> = full.schema().fields()[..17].iter().map(|f| (**f).clone()).collect();
        let old_schema = Arc::new(Schema::new_with_metadata(old_fields, full.schema().metadata().clone()));
        let old_batch = RecordBatch::try_new(old_schema.clone(), full.columns()[..17].to_vec()).unwrap();
        ds.append(RecordBatchIterator::new([Ok(old_batch)], old_schema), None)
            .await
            .unwrap();

        compact_fragments(&mut ds, |_| {}).await.unwrap();
        build_indexes(&mut ds, |_| {}).await.unwrap();
        let mut rows = chunks(&scan_rows(&ds, &[], None, None).await.unwrap());
        rows.sort_by_key(|c| c.seq);
        assert_eq!(rows.len(), 3);
        assert_eq!(rows[0].model.as_deref(), Some("Qwen/Qwen3.8-27B"));
        assert_eq!(rows[0].tool_use_id.as_deref(), Some("call_1"));
        assert_eq!(rows[0].is_error, Some(false));
        assert_eq!(rows[0].cwd.as_deref(), Some("/home/me/llama.cpp"));
        assert_eq!(rows[2].model, None);
        assert_eq!(rows[2].tool_use_id, None);
        assert_eq!(rows[2].is_error, None);
        assert_eq!(rows[2].cwd, None);
    }
}

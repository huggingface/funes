//! The inference backend behind funes' two model operations — embedding and reranking. The rest of
//! funes talks to these traits via the [`embedder`]/[`reranker`] factories, or the models
//! [`embed_query`] and [`rerank`] share, never a concrete ML stack, so an alternative backend slots
//! in behind the same interface. The backend is chosen at build time in one place — the `Default*`
//! aliases below: default build → BLAS (a from-scratch forward on Accelerate/faer);
//! `--no-default-features --features onnx` → fastembed/ort. The default build also carries the same
//! encoders on a GPU, which [`embedder`] and [`reranker`] hand their bulk calls to: `metal` on macOS
//! (see [`metal::Hybrid`] and [`metal::HybridReranker`]), `cuda` on Linux (see [`cuda::Hybrid`] and
//! [`cuda::HybridReranker`]).

#[cfg(feature = "blas")]
pub mod blas;
#[cfg(all(feature = "cuda", target_os = "linux"))]
pub mod cuda;
#[cfg(all(feature = "metal", target_os = "macos"))]
pub mod metal;

use std::collections::hash_map::Entry;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{anyhow, Context, Result};
use tokio::sync::{Mutex, OnceCell};

// The single backend-selection point. One of these alias pairs is compiled; the factories below
// box whichever it names. When both backends are compiled in (the backend benchmark builds that
// way to use ONNX as its reference), BLAS is the one funes runs.
#[cfg(all(feature = "onnx", not(feature = "blas")))]
use self::{OnnxEmbedder as DefaultEmbedder, OnnxReranker as DefaultReranker};
#[cfg(feature = "blas")]
use blas::{BlasEmbedder as DefaultEmbedder, GteReranker as DefaultReranker};
#[cfg(not(any(feature = "blas", feature = "onnx")))]
compile_error!("funes needs an inference backend: feature `blas` (default) or `onnx`");

/// How many texts one `embed` call takes.
const EMBED_BATCH: usize = 256;

/// The most tokens an encoder reads: a longer text, or query and passage pair, is cut to it. The
/// BERT models' learned positions stop there.
const MAX_LEN: usize = 512;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum EmbeddingModel {
    BgeSmallEn,
    MultilingualE5Small,
}

impl EmbeddingModel {
    pub const ALL: [EmbeddingModel; 2] = [EmbeddingModel::BgeSmallEn, EmbeddingModel::MultilingualE5Small];

    pub const fn id(self) -> &'static str {
        match self {
            EmbeddingModel::BgeSmallEn => "BAAI/bge-small-en-v1.5",
            EmbeddingModel::MultilingualE5Small => "intfloat/multilingual-e5-small",
        }
    }

    pub const fn from_id(id: &str) -> Option<EmbeddingModel> {
        let mut i = 0;
        while i < EmbeddingModel::ALL.len() {
            if same_bytes(EmbeddingModel::ALL[i].id().as_bytes(), id.as_bytes()) {
                return Some(EmbeddingModel::ALL[i]);
            }
            i += 1;
        }
        None
    }

    /// e5 was trained with these query and passage prefixes, and its model card asks for them.
    fn prefixes(self) -> (&'static str, &'static str) {
        match self {
            EmbeddingModel::BgeSmallEn => ("", ""),
            EmbeddingModel::MultilingualE5Small => ("query: ", "passage: "),
        }
    }
}

const fn same_bytes(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut i = 0;
    while i < a.len() {
        if a[i] != b[i] {
            return false;
        }
        i += 1;
    }
    true
}

/// Embed each text into a dense vector, in input order.
pub trait Embedder: Send {
    fn model(&self) -> EmbeddingModel;

    /// Encode each text as given, in input order.
    fn encode(&mut self, texts: &[&str]) -> Result<Vec<Vec<f32>>>;

    /// How many texts a call should carry. A caller reports progress and checks its budget between
    /// calls, so this is about a few seconds' work; a GPU wants many texts per call to stay busy.
    fn batch_size(&self) -> usize {
        EMBED_BATCH
    }

    fn embed(&mut self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        let prefix = self.model().prefixes().1;
        let prefixed: Vec<String> = texts.iter().map(|t| format!("{prefix}{t}")).collect();
        self.encode(&prefixed.iter().map(String::as_str).collect::<Vec<_>>())
    }

    fn embed_query(&mut self, query: &str) -> Result<Vec<f32>> {
        let prefixed = format!("{}{query}", self.model().prefixes().0);
        self.encode(&[prefixed.as_str()])?.pop().context("empty embedding")
    }
}

/// Score each doc against the query; one score per doc, in input order (higher = more relevant).
pub trait Reranker: Send {
    fn rerank(&mut self, query: &str, docs: &[&str]) -> Result<Vec<f32>>;
}

/// Build the embedder for `model` on the compiled-in backend. Call sites use this instead of
/// naming a concrete type, so the backend is decided only by the `Default*` alias above.
pub fn embedder(model: EmbeddingModel) -> Result<Box<dyn Embedder>> {
    #[cfg(all(feature = "metal", target_os = "macos"))]
    return Ok(Box::new(metal::Hybrid::new(model)?));
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    return Ok(Box::new(cuda::Hybrid::new(model)?));
    #[allow(unreachable_code)]
    Ok(Box::new(DefaultEmbedder::new(model)?))
}

/// Build the reranker for the compiled-in backend. See [`embedder`].
pub fn reranker() -> Result<Box<dyn Reranker>> {
    #[cfg(all(feature = "metal", target_os = "macos"))]
    return Ok(Box::new(metal::HybridReranker::new()?));
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    return Ok(Box::new(cuda::HybridReranker::new()?));
    #[allow(unreachable_code)]
    Ok(Box::new(DefaultReranker::new()?))
}

/// The embedder of each model, and the reranker once a rerank has asked for it, loaded on first use
/// and shared until [`release_if_idle`] drops them. Loading a model is the costly part of a search,
/// so a long-lived process (the MCP server) pays it on the first call and reuses the models after,
/// and a search that never reranks never loads the reranker. The `Mutex` serializes the calls (the
/// models run with `&mut`), which is fine: the work is CPU-bound and the server's calls are serial
/// anyway.
#[derive(Default)]
struct Models {
    embedders: HashMap<EmbeddingModel, Box<dyn Embedder>>,
    reranker: Option<Box<dyn Reranker>>,
    /// When a call last asked for a model.
    used: Option<Instant>,
}

impl Models {
    fn embedder(&mut self, model: EmbeddingModel) -> Result<&mut dyn Embedder> {
        self.used = Some(Instant::now());
        let embedder = match self.embedders.entry(model) {
            Entry::Occupied(e) => e.into_mut(),
            Entry::Vacant(e) => e.insert(embedder(model)?),
        };
        Ok(embedder.as_mut())
    }

    /// The reranker, built on its first use.
    fn reranker(&mut self) -> Result<&mut dyn Reranker> {
        self.used = Some(Instant::now());
        if self.reranker.is_none() {
            self.reranker = Some(reranker()?);
        }
        Ok(self.reranker.as_deref_mut().expect("built above"))
    }

    fn release_if_idle(&mut self, idle: Duration) -> Duration {
        let left = self
            .used
            .map_or(Duration::ZERO, |used| idle.saturating_sub(used.elapsed()));
        if !left.is_zero() {
            return left;
        }
        *self = Models::default();
        idle
    }
}

static MODELS: OnceCell<Mutex<Models>> = OnceCell::const_new();

/// The shared model cache, built on first use.
async fn models() -> &'static Mutex<Models> {
    MODELS.get_or_init(|| async { Mutex::new(Models::default()) }).await
}

/// Embed `query` with the shared embedder of `model`, loaded on first use.
pub async fn embed_query(model: EmbeddingModel, query: &str) -> Result<Vec<f32>> {
    models().await.lock().await.embedder(model)?.embed_query(query)
}

/// Score each doc against `query` with the shared reranker, loaded on first use.
pub async fn rerank(query: &str, docs: &[&str]) -> Result<Vec<f32>> {
    models().await.lock().await.reranker()?.rerank(query, docs)
}

/// Drop the shared models once none has been asked for in `idle`, so the next call loads them
/// again. Returns how long from now until they would be: `idle` when there is nothing to drop.
pub async fn release_if_idle(idle: Duration) -> Duration {
    models().await.lock().await.release_if_idle(idle)
}

/// Resolve a snapshot dir for `repo` (e.g. "BAAI/bge-small-en-v1.5") in the standard HF cache,
/// downloading `files`, paths within the repo, on first use.
fn snapshot(repo: &str, files: &[&str]) -> Result<PathBuf> {
    if let Some(dir) = local_snapshot(repo, files) {
        return Ok(dir);
    }
    eprintln!("downloading {repo} (first use)…");
    let (owner, name) = repo
        .split_once('/')
        .ok_or_else(|| anyhow!("model repo {repo} is not owner/name"))?;
    let client = hf_hub::HFClientSync::new().map_err(|e| anyhow!("hf-hub client: {e}"))?;
    let r = client.model(owner, name);
    let mut dir = PathBuf::new();
    for file in files {
        let path = r
            .download_file()
            .filename(*file)
            .send()
            .with_context(|| format!("downloading {repo}/{file}"))?;
        // The snapshot holds the file as deep as its path in the repo goes: onnx/model.onnx
        // is two levels down.
        dir = path
            .ancestors()
            .nth(Path::new(file).components().count())
            .ok_or_else(|| anyhow!("{} is not in a snapshot dir", path.display()))?
            .to_path_buf();
    }
    Ok(dir)
}

/// A cached snapshot of `repo` holding each of `files`, if any, in the cache hf-hub downloads into.
/// With several snapshots cached the pick is arbitrary, which is fine here: any complete copy of
/// these frozen model repos is interchangeable.
fn local_snapshot(repo: &str, files: &[&str]) -> Option<PathBuf> {
    let snaps = hf_hub::resolve_cache_dir()
        .join(format!("models--{}", repo.replace('/', "--")))
        .join("snapshots");
    for e in std::fs::read_dir(&snaps).ok()?.flatten() {
        let p = e.path();
        if files.iter().all(|f| p.join(f).exists()) {
            return Some(p);
        }
    }
    None
}

/// fastembed/ort embedder on the ONNX Runtime CPU EP.
#[cfg(feature = "onnx")]
pub struct OnnxEmbedder {
    model: EmbeddingModel,
    inner: fastembed::TextEmbedding,
}

#[cfg(feature = "onnx")]
impl OnnxEmbedder {
    pub fn new(model: EmbeddingModel) -> Result<Self> {
        use fastembed::{InitOptions, TextEmbedding};
        let fastembed_model = match model {
            EmbeddingModel::BgeSmallEn => fastembed::EmbeddingModel::BGESmallENV15,
            EmbeddingModel::MultilingualE5Small => fastembed::EmbeddingModel::MultilingualE5Small,
        };
        Ok(Self {
            model,
            inner: TextEmbedding::try_new(InitOptions::new(fastembed_model).with_max_length(MAX_LEN))?,
        })
    }
}

#[cfg(feature = "onnx")]
impl Embedder for OnnxEmbedder {
    fn model(&self) -> EmbeddingModel {
        self.model
    }

    fn encode(&mut self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        self.inner.embed(texts, None)
    }
}

/// fastembed/ort reranker: the gte-reranker-modernbert-base cross-encoder, from the ONNX export its
/// repo ships, on the ONNX Runtime CPU EP.
#[cfg(feature = "onnx")]
pub struct OnnxReranker(fastembed::TextRerank);

#[cfg(feature = "onnx")]
impl OnnxReranker {
    pub fn new() -> Result<Self> {
        use fastembed::{RerankInitOptionsUserDefined, TextRerank, TokenizerFiles, UserDefinedRerankingModel};
        // fastembed does not list gte: funes fetches the export, and the four files fastembed
        // builds its tokenizer from.
        let dir = snapshot(
            "Alibaba-NLP/gte-reranker-modernbert-base",
            &[
                "onnx/model.onnx",
                "tokenizer.json",
                "config.json",
                "special_tokens_map.json",
                "tokenizer_config.json",
            ],
        )?;
        let read =
            |file: &str| std::fs::read(dir.join(file)).with_context(|| format!("reading {file} of {}", dir.display()));
        let tokenizer = TokenizerFiles {
            tokenizer_file: read("tokenizer.json")?,
            config_file: read("config.json")?,
            special_tokens_map_file: read("special_tokens_map.json")?,
            tokenizer_config_file: read("tokenizer_config.json")?,
        };
        let model = UserDefinedRerankingModel::new(dir.join("onnx/model.onnx"), tokenizer);
        let options = RerankInitOptionsUserDefined::new().with_max_length(MAX_LEN);
        Ok(Self(TextRerank::try_new_from_user_defined(model, options)?))
    }
}

#[cfg(feature = "onnx")]
impl Reranker for OnnxReranker {
    fn rerank(&mut self, query: &str, docs: &[&str]) -> Result<Vec<f32>> {
        // fastembed returns results carrying the original index; project back to input order.
        let mut scores = vec![0f32; docs.len()];
        for r in self.0.rerank(query, docs, false, None)? {
            scores[r.index] = r.score;
        }
        Ok(scores)
    }
}

/// Embed `texts` in batches of the embedder's [`Embedder::batch_size`], calling
/// `on_batch(embedded_so_far)` after each so a caller can report progress (or pass a no-op).
pub(crate) fn embed_batched(
    embedder: &mut dyn Embedder,
    texts: &[&str],
    mut on_batch: impl FnMut(usize),
) -> Result<Vec<Vec<f32>>> {
    embed_while(embedder, texts, |done| {
        on_batch(done);
        true
    })
}

/// [`embed_batched`], stopping after the batch for which `keep_going(embedded_so_far)` returns
/// false: the vectors of the texts embedded by then, in input order.
pub(crate) fn embed_while(
    embedder: &mut dyn Embedder,
    texts: &[&str],
    mut keep_going: impl FnMut(usize) -> bool,
) -> Result<Vec<Vec<f32>>> {
    let mut vectors: Vec<Vec<f32>> = Vec::with_capacity(texts.len());
    // Asked per call: the first call may bring up a faster backend that wants larger ones.
    while vectors.len() < texts.len() {
        let end = texts.len().min(vectors.len() + embedder.batch_size().max(1));
        let batch = embedder.embed(&texts[vectors.len()..end])?;
        anyhow::ensure!(
            batch.len() == end - vectors.len(),
            "the embedder returned {} vector(s) for {} text(s)",
            batch.len(),
            end - vectors.len()
        );
        vectors.extend(batch);
        if !keep_going(vectors.len()) {
            break;
        }
    }
    Ok(vectors)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Recorder {
        model: EmbeddingModel,
        seen: Vec<String>,
    }

    impl Embedder for Recorder {
        fn model(&self) -> EmbeddingModel {
            self.model
        }

        fn encode(&mut self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
            self.seen.extend(texts.iter().map(|t| t.to_string()));
            Ok(vec![vec![0.0]; texts.len()])
        }
    }

    struct Indifferent;

    impl Reranker for Indifferent {
        fn rerank(&mut self, _query: &str, docs: &[&str]) -> Result<Vec<f32>> {
            Ok(vec![0.0; docs.len()])
        }
    }

    /// A cache with a stand-in for each model and no use recorded: asking it for a model loads
    /// nothing, and is the only thing that can record one.
    fn stand_ins(model: EmbeddingModel) -> Models {
        let mut models = Models::default();
        models.embedders.insert(
            model,
            Box::new(Recorder {
                model,
                seen: Vec::new(),
            }),
        );
        models.reranker = Some(Box::new(Indifferent));
        models
    }

    #[test]
    fn idle_models_are_dropped_and_used_ones_kept() {
        let model = EmbeddingModel::BgeSmallEn;
        let hour = Duration::from_secs(3600);
        let held = |models: &Models| (models.embedders.len(), models.reranker.is_some());

        let mut models = stand_ins(model);
        models.embedder(model).unwrap();
        assert!(models.release_if_idle(hour) > Duration::ZERO);
        assert_eq!(held(&models), (1, true));

        let mut models = stand_ins(model);
        models.reranker().unwrap();
        assert!(models.release_if_idle(hour) > Duration::ZERO);
        assert_eq!(held(&models), (1, true));

        models.release_if_idle(Duration::ZERO);
        assert_eq!(held(&models), (0, false));
        assert_eq!(models.release_if_idle(hour), hour);
    }

    #[test]
    fn a_model_is_found_by_its_id_and_only_by_it() {
        for m in EmbeddingModel::ALL {
            assert_eq!(EmbeddingModel::from_id(m.id()), Some(m));
        }
        assert_eq!(EmbeddingModel::from_id("BAAI/bge-small-zh-v1.5"), None);
    }

    #[test]
    fn e5_encodes_prefixed_queries_and_passages() {
        let mut e = Recorder {
            model: EmbeddingModel::MultilingualE5Small,
            seen: Vec::new(),
        };
        e.embed(&["一个段落"]).unwrap();
        e.embed_query("一个问题").unwrap();
        assert_eq!(e.seen, ["passage: 一个段落", "query: 一个问题"]);
    }

    #[test]
    fn bge_encodes_queries_and_passages_as_given() {
        let mut e = Recorder {
            model: EmbeddingModel::BgeSmallEn,
            seen: Vec::new(),
        };
        e.embed(&["a passage"]).unwrap();
        e.embed_query("a question").unwrap();
        assert_eq!(e.seen, ["a passage", "a question"]);
    }
}

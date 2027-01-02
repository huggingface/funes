//! The embedder on the GPU: the BERT encoder of [`crate::inference::blas::bert`] on cuBLAS and the
//! backend's kernels, agreeing with the CPU forward to a cosine of 0.9999.

use std::collections::HashMap;
use std::time::Instant;

use anyhow::{anyhow, Context, Result};
use tokenizers::Tokenizer;

use super::{pad_group, Buffer, Device, Gpu, Out, Weights};
use crate::inference::blas::{hf_snapshot, l2_normalize, load_tokenizer, load_weights};
use crate::inference::{DefaultEmbedder, Embedder, EmbeddingModel, EMBED_BATCH};

const H: usize = 384;
const HEADS: usize = 12;
const FFN: usize = 1536;
const LAYERS: usize = 12;
/// Sequences per forward. Fewer leave the GPU idle between forwards, and more bring the padding
/// back.
const GROUP: usize = 64;

/// The buffers of a forward (see [`Buffer`]).
#[derive(Default)]
struct Scratch {
    ids: Buffer<i32>,
    lens: Buffer<i32>,
    /// The residual stream, and the f16 copy of it the next matmul reads.
    x: Buffer<f32>,
    x16: Buffer<half::f16>,
    qkv: Buffer<half::f16>,
    scores: Buffer<half::f16>,
    ctx: Buffer<half::f16>,
    inter: Buffer<half::f16>,
    pooled: Buffer<f32>,
}

/// BERT encoder → pooling → L2-normalize, on the GPU. Both embedding models share the shape.
pub struct CudaEmbedder {
    model: EmbeddingModel,
    tok: Tokenizer,
    dev: Device,
    w: Weights,
    s: Scratch,
}

impl CudaEmbedder {
    /// Fails where there is no usable GPU, or the model's weights cannot be loaded.
    pub fn new(model: EmbeddingModel) -> Result<Self> {
        let dev = Device::new()?;
        let dir = hf_snapshot(model.id())?;
        let tok = load_tokenizer(&dir)?;
        let mut cpu = load_weights(&dir)?;
        let mut w = Weights::default();
        // Each layer's q, k and v as one linear, [q | k | v] rows, so one matmul makes all three.
        for ly in 0..LAYERS {
            let p = format!("encoder.layer.{ly}.attention.self");
            for kind in ["weight", "bias"] {
                let mut fused = Vec::new();
                for part in ["query", "key", "value"] {
                    let name = format!("{p}.{part}.{kind}");
                    fused.extend(cpu.remove(&name).ok_or_else(|| anyhow!("missing weight {name}"))?);
                }
                cpu.insert(format!("{p}.qkv.{kind}"), fused);
            }
        }
        for (name, vals) in cpu {
            // The pooler is not part of the encoder.
            if !(name.starts_with("embeddings.") || name.starts_with("encoder.")) {
                continue;
            }
            if name.ends_with(".bias") || name.ends_with("LayerNorm.weight") {
                w.vector(&dev, name, &vals)?;
            } else {
                w.matrix(&dev, name, &vals)?;
            }
        }
        Ok(Self {
            model,
            tok,
            dev,
            w,
            s: Scratch::default(),
        })
    }

    /// One forward over `b` sequences padded to `l`: `ids` is [b·l] and `lens` their real lengths.
    /// Returns the [b·H] pooled rows.
    fn forward(&mut self, ids: &[i32], lens: &[i32], b: usize, l: usize) -> Result<Vec<f32>> {
        let (dev, w, s) = (&self.dev, &self.w, &mut self.s);
        dev.bind()?;
        let m = b * l;
        let ids = s.ids.put(dev, ids)?;
        let lens = s.lens.put(dev, lens)?;
        let x = s.x.fit(dev, m * H)?;
        let x16 = s.x16.fit(dev, m * H)?;
        let qkv = s.qkv.fit(dev, m * 3 * H)?;
        let scores = s.scores.fit(dev, b * l * l)?;
        let ctx = s.ctx.fit(dev, m * H)?;
        let inter = s.inter.fit(dev, m * FFN)?;
        let pooled = s.pooled.fit(dev, b * H)?;
        let m_ = |name: &str| w.m(dev, name);
        let v_ = |name: &str| w.v(dev, name);

        // Embeddings: word + position + token type 0, then layer norm.
        let types = m_("embeddings.token_type_embeddings.weight")?;
        dev.embed(
            ids,
            m_("embeddings.word_embeddings.weight")?,
            m_("embeddings.position_embeddings.weight")?,
            types,
            (v_("embeddings.LayerNorm.weight")?, v_("embeddings.LayerNorm.bias")?),
            x,
            x16,
            m,
            l,
            H,
        )?;
        for ly in 0..LAYERS {
            let p = format!("encoder.layer.{ly}");
            let ln = |n: &str| -> Result<(u64, u64)> {
                Ok((v_(&format!("{p}.{n}.weight"))?, v_(&format!("{p}.{n}.bias"))?))
            };
            dev.linear(
                x16,
                m_(&format!("{p}.attention.self.qkv.weight"))?,
                qkv,
                m,
                H,
                3 * H,
                Out::F16,
            )?;
            dev.add_bias(qkv, v_(&format!("{p}.attention.self.qkv.bias"))?, m, 3 * H)?;
            // A BERT query sees every real key: a window as long as the sequence.
            dev.attend(qkv, lens, scores, ctx, (b, l, H, HEADS), l)?;
            // Post-norm: x = LN(x + ctx·Wᵀ + bias), the product added to x by the matmul itself.
            dev.linear(
                ctx,
                m_(&format!("{p}.attention.output.dense.weight"))?,
                x,
                m,
                H,
                H,
                Out::AddF32,
            )?;
            let bias = v_(&format!("{p}.attention.output.dense.bias"))?;
            dev.layer_norm(x, bias, ln("attention.output.LayerNorm")?, x, x16, m, H)?;
            dev.linear(
                x16,
                m_(&format!("{p}.intermediate.dense.weight"))?,
                inter,
                m,
                H,
                FFN,
                Out::F16,
            )?;
            dev.gelu_bias(inter, v_(&format!("{p}.intermediate.dense.bias"))?, m, FFN)?;
            dev.linear(
                inter,
                m_(&format!("{p}.output.dense.weight"))?,
                x,
                m,
                FFN,
                H,
                Out::AddF32,
            )?;
            let bias = v_(&format!("{p}.output.dense.bias"))?;
            dev.layer_norm(x, bias, ln("output.LayerNorm")?, x, x16, m, H)?;
        }
        // bge takes the CLS row, e5 the mean of the real tokens'.
        let mean = self.model == EmbeddingModel::MultilingualE5Small;
        dev.pool(x, lens, pooled, b, l, H, mean)?;
        s.pooled.get(dev, b * H)
    }
}

impl Embedder for CudaEmbedder {
    fn model(&self) -> EmbeddingModel {
        self.model
    }

    fn encode(&mut self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        // A tool result read twice is one text: embed each distinct text once.
        let mut slot: HashMap<&str, usize> = HashMap::new();
        let mut unique: Vec<&str> = Vec::new();
        let at: Vec<usize> = texts
            .iter()
            .map(|t| {
                *slot.entry(t).or_insert_with(|| {
                    unique.push(t);
                    unique.len() - 1
                })
            })
            .collect();
        let encs = self
            .tok
            .encode_batch(unique, true)
            .map_err(|e| anyhow!("tokenize: {e}"))?;
        let mut order: Vec<usize> = (0..encs.len()).collect();
        order.sort_by_key(|&i| encs[i].get_ids().len());
        let mut vectors = vec![Vec::new(); encs.len()];
        for group in order.chunks(GROUP) {
            let (b, l, ids, lens) = pad_group(&encs, group);
            let pooled = self.forward(&ids, &lens, b, l).context("the GPU forward")?;
            for (row, &i) in group.iter().enumerate() {
                let mut e = pooled[row * H..(row + 1) * H].to_vec();
                l2_normalize(&mut e);
                vectors[i] = e;
            }
        }
        Ok(at.into_iter().map(|i| vectors[i].clone()).collect())
    }
}

/// Seconds of work a GPU call should carry: progress and a time budget are checked between calls,
/// and the rate that sizes a call is measured, so this holds on any GPU.
const GPU_CALL_SECS: f64 = 2.0;
/// Texts per GPU call at most: larger calls embed no faster per text.
const GPU_BATCH: usize = 2048;

/// Calls of at least this many texts bring the GPU up. Below it the CPU forward finishes before the
/// GPU would have its weights uploaded and its kernels compiled. Once it is up, every call runs
/// there.
const GPU_MIN_TEXTS: usize = 32;

/// The CPU forward for small calls and the GPU for bulk ones, each brought up on its first call. A
/// GPU that cannot start, or fails a call, is given up on: that call and every one after run on the
/// CPU.
pub struct Hybrid {
    model: EmbeddingModel,
    cpu: Option<DefaultEmbedder>,
    gpu: Gpu<CudaEmbedder>,
    /// Texts per second of the last GPU call, which sizes the next.
    gpu_rate: Option<f64>,
}

impl Hybrid {
    pub fn new(model: EmbeddingModel) -> Result<Self> {
        // Fetch the weights now, so a failed download fails here, as an eager backend's would.
        hf_snapshot(model.id())?;
        Ok(Self {
            model,
            cpu: None,
            gpu: Gpu::Untried,
            gpu_rate: None,
        })
    }

    fn cpu(&mut self) -> Result<&mut DefaultEmbedder> {
        if self.cpu.is_none() {
            self.cpu = Some(DefaultEmbedder::new(self.model)?);
        }
        Ok(self.cpu.as_mut().expect("just set"))
    }
}

impl Embedder for Hybrid {
    fn model(&self) -> EmbeddingModel {
        self.model
    }

    fn encode(&mut self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        let on_gpu = match self.gpu {
            Gpu::Ready(_) => true,
            Gpu::Untried => texts.len() >= GPU_MIN_TEXTS,
            Gpu::Unavailable => false,
        };
        if on_gpu {
            let model = self.model;
            if let Some(gpu) = self.gpu.get("embedding", || CudaEmbedder::new(model)) {
                let t0 = Instant::now();
                match gpu.encode(texts) {
                    Ok(vectors) => {
                        self.gpu_rate = Some(texts.len() as f64 / t0.elapsed().as_secs_f64().max(1e-3));
                        return Ok(vectors);
                    }
                    Err(e) => self.gpu.give_up("embedding", e),
                }
            }
        }
        self.cpu()?.encode(texts)
    }

    /// [`GPU_CALL_SECS`] of work at the last GPU call's rate, once a call has measured it, and the
    /// CPU forward's batch until then.
    fn batch_size(&self) -> usize {
        match (&self.gpu, self.gpu_rate) {
            (Gpu::Ready(_), Some(rate)) => ((rate * GPU_CALL_SECS) as usize).clamp(EMBED_BATCH, GPU_BATCH),
            _ => EMBED_BATCH,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inference::blas::BlasEmbedder;

    /// The GPU runners have the embedding models. Exercise the default router at the
    /// boundary as well as the raw CUDA forward below.
    #[test]
    fn bulk_embedding_starts_cuda_at_the_threshold() {
        if !super::super::usable() {
            eprintln!("skipping: no CUDA GPU");
            return;
        }
        let mut hybrid = Hybrid::new(EmbeddingModel::BgeSmallEn).unwrap();
        let texts = ["a passage"; GPU_MIN_TEXTS];
        hybrid.embed(&texts[..GPU_MIN_TEXTS - 1]).unwrap();
        assert!(matches!(hybrid.gpu, Gpu::Untried));
        hybrid.embed(&texts).unwrap();
        let Gpu::Ready(gpu) = &mut hybrid.gpu else {
            panic!("the bulk call did not use CUDA");
        };
        // Force the next call down the error path and check the same batch is retried.
        gpu.w.matrices.clear();
        let cpu = hybrid.cpu().unwrap().embed(&texts).unwrap();
        assert_eq!(hybrid.embed(&texts).unwrap(), cpu);
        assert!(matches!(hybrid.gpu, Gpu::Unavailable));
    }

    /// The GPU embeds what the CPU forward does, for both models, across group sizes and padded
    /// lengths up to the 512-token cap, with a repeated text embedded once and handed back at each
    /// of its positions.
    #[test]
    fn gpu_embeddings_agree_with_the_cpu_forward() {
        if !super::super::usable() {
            eprintln!("skipping: no CUDA GPU");
            return;
        }
        let sentence = "the reranker rescored each candidate against the query before recall returned it. ";
        let mut texts: Vec<String> = (0..70)
            .map(|i| format!("{i}: {}", sentence.repeat(1 + i % 23)))
            .collect();
        texts.push(texts[3].clone());
        // About 680 tokens, cut to 512: the longest a forward holds, and the longest softmax row the
        // kernel takes.
        texts.push(format!("71: {}", sentence.repeat(40)));
        let texts: Vec<&str> = texts.iter().map(String::as_str).collect();
        for model in EmbeddingModel::ALL {
            let mut gpu = CudaEmbedder::new(model).unwrap_or_else(|e| panic!("{}: {e:#}", model.id()));
            let got = gpu.embed(&texts).unwrap();
            let want = BlasEmbedder::new(model).unwrap().embed(&texts).unwrap();
            assert_eq!(got.len(), texts.len());
            let mut worst = 1f32;
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                let cos: f32 = g.iter().zip(w).map(|(a, b)| a * b).sum();
                worst = worst.min(cos);
                assert!(cos > 0.9999, "{} text {i}: cosine {cos}", model.id());
            }
            eprintln!("{}: lowest cosine to the CPU forward {worst:.6}", model.id());
            assert_eq!(got[3], got[70], "a repeated text must embed alike");
        }
    }
}

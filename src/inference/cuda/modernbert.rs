//! gte-reranker-modernbert-base on the GPU: the encoder of [`crate::inference::blas::modernbert`]
//! on cuBLAS and the backend's kernels. A pre-norm stream grows over the 22 layers, and f16 would
//! round away what each block adds to it: it stays in f32, as everywhere in this backend. The
//! forward ends at mean pooling, and the classifier head runs on the CPU, in f32.

use std::collections::HashMap;

use anyhow::{Context, Result};
use cudarc::driver::CudaSlice;
use tokenizers::Tokenizer;

use super::{pad_group, Buffer, Device, Gpu, Out, Weights};
use crate::inference::blas::modernbert::{
    encode_pairs, global, head, GteReranker, Rope, FFN, H, HALF_WINDOW, HD, HEAD, HEADS, LAYERS, REPO,
};
use crate::inference::blas::{hf_snapshot, load_tokenizer, load_weights};
use crate::inference::Reranker;

/// Pairs per forward. A forward pads its pairs to the longest it holds, and on real chunk lengths
/// larger groups pad more than they gain.
const GROUP: usize = 8;

/// The buffers of a forward (see [`Buffer`]).
#[derive(Default)]
struct Scratch {
    ids: Buffer<i32>,
    lens: Buffer<i32>,
    /// The residual stream, and the f16 normalized copy of it the next matmul reads.
    x: Buffer<f32>,
    x16: Buffer<half::f16>,
    qkv: Buffer<half::f16>,
    scores: Buffer<half::f16>,
    ctx: Buffer<half::f16>,
    inter: Buffer<half::f16>,
    act: Buffer<half::f16>,
    pooled: Buffer<f32>,
}

/// RoPE's cos and sin, [MAX_LEN × HD/2] each, on the GPU.
struct Angles {
    cos: CudaSlice<f32>,
    sin: CudaSlice<f32>,
}

impl Angles {
    fn new(dev: &Device, rope: &Rope) -> Result<Self> {
        Ok(Self {
            cos: dev.upload(&rope.cos)?,
            sin: dev.upload(&rope.sin)?,
        })
    }

    fn addrs(&self, dev: &Device) -> (u64, u64) {
        (dev.addr(&self.cos), dev.addr(&self.sin))
    }
}

/// gte-reranker-modernbert-base on the GPU: its encoder and mean pool, then [`head`].
pub struct CudaReranker {
    tok: Tokenizer,
    dev: Device,
    w: Weights,
    /// The full layers' angles and the window layers'.
    full: Angles,
    window: Angles,
    /// The [`HEAD`] weights, kept in f32 for the CPU.
    head: HashMap<String, Vec<f32>>,
    s: Scratch,
}

impl CudaReranker {
    /// Fails where there is no usable GPU, or the weights cannot be loaded.
    pub fn new() -> Result<Self> {
        let dev = Device::new()?;
        let dir = hf_snapshot(REPO)?;
        let tok = load_tokenizer(&dir)?;
        let mut w = Weights::default();
        let mut head = HashMap::new();
        for (name, vals) in load_weights(&dir)? {
            if HEAD.contains(&name.as_str()) {
                head.insert(name, vals);
            } else if name.ends_with("norm.weight") {
                w.vector(&dev, name, &vals)?;
            } else {
                w.matrix(&dev, name, &vals)?;
            }
        }
        let full = Angles::new(&dev, &Rope::global())?;
        let window = Angles::new(&dev, &Rope::local())?;
        Ok(Self {
            tok,
            dev,
            w,
            full,
            window,
            head,
            s: Scratch::default(),
        })
    }

    /// One forward over `b` pairs padded to `l`: `ids` is [b·l] and `lens` their real lengths.
    /// Returns the [b·H] mean-pooled rows.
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
        let inter = s.inter.fit(dev, m * 2 * FFN)?;
        let act = s.act.fit(dev, m * FFN)?;
        let pooled = s.pooled.fit(dev, b * H)?;
        let m_ = |name: &str| w.m(dev, name);
        // A norm's weight, and no bias: ModernBERT's norms have none.
        let norm = |name: &str| -> Result<(u64, u64)> { Ok((w.v(dev, name)?, 0)) };
        let (full, window) = (self.full.addrs(dev), self.window.addrs(dev));

        let table = m_("model.embeddings.tok_embeddings.weight")?;
        dev.embed(ids, table, 0, 0, norm("model.embeddings.norm.weight")?, x, x16, m, l, H)?;
        for ly in 0..LAYERS {
            let p = format!("model.layers.{ly}");
            // Layer 0 has no norm before attention: the embeddings' norm, in x16, stands in for it.
            if ly > 0 {
                dev.layer_norm(x, 0, norm(&format!("{p}.attn_norm.weight"))?, 0, x16, m, H)?;
            }
            dev.linear(x16, m_(&format!("{p}.attn.Wqkv.weight"))?, qkv, m, H, 3 * H, Out::F16)?;
            let (angles, reach) = if global(ly) { (full, l) } else { (window, HALF_WINDOW) };
            dev.rope(qkv, angles, m, l, H, HD)?;
            dev.attend(qkv, lens, scores, ctx, (b, l, H, HEADS), reach)?;
            dev.linear(ctx, m_(&format!("{p}.attn.Wo.weight"))?, x, m, H, H, Out::AddF32)?;
            dev.layer_norm(x, 0, norm(&format!("{p}.mlp_norm.weight"))?, 0, x16, m, H)?;
            dev.linear(x16, m_(&format!("{p}.mlp.Wi.weight"))?, inter, m, H, 2 * FFN, Out::F16)?;
            dev.geglu(inter, act, m, FFN)?;
            dev.linear(act, m_(&format!("{p}.mlp.Wo.weight"))?, x, m, FFN, H, Out::AddF32)?;
        }
        dev.layer_norm(x, 0, norm("model.final_norm.weight")?, x, 0, m, H)?;
        dev.pool(x, lens, pooled, b, l, H, true)?;
        s.pooled.get(dev, b * H)
    }
}

impl Reranker for CudaReranker {
    fn rerank(&mut self, query: &str, docs: &[&str]) -> Result<Vec<f32>> {
        let encs = encode_pairs(&self.tok, query, docs)?;
        let mut order: Vec<usize> = (0..encs.len()).collect();
        order.sort_by_key(|&i| encs[i].get_ids().len());
        let mut scores = vec![0f32; encs.len()];
        for group in order.chunks(GROUP) {
            let (b, l, ids, lens) = pad_group(&encs, group);
            let pooled = self.forward(&ids, &lens, b, l).context("the GPU forward")?;
            for (&i, s) in group.iter().zip(head(&self.head, &pooled, b)) {
                scores[i] = s;
            }
        }
        Ok(scores)
    }
}

/// Calls of at least this many pairs bring the GPU up. Below it, a fresh process's first call ends
/// sooner on the CPU forward, since the GPU first uploads its weights and compiles its kernels.
/// Once it is up, every call runs there.
const GPU_MIN_PAIRS: usize = 8;

/// The CPU forward for small calls and the GPU for the rest, each brought up on its first call. A
/// GPU that cannot start, or fails a call, is given up on: that call and every one after run on the
/// CPU.
pub struct HybridReranker {
    cpu: Option<GteReranker>,
    gpu: Gpu<CudaReranker>,
}

impl HybridReranker {
    pub fn new() -> Result<Self> {
        // Fetch the weights now, so a failed download fails here, as an eager backend's would.
        hf_snapshot(REPO)?;
        Ok(Self {
            cpu: None,
            gpu: Gpu::Untried,
        })
    }

    fn cpu(&mut self) -> Result<&mut GteReranker> {
        if self.cpu.is_none() {
            self.cpu = Some(GteReranker::new()?);
        }
        Ok(self.cpu.as_mut().expect("just set"))
    }
}

impl Reranker for HybridReranker {
    fn rerank(&mut self, query: &str, docs: &[&str]) -> Result<Vec<f32>> {
        let on_gpu = match self.gpu {
            Gpu::Ready(_) => true,
            Gpu::Untried => docs.len() >= GPU_MIN_PAIRS,
            Gpu::Unavailable => false,
        };
        if on_gpu {
            if let Some(gpu) = self.gpu.get("reranking", CudaReranker::new) {
                match gpu.rerank(query, docs) {
                    Ok(scores) => return Ok(scores),
                    Err(e) => self.gpu.give_up("reranking", e),
                }
            }
        }
        self.cpu()?.rerank(query, docs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inference::blas::modernbert::reference;

    /// Exercise the default router even on a host without CUDA. A small call must not probe
    /// the driver. A bulk call either starts the GPU or finishes on the CPU, as a failed GPU
    /// call must also do on a machine with a working driver.
    #[test]
    fn hybrid_routes_bulk_calls_and_stays_on_cpu_after_failure() {
        let mut hybrid = HybridReranker::new().unwrap();
        let passages: Vec<_> = (0..GPU_MIN_PAIRS).map(|i| format!("passage {i}")).collect();
        let texts: Vec<_> = passages.iter().map(String::as_str).collect();
        hybrid.rerank("passage", &texts[..GPU_MIN_PAIRS - 1]).unwrap();
        assert!(matches!(hybrid.gpu, Gpu::Untried));

        let cpu = hybrid.cpu().unwrap().rerank("passage", &texts).unwrap();
        let bulk = hybrid.rerank("passage", &texts).unwrap();
        assert_eq!(bulk.len(), texts.len());
        if super::super::usable() {
            let Gpu::Ready(gpu) = &mut hybrid.gpu else {
                panic!("the bulk call did not use CUDA");
            };
            // Force a real error in the next forward, before the first kernel launch.
            gpu.w.matrices.clear();
        } else {
            assert!(matches!(hybrid.gpu, Gpu::Unavailable));
            assert_eq!(bulk, cpu);
        }
        assert_eq!(hybrid.rerank("passage", &texts).unwrap(), cpu);
        assert!(matches!(hybrid.gpu, Gpu::Unavailable));
        assert_eq!(hybrid.rerank("passage", &texts).unwrap(), cpu);
        assert!(matches!(hybrid.gpu, Gpu::Unavailable));
    }

    /// The GPU scores what transformers does, up to f16 matmuls: the card's pairs one query at a
    /// time, and the long pairs in one call, padded to their group's longest.
    #[test]
    fn gpu_logits_agree_with_transformers() {
        if !super::super::usable() {
            eprintln!("skipping: no CUDA GPU");
            return;
        }
        let mut gpu = CudaReranker::new().expect("gte weights");
        let mut got = Vec::new();
        let mut want = Vec::new();
        for (q, p, logit) in reference::CARD {
            got.extend(gpu.rerank(q, &[p]).unwrap());
            want.push(logit);
        }
        let long = reference::long();
        let docs: Vec<&str> = long.iter().map(|(p, _)| p.as_str()).collect();
        got.extend(gpu.rerank(reference::QUERY, &docs).unwrap());
        want.extend(long.iter().map(|(_, logit)| *logit));
        let worst = got.iter().zip(&want).map(|(g, w)| (g - w).abs()).fold(0f32, f32::max);
        eprintln!("largest logit difference to transformers: {worst:.2e}");
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!((g - w).abs() < 2e-2, "pair {i}: {g} against transformers' {w}");
        }
    }

    /// An encoder dropped on another thread than the one that ran it takes its context along, and
    /// with it all it held on the GPU. The device's primary context, which would keep that memory,
    /// never starts.
    #[test]
    fn a_dropped_encoder_frees_the_gpu() {
        use cudarc::driver::{result, sys};
        if !super::super::usable() {
            eprintln!("skipping: no CUDA GPU");
            return;
        }
        let mut gpu = CudaReranker::new().expect("gte weights");
        gpu.rerank(reference::QUERY, &["a passage"; GROUP]).unwrap();
        let ctx = std::sync::Arc::downgrade(&gpu.dev.ctx);
        std::thread::spawn(move || drop(gpu)).join().unwrap();
        assert!(ctx.upgrade().is_none(), "the context outlived its encoder");
        let device = result::device::get(0).unwrap();
        let (mut flags, mut active) = (0, 0);
        unsafe { sys::cuDevicePrimaryCtxGetState(device, &mut flags, &mut active) }
            .result()
            .unwrap();
        assert_eq!(
            active, 0,
            "the device's primary context started, and nothing releases it"
        );
    }
}

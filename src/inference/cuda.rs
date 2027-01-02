//! The encoders on an NVIDIA GPU: the embedder's BERT in [`bert`] and the reranker's ModernBERT in
//! [`modernbert`]. Their matmuls run on cuBLAS, and everything else in the kernels of `kernels.cu`.
//! This module holds what both share: the device and its stream, cuBLAS, the kernels, the buffers
//! resident on the GPU, and a GPU's bring-up and fallback. Linux and Windows: [`super::embedder`] and
//! [`super::reranker`] fall back to the CPU forward wherever the GPU cannot start. An encoder holds
//! a context of its own, so dropping it gives the GPU back all it took.
//!
//! Nothing of CUDA is linked. The driver and cuBLAS are loaded when a GPU is first asked for, so
//! one binary runs with or without them. The kernels come as PTX for sm_75 (the T4), the oldest
//! GPU funes runs on. The driver compiles them for the GPU it finds, newer generations included, so
//! building funes needs no CUDA toolkit. `scripts/cuda-kernels.sh` makes `kernels.ptx` from
//! `kernels.cu`.
//!
//! Matmuls read f16 and accumulate in f32, on the tensor cores. The residual stream stays in f32:
//! the matmul that ends a block adds its output to it in f32, and the norms read it in f32. Inputs
//! are sorted by length and padded only to their group's longest, rounded up to [`ROUND`].

mod bert;
mod modernbert;

use std::ffi::c_uint;
use std::sync::Arc;

use anyhow::{anyhow, Context, Result};
use cudarc::cublas::sys::{cublasComputeType_t, cublasGemmAlgo_t, cublasOperation_t, cudaDataType};
use cudarc::cublas::{result as blas, CudaBlas};
use cudarc::driver::sys::{self, cudaError_enum};
use cudarc::driver::{
    result as driver, CudaContext, CudaFunction, CudaSlice, CudaStream, DevicePtr, DeviceRepr, LaunchConfig,
    PushKernelArg, ValidAsZeroBits,
};
use cudarc::nvrtc::Ptx;
use half::f16;
use tokenizers::Encoding;

use super::MAX_LEN;

pub use self::bert::{CudaEmbedder, Hybrid};
pub use self::modernbert::{CudaReranker, HybridReranker};

/// The kernels, compiled from `kernels.cu` by `scripts/cuda-kernels.sh`.
const PTX: &str = include_str!("cuda/kernels.ptx");

/// The CPU forward's layer-norm epsilon, so both backends normalize alike.
const EPS: f32 = 1e-5;
/// Padded lengths are rounded up to a multiple of this, which keeps the attention's matrices
/// aligned for the tensor cores and bounds the shapes cuBLAS picks kernels for.
const ROUND: usize = 32;
/// Warps per block in the row kernels, `WARPS` in `kernels.cu`.
const WARPS: u32 = 4;
/// Threads per block in the elementwise kernels.
const BLOCK: u32 = 256;

/// cudarc probes several DLL names, including ones an NVIDIA installation need not have.
/// A hook may run in any checkout. Exclude the working directory from the process's default
/// DLL search once, before the first probe, keeping System32 and PATH.
#[cfg(windows)]
fn prepare_loader() -> bool {
    use std::sync::OnceLock;

    #[link(name = "kernel32")]
    extern "system" {
        fn SetDllDirectoryW(path: *const u16) -> i32;
    }
    static READY: OnceLock<bool> = OnceLock::new();
    // SAFETY: a non-null pointer to a NUL-terminated empty string.
    *READY.get_or_init(|| unsafe { SetDllDirectoryW([0u16].as_ptr()) != 0 })
}

#[cfg(not(windows))]
fn prepare_loader() -> bool {
    true
}

fn driver_present() -> bool {
    // SAFETY: loading the driver library runs no code of it but its initializers.
    prepare_loader() && unsafe { sys::is_culib_present() }
}

/// Whether this machine has an NVIDIA GPU funes could run on: a driver, and a device it sees.
fn present() -> bool {
    if !driver_present() {
        return false;
    }
    match driver::init() {
        Ok(()) => driver::device::get_count().is_ok_and(|n| n > 0),
        // CUDA_VISIBLE_DEVICES may hide every device, which says the same.
        Err(e) => e.0 != cudaError_enum::CUDA_ERROR_NO_DEVICE,
    }
}

/// Whether the GPU can start here: the driver initializes and sees a device, and cuBLAS loads.
/// [`present`] also says yes where the driver fails or cuBLAS is missing, so that funes says why it
/// runs on the CPU.
#[cfg(test)]
fn usable() -> bool {
    // SAFETY: loading the libraries runs no code of theirs but their initializers.
    let loaded = driver_present() && unsafe { cudarc::cublas::sys::is_culib_present() };
    loaded && driver::init().is_ok() && driver::device::get_count().is_ok_and(|n| n > 0)
}

/// The kernels of `kernels.cu`.
struct Kernels {
    embed: CudaFunction,
    layer_norm: CudaFunction,
    add_bias: CudaFunction,
    gelu_bias: CudaFunction,
    geglu: CudaFunction,
    rope: CudaFunction,
    softmax: CudaFunction,
    pool: CudaFunction,
}

/// A GPU ready to run an encoder: its context and stream, cuBLAS on that stream, and the kernels.
struct Device {
    ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    blas: CudaBlas,
    k: Kernels,
}

/// Where a matmul puts its product: over an f16 buffer, or added to an f32 one.
#[derive(Clone, Copy)]
enum Out {
    F16,
    AddF32,
}

impl Device {
    /// The first GPU, in a context of its own (see [`own_context`]), with cuBLAS and the kernels
    /// loaded. Fails where the driver or cuBLAS is missing, or the driver refuses the kernels.
    fn new() -> Result<Self> {
        // cudarc panics where a library it loads is missing: ask first.
        if !driver_present() {
            anyhow::bail!("no NVIDIA driver on the library path");
        }
        if !unsafe { cudarc::cublas::sys::is_culib_present() } {
            anyhow::bail!("no cuBLAS 13 or 12 on the library path");
        }
        let ctx = own_context().context("starting GPU 0")?;
        // One stream, so nothing to synchronize between streams: buffers need no events.
        // SAFETY: nothing is allocated yet.
        unsafe { ctx.disable_event_tracking() };
        let stream = ctx.default_stream();
        let module = ctx
            .load_module(Ptx::from_src(PTX))
            .context("the driver refused the kernels")?;
        let f = |name: &str| module.load_function(name).with_context(|| format!("no kernel {name}"));
        let k = Kernels {
            embed: f("embed")?,
            layer_norm: f("layer_norm")?,
            add_bias: f("add_bias")?,
            gelu_bias: f("gelu_bias")?,
            geglu: f("geglu")?,
            rope: f("rope")?,
            softmax: f("softmax")?,
            pool: f("pool")?,
        };
        let blas = CudaBlas::new(stream.clone()).context("starting cuBLAS")?;
        Ok(Self { ctx, stream, blas, k })
    }

    /// Make the GPU current on this thread, which cuBLAS needs: an encoder may move between threads
    /// from one call to the next.
    fn bind(&self) -> Result<()> {
        Ok(self.ctx.bind_to_thread()?)
    }

    /// `vals` on the GPU.
    fn upload<T: DeviceRepr>(&self, vals: &[T]) -> Result<CudaSlice<T>> {
        Ok(self.stream.clone_htod(vals)?)
    }

    /// The first `len` values of `buf`, once the work queued before is done.
    fn download<T: DeviceRepr + Default + Clone>(&self, buf: &CudaSlice<T>, len: usize) -> Result<Vec<T>> {
        let mut host = vec![T::default(); len];
        self.stream.memcpy_dtoh(&buf.slice(..len), &mut host)?;
        // A copy to pageable memory may return before it is done.
        self.stream.synchronize()?;
        Ok(host)
    }

    /// A buffer's raw address on the GPU.
    fn addr<T>(&self, buf: &CudaSlice<T>) -> u64 {
        // Without event tracking, handing out the address records nothing.
        buf.device_ptr(&self.stream).0
    }

    /// y[m, n] = x[m, k] · w[n, k]ᵀ, row-major: f16 inputs, f32 accumulation, and y as `out` says.
    /// A linear's weight is [out, in] as the checkpoint stores it.
    #[allow(clippy::too_many_arguments)]
    fn linear(&self, x: u64, w: u64, y: u64, m: usize, k: usize, n: usize, out: Out) -> Result<()> {
        // cuBLAS is column-major, where y holds yᵀ = w·xᵀ: w read as stored is wᵀ, so transposed.
        let (beta, y_type) = match out {
            Out::F16 => (0.0f32, cudaDataType::CUDA_R_16F),
            Out::AddF32 => (1.0f32, cudaDataType::CUDA_R_32F),
        };
        let one = 1.0f32;
        unsafe {
            blas::gemm_ex(
                *self.blas.handle(),
                cublasOperation_t::CUBLAS_OP_T,
                cublasOperation_t::CUBLAS_OP_N,
                n as i32,
                m as i32,
                k as i32,
                (&one as *const f32).cast(),
                w as *const _,
                cudaDataType::CUDA_R_16F,
                k as i32,
                x as *const _,
                cudaDataType::CUDA_R_16F,
                k as i32,
                (&beta as *const f32).cast(),
                y as *mut _,
                y_type,
                n as i32,
                cublasComputeType_t::CUBLAS_COMPUTE_32F,
                cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
            )?;
        }
        Ok(())
    }

    /// `batch` products of `stride`-apart matrices, column-major as cuBLAS takes them:
    /// c = α·op(a)·op(b), f16 throughout with f32 accumulation. Each matrix is given as (address,
    /// leading dimension, stride).
    #[allow(clippy::too_many_arguments)]
    fn batched(
        &self,
        (ta, tb): (cublasOperation_t, cublasOperation_t),
        (m, n, k): (usize, usize, usize),
        alpha: f32,
        a: (u64, usize, usize),
        b: (u64, usize, usize),
        c: (u64, usize, usize),
        batch: usize,
    ) -> Result<()> {
        let zero = 0.0f32;
        let f16 = cudaDataType::CUDA_R_16F;
        unsafe {
            blas::gemm_strided_batched_ex(
                *self.blas.handle(),
                ta,
                tb,
                m as i32,
                n as i32,
                k as i32,
                (&alpha as *const f32).cast(),
                a.0 as *const _,
                f16,
                a.1 as i32,
                a.2 as i64,
                b.0 as *const _,
                f16,
                b.1 as i32,
                b.2 as i64,
                (&zero as *const f32).cast(),
                c.0 as *mut _,
                f16,
                c.1 as i32,
                c.2 as i64,
                batch as i32,
                cublasComputeType_t::CUBLAS_COMPUTE_32F,
                cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
            )?;
        }
        Ok(())
    }

    /// Self-attention over `b` sequences of `l` positions: from qkv [b·l, 3h], each row q | k | v
    /// with the heads side by side in each, into ctx [b·l, h]. One head at a time through `scores`
    /// [b, l, l]: a query sees the keys before its sequence's length in `lens` and within `window`
    /// positions of its own.
    #[allow(clippy::too_many_arguments)]
    fn attend(
        &self,
        qkv: u64,
        lens: u64,
        scores: u64,
        ctx: u64,
        (b, l, h, heads): (usize, usize, usize, usize),
        window: usize,
    ) -> Result<()> {
        use cublasOperation_t::{CUBLAS_OP_N as N, CUBLAS_OP_T as T};
        let hd = h / heads;
        let half = std::mem::size_of::<f16>() as u64;
        let seq = l * 3 * h;
        for head in 0..heads {
            let at = |part: usize| qkv + ((part * h + head * hd) as u64) * half;
            // scores[s][i][j] = q_i·k_j/√hd, which column-major is kᵀ·q for each sequence s.
            self.batched(
                (T, N),
                (l, l, hd),
                1.0 / (hd as f32).sqrt(),
                (at(1), 3 * h, seq),
                (at(0), 3 * h, seq),
                (scores, l, l * l),
                b,
            )?;
            self.softmax(scores, lens, b * l, l, window)?;
            // ctx[s][i][head] = Σ_j p_ij·v_j, which column-major is vᵀ·pᵀ.
            self.batched(
                (N, N),
                (hd, l, l),
                1.0,
                (at(2), 3 * h, seq),
                (scores, l, l * l),
                (ctx + (head * hd) as u64 * half, h, l * h),
                b,
            )?;
        }
        Ok(())
    }

    /// Embeddings into x and x16: see `embed` in `kernels.cu`. `pos` and `type0` are null for an
    /// encoder without them, `beta` for a norm without a bias.
    #[allow(clippy::too_many_arguments)]
    fn embed(
        &self,
        ids: u64,
        table: u64,
        pos: u64,
        type0: u64,
        (gamma, beta): (u64, u64),
        x: u64,
        x16: u64,
        rows: usize,
        l: usize,
        h: usize,
    ) -> Result<()> {
        let (rows, l, h) = (rows as i32, l as i32, h as i32);
        let mut call = self.stream.launch_builder(&self.k.embed);
        call.arg(&ids)
            .arg(&table)
            .arg(&pos)
            .arg(&type0)
            .arg(&gamma)
            .arg(&beta)
            .arg(&EPS);
        call.arg(&x).arg(&x16).arg(&rows).arg(&l).arg(&h);
        unsafe { call.launch(row_launch(rows as usize)) }?;
        Ok(())
    }

    /// Layer norm of each row of x, plus `bias` where it is not null, into out32 and out16: see
    /// `layer_norm` in `kernels.cu`.
    #[allow(clippy::too_many_arguments)]
    fn layer_norm(
        &self,
        x: u64,
        bias: u64,
        (gamma, beta): (u64, u64),
        out32: u64,
        out16: u64,
        rows: usize,
        h: usize,
    ) -> Result<()> {
        let (r, h) = (rows as i32, h as i32);
        let mut call = self.stream.launch_builder(&self.k.layer_norm);
        call.arg(&x)
            .arg(&bias)
            .arg(&gamma)
            .arg(&beta)
            .arg(&EPS)
            .arg(&out32)
            .arg(&out16)
            .arg(&r)
            .arg(&h);
        unsafe { call.launch(row_launch(rows)) }?;
        Ok(())
    }

    /// y += bias, over rows of n.
    fn add_bias(&self, y: u64, bias: u64, rows: usize, n: usize) -> Result<()> {
        self.elementwise(&self.k.add_bias, y, bias, rows * n, n)
    }

    /// y = GELU(y + bias), over rows of n.
    fn gelu_bias(&self, y: u64, bias: u64, rows: usize, n: usize) -> Result<()> {
        self.elementwise(&self.k.gelu_bias, y, bias, rows * n, n)
    }

    /// act [rows, ffn] = GeGLU of inter [rows, 2·ffn].
    fn geglu(&self, inter: u64, act: u64, rows: usize, ffn: usize) -> Result<()> {
        self.elementwise(&self.k.geglu, inter, act, rows * ffn, ffn)
    }

    /// One of the kernels that take two buffers, a count of values and a row width.
    fn elementwise(&self, f: &CudaFunction, a: u64, b: u64, total: usize, n: usize) -> Result<()> {
        let (count, n) = (total as i64, n as i32);
        let mut call = self.stream.launch_builder(f);
        call.arg(&a).arg(&b).arg(&count).arg(&n);
        unsafe { call.launch(spread(total)) }?;
        Ok(())
    }

    /// RoPE on the q and k of qkv [rows, 3h], by the angles of `cos` and `sin` [MAX_LEN, hd/2].
    #[allow(clippy::too_many_arguments)]
    fn rope(&self, qkv: u64, (cos, sin): (u64, u64), rows: usize, l: usize, h: usize, hd: usize) -> Result<()> {
        let (r, l, h, hd) = (rows as i32, l as i32, h as i32, hd as i32);
        let mut call = self.stream.launch_builder(&self.k.rope);
        call.arg(&qkv).arg(&cos).arg(&sin).arg(&r).arg(&l).arg(&h).arg(&hd);
        unsafe { call.launch(spread(rows * h as usize)) }?;
        Ok(())
    }

    /// Softmax over each row of one head's scores [rows, l]: see `softmax` in `kernels.cu`.
    fn softmax(&self, scores: u64, lens: u64, rows: usize, l: usize, window: usize) -> Result<()> {
        let (r, l, window) = (rows as i32, l as i32, window as i32);
        let mut call = self.stream.launch_builder(&self.k.softmax);
        call.arg(&scores).arg(&lens).arg(&r).arg(&l).arg(&window);
        unsafe { call.launch(row_launch(rows)) }?;
        Ok(())
    }

    /// Each of the `b` sequences of x [b·l, h] pooled into out [b, h]: its first row, or with `mean`
    /// the mean of its real ones.
    #[allow(clippy::too_many_arguments)]
    fn pool(&self, x: u64, lens: u64, out: u64, b: usize, l: usize, h: usize, mean: bool) -> Result<()> {
        let (l, h, mean) = (l as i32, h as i32, mean as i32);
        let mut call = self.stream.launch_builder(&self.k.pool);
        call.arg(&x).arg(&lens).arg(&out).arg(&l).arg(&h).arg(&mean);
        let cfg = LaunchConfig {
            grid_dim: (b as u32, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe { call.launch(cfg) }?;
        Ok(())
    }
}

impl Drop for Device {
    fn drop(&mut self) {
        // An encoder may be dropped on another thread than the one that ran it. cuBLAS's teardown,
        // and the frees of the encoder's buffers after it, need the context current there.
        let _ = self.ctx.bind_to_thread();
    }
}

/// A new context on the first GPU, destroyed with its last holder, which frees all the GPU memory
/// it took. The device's primary context stays alive once cuBLAS has started on it, and keeps about
/// 250 MiB after the encoder is gone.
fn own_context() -> Result<Arc<CudaContext>> {
    driver::init()?;
    let device = driver::device::get(0)?;
    // `from_raw_context` reads this before it owns the context. Read here first, before the context
    // exists, so that the wrapper fails only once it owns the context, which it then destroys.
    let pools = sys::CUdevice_attribute_enum::CU_DEVICE_ATTRIBUTE_MEMORY_POOLS_SUPPORTED;
    unsafe { driver::device::get_attribute(device, pools) }?;
    // cuCtxCreate_v2, which every driver keeps for the binaries built against it. cudarc's CUDA 13
    // bindings have only v4 (its `new_non_primary`), which drivers older than CUDA 12.5 lack.
    type Create = unsafe extern "C" fn(*mut sys::CUcontext, c_uint, sys::CUdevice) -> sys::CUresult;
    // SAFETY: the driver library is loaded, and the symbol has this signature in every driver.
    let create = unsafe { sys::culib().get::<Create>(b"cuCtxCreate_v2") }?;
    let mut raw = std::ptr::null_mut();
    unsafe { create(&mut raw, 0, device) }.result()?;
    // SAFETY: a context just created on `device`, handed over whole.
    let ctx = unsafe { CudaContext::from_raw_context(0, device, raw) }?;
    Ok(ctx)
}

/// A launch of the row kernels: a warp per row.
fn row_launch(rows: usize) -> LaunchConfig {
    LaunchConfig {
        grid_dim: ((rows as u32).div_ceil(WARPS), 1, 1),
        block_dim: (32 * WARPS, 1, 1),
        shared_mem_bytes: 0,
    }
}

/// A launch of the elementwise kernels: a thread per value.
fn spread(total: usize) -> LaunchConfig {
    LaunchConfig {
        grid_dim: ((total as u32).div_ceil(BLOCK), 1, 1),
        block_dim: (BLOCK, 1, 1),
        shared_mem_bytes: 0,
    }
}

/// An encoder's weights on the GPU, by their checkpoint names: the matrices in f16, which the
/// matmuls read, and the vectors (biases, norms) in f32.
#[derive(Default)]
struct Weights {
    matrices: std::collections::HashMap<String, CudaSlice<f16>>,
    vectors: std::collections::HashMap<String, CudaSlice<f32>>,
}

impl Weights {
    fn matrix(&mut self, dev: &Device, name: String, vals: &[f32]) -> Result<()> {
        let halves: Vec<f16> = vals.iter().map(|&v| f16::from_f32(v)).collect();
        self.matrices.insert(name, dev.upload(&halves)?);
        Ok(())
    }

    fn vector(&mut self, dev: &Device, name: String, vals: &[f32]) -> Result<()> {
        self.vectors.insert(name, dev.upload(vals)?);
        Ok(())
    }

    /// A matrix's address.
    fn m(&self, dev: &Device, name: &str) -> Result<u64> {
        let buf = self
            .matrices
            .get(name)
            .ok_or_else(|| anyhow!("missing weight {name}"))?;
        Ok(dev.addr(buf))
    }

    /// A vector's address.
    fn v(&self, dev: &Device, name: &str) -> Result<u64> {
        let buf = self.vectors.get(name).ok_or_else(|| anyhow!("missing weight {name}"))?;
        Ok(dev.addr(buf))
    }
}

/// A forward's buffer on the GPU, grown to the largest forward so far and kept for the next.
struct Buffer<T>(Option<CudaSlice<T>>);

impl<T> Default for Buffer<T> {
    fn default() -> Self {
        Self(None)
    }
}

impl<T: DeviceRepr + ValidAsZeroBits> Buffer<T> {
    /// The buffer's address, once it holds at least `len` values.
    fn fit(&mut self, dev: &Device, len: usize) -> Result<u64> {
        if self.0.as_ref().is_none_or(|b| b.len() < len) {
            self.0 = None;
            self.0 = Some(dev.stream.alloc_zeros(len)?);
        }
        Ok(dev.addr(self.0.as_ref().expect("just fitted")))
    }

    /// Copy `vals` to the start of the buffer, grown to hold them, and return its address.
    fn put(&mut self, dev: &Device, vals: &[T]) -> Result<u64> {
        let at = self.fit(dev, vals.len())?;
        dev.stream.memcpy_htod(vals, self.0.as_mut().expect("just fitted"))?;
        Ok(at)
    }

    /// The buffer's first `len` values.
    fn get(&self, dev: &Device, len: usize) -> Result<Vec<T>>
    where
        T: Default + Clone,
    {
        dev.download(self.0.as_ref().context("an empty buffer")?, len)
    }
}

/// The sequences of `group`, length-sorted, laid out for one forward as (b, l, ids, lens): ids is
/// [b·l], every sequence padded with id 0 to the group's longest rounded up to [`ROUND`], and lens
/// holds each sequence's real length.
fn pad_group(encs: &[Encoding], group: &[usize]) -> (usize, usize, Vec<i32>, Vec<i32>) {
    let lens: Vec<i32> = group.iter().map(|&i| encs[i].get_ids().len() as i32).collect();
    let longest = lens.iter().copied().max().unwrap_or(1) as usize;
    let l = (longest.div_ceil(ROUND).max(1) * ROUND).min(MAX_LEN);
    let mut ids = vec![0i32; group.len() * l];
    for (row, &i) in group.iter().enumerate() {
        for (t, &id) in encs[i].get_ids().iter().enumerate() {
            ids[row * l + t] = id as i32;
        }
    }
    (group.len(), l, ids, lens)
}

/// A GPU encoder, brought up on its first use. One that cannot start, or fails a call, is not tried
/// again.
enum Gpu<T> {
    Untried,
    Ready(Box<T>),
    Unavailable,
}

impl<T> Gpu<T> {
    /// The encoder, started with `start` if it was never tried. A machine without a GPU goes on
    /// without one silently. `what` names the work in the note a GPU that fails to start leaves.
    fn get(&mut self, what: &str, start: impl FnOnce() -> Result<T>) -> Option<&mut T> {
        if let Gpu::Untried = self {
            *self = if !present() {
                Gpu::Unavailable
            } else {
                match start() {
                    Ok(gpu) => Gpu::Ready(Box::new(gpu)),
                    Err(e) => {
                        eprintln!("note: {what} on the CPU — the GPU is unavailable: {e:#}");
                        Gpu::Unavailable
                    }
                }
            };
        }
        match self {
            Gpu::Ready(gpu) => Some(gpu),
            _ => None,
        }
    }

    /// Stop using the GPU after it failed a call.
    fn give_up(&mut self, what: &str, e: anyhow::Error) {
        eprintln!("note: {what} on the CPU — the GPU failed: {e:#}");
        *self = Gpu::Unavailable;
    }
}

#[cfg(test)]
mod tests {
    use sha2::{Digest, Sha256};

    /// The PTX the build embeds was compiled from the kernels.cu beside it: whoever edits the
    /// kernels runs `scripts/cuda-kernels.sh`.
    #[test]
    fn ptx_is_compiled_from_the_kernels_source() {
        let source = include_bytes!("cuda/kernels.cu");
        let stamp = format!("// sha256 of kernels.cu: {}", hex::encode(Sha256::digest(source)));
        assert_eq!(
            super::PTX.lines().next(),
            Some(stamp.as_str()),
            "kernels.ptx is stale: run scripts/cuda-kernels.sh"
        );
    }
}

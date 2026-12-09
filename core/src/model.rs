//! Decoder-only transformer for llama-family GGUF models (llama, qwen2, qwen3, smollm…).

use crate::gguf::{type_block, type_name, Gguf};
use crate::quant::{dequant_row, dot_rows, QAct};

#[derive(Clone, Copy)]
pub struct W {
    pub ty: u32,
    pub ptr: *const u8,
    pub len: usize,
    pub cols: usize,
    pub rows: usize,
}

impl W {
    pub(crate) fn data(&self) -> &'static [u8] {
        unsafe { core::slice::from_raw_parts(self.ptr, self.len) }
    }
    pub(crate) fn row(&self, r: usize) -> &'static [u8] {
        let (be, bb) = type_block(self.ty).unwrap();
        let rb = self.cols / be * bb;
        &self.data()[r * rb..(r + 1) * rb]
    }
    pub(crate) fn f32s(&self) -> Vec<f32> {
        let mut v = vec![0f32; self.cols * self.rows];
        for r in 0..self.rows {
            dequant_row(self.ty, self.row(r), &mut v[r * self.cols..(r + 1) * self.cols]);
        }
        v
    }
}

struct Layer {
    attn_norm: Vec<f32>,
    wq: W,
    wk: W,
    wv: W,
    wo: W,
    bq: Option<Vec<f32>>,
    bk: Option<Vec<f32>>,
    bv: Option<Vec<f32>>,
    q_norm: Option<Vec<f32>>,
    k_norm: Option<Vec<f32>>,
    ffn_norm: Vec<f32>,
    w_gate: W,
    w_up: W,
    w_down: W,
}

#[derive(Clone, Debug)]
pub struct Config {
    pub arch: String,
    pub name: String,
    pub dim: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub ffn_dim: usize,
    pub vocab: usize,
    pub eps: f32,
    pub rope_base: f32,
    pub neox: bool,
    pub train_ctx: usize,
    pub ctx: usize,
    pub file_type: String,
}

pub const SUPPORTED_ARCHS: [&str; 3] = ["llama", "qwen2", "qwen3"];

pub struct Model {
    pub cfg: Config,
    embd: W,
    out_norm: Vec<f32>,
    output: W,
    layers: Vec<Layer>,
    rope_inv: Vec<f32>, // per pair frequency
    // KV cache: [layer][pos][kv_dim] in symmetric int8 with per-head f32 scales
    kc: Vec<i8>,
    vc: Vec<i8>,
    ks: Vec<f32>,
    vs: Vec<f32>,
    pub pos: usize,
}

pub(crate) fn tensor_with(g: &Gguf, resolve: &dyn Fn(&str, &crate::gguf::TensorInfo) -> *const u8, name: &str) -> Result<W, String> {
    let t = g.tensors.get(name).ok_or_else(|| format!("missing tensor {name}"))?;
    if type_block(t.ty).is_none() {
        return Err(format!("tensor {name} has unsupported type {}", t.ty));
    }
    Ok(W {
        ty: t.ty,
        ptr: resolve(name, t),
        len: t.nbytes,
        cols: t.dims[0] as usize,
        // higher dims (e.g. conv kernels [kw,kh,cin,cout]) fold into rows; cols stays ne0
        rows: t.dims[1..].iter().product::<u64>().max(1) as usize,
    })
}

pub(crate) fn vecf_with(g: &Gguf, resolve: &dyn Fn(&str, &crate::gguf::TensorInfo) -> *const u8, name: &str) -> Result<Vec<f32>, String> {
    Ok(tensor_with(g, resolve, name)?.f32s())
}

fn opt_vecf_with(g: &Gguf, resolve: &dyn Fn(&str, &crate::gguf::TensorInfo) -> *const u8, name: &str) -> Option<Vec<f32>> {
    if g.tensors.contains_key(name) {
        vecf_with(g, resolve, name).ok()
    } else {
        None
    }
}

fn rmsnorm(out: &mut [f32], x: &[f32], w: &[f32], eps: f32) {
    let mut ss = 0f32;
    for v in x {
        ss += v * v;
    }
    let s = 1.0 / (ss / x.len() as f32 + eps).sqrt();
    for i in 0..x.len() {
        out[i] = x[i] * s * w[i];
    }
}

fn rmsnorm_inplace(x: &mut [f32], w: &[f32], eps: f32) {
    let mut ss = 0f32;
    for v in x.iter() {
        ss += v * v;
    }
    let s = 1.0 / (ss / x.len() as f32 + eps).sqrt();
    for i in 0..x.len() {
        x[i] *= s * w[i];
    }
}

struct SyncMutPtr(*mut f32);
unsafe impl Sync for SyncMutPtr {}
impl SyncMutPtr {
    #[inline(always)]
    unsafe fn write(&self, idx: usize, val: f32) {
        *self.0.add(idx) = val;
    }
}

/// out[b*rows + r] = W.row(r) · xs[b]
pub(crate) fn matmul(w: &W, xs: &[QAct], out: &mut [f32]) {
    let rows = w.rows;
    let ty = w.ty;
    let (be, bb) = type_block(ty).unwrap();
    let rb = w.cols / be * bb;
    let data = w.data();
    let out_ptr = SyncMutPtr(out.as_mut_ptr());
    crate::pool::parallel_for(rows, |r0, r1| {
        let mut stack = [0f32; 64];
        let mut heap = Vec::new();
        let tmp: &mut [f32] = if xs.len() <= stack.len() {
            &mut stack[..xs.len()]
        } else {
            heap.resize(xs.len(), 0.0);
            &mut heap
        };
        for r in r0..r1 {
            dot_rows(ty, &data[r * rb..(r + 1) * rb], xs, tmp);
            for (b, v) in tmp.iter().enumerate() {
                unsafe {
                    out_ptr.write(b * rows + r, *v);
                }
            }
        }
    });
}

/// Bytes still available for allocations (the model file is already in memory).
#[cfg(target_arch = "wasm32")]
fn memory_budget() -> u64 {
    const LIMIT: u64 = 4 << 30; // --max-memory in .cargo/config.toml
    const SCRATCH: u64 = 160 << 20; // activations, logits, allocator slack
    let used = core::arch::wasm32::memory_size(0) as u64 * 65536;
    LIMIT.saturating_sub(used).saturating_sub(SCRATCH)
}
#[cfg(not(target_arch = "wasm32"))]
fn memory_budget() -> u64 {
    u64::MAX
}

/// Context length to allocate: what was asked, capped by the model's training context and by
/// the KV cache that fits in `budget` bytes. Errors if not even 256 tokens fit.
pub fn fit_ctx(ctx_req: usize, train_ctx: usize, kv_per_token: u64, budget: u64) -> Result<usize, String> {
    let fits = (budget / kv_per_token.max(1)).min(usize::MAX as u64) as usize;
    let ctx = ctx_req.min(train_ctx).max(256).min(fits);
    if ctx < 256 {
        return Err(format!("not enough memory for the KV cache ({} MB free after loading the model)", budget >> 20));
    }
    Ok(ctx)
}

impl Model {
    pub fn load(g: &Gguf, base: *const u8, ctx_req: usize) -> Result<Model, String> {
        Self::load_with(g, &|_, t| unsafe { base.add(t.offset as usize) }, ctx_req)
    }

    pub fn load_with(
        g: &Gguf,
        resolve: &dyn Fn(&str, &crate::gguf::TensorInfo) -> *const u8,
        ctx_req: usize,
    ) -> Result<Model, String> {
        Self::load_impl(g, resolve, ctx_req, true)
    }

    pub fn load_gpu(
        g: &Gguf,
        resolve_small: &dyn Fn(&str, &crate::gguf::TensorInfo) -> *const u8,
        ctx_req: usize,
    ) -> Result<Model, String> {
        Self::load_impl(g, resolve_small, ctx_req, false)
    }

    fn load_impl(
        g: &Gguf,
        resolve: &dyn Fn(&str, &crate::gguf::TensorInfo) -> *const u8,
        ctx_req: usize,
        alloc_kv: bool,
    ) -> Result<Model, String> {
        let arch = g.get_s("general.architecture").unwrap_or("llama").to_string();
        if !SUPPORTED_ARCHS.contains(&arch.as_str()) {
            return Err(format!(
                "architecture '{arch}' is not supported (supported: llama, qwen2, qwen3, mistral)"
            ));
        }
        let k = |s: &str| format!("{arch}.{s}");
        let dim = g.get_u(&k("embedding_length")).ok_or("missing embedding_length")? as usize;
        let n_layers = g.get_u(&k("block_count")).ok_or("missing block_count")? as usize;
        let n_heads = g.get_u(&k("attention.head_count")).ok_or("missing head_count")? as usize;
        let n_kv_heads = g.get_u(&k("attention.head_count_kv")).unwrap_or(n_heads as u64) as usize;
        let head_dim = g.get_u(&k("attention.key_length")).unwrap_or((dim / n_heads) as u64) as usize;
        let ffn_dim = g.get_u(&k("feed_forward_length")).unwrap_or(0) as usize;
        let eps = g.get_f(&k("attention.layer_norm_rms_epsilon")).unwrap_or(1e-5) as f32;
        let rope_base = g.get_f(&k("rope.freq_base")).unwrap_or(10000.0) as f32;
        let train_ctx = g.get_u(&k("context_length")).unwrap_or(2048) as usize;
        let neox = arch != "llama";
        let name = g.get_s("general.name").unwrap_or("model").to_string();

        let embd = tensor_with(g, resolve, "token_embd.weight")?;
        let vocab = embd.rows;
        let output = if g.tensors.contains_key("output.weight") {
            tensor_with(g, resolve, "output.weight")?
        } else {
            embd
        };
        let out_norm = vecf_with(g, resolve, "output_norm.weight")?;
        let mut layers = Vec::with_capacity(n_layers);
        let mut ftypes = std::collections::BTreeMap::new();
        for l in 0..n_layers {
            let p = |s: &str| format!("blk.{l}.{s}");
            let layer = Layer {
                attn_norm: vecf_with(g, resolve, &p("attn_norm.weight"))?,
                wq: tensor_with(g, resolve, &p("attn_q.weight"))?,
                wk: tensor_with(g, resolve, &p("attn_k.weight"))?,
                wv: tensor_with(g, resolve, &p("attn_v.weight"))?,
                wo: tensor_with(g, resolve, &p("attn_output.weight"))?,
                bq: opt_vecf_with(g, resolve, &p("attn_q.bias")),
                bk: opt_vecf_with(g, resolve, &p("attn_k.bias")),
                bv: opt_vecf_with(g, resolve, &p("attn_v.bias")),
                q_norm: opt_vecf_with(g, resolve, &p("attn_q_norm.weight")),
                k_norm: opt_vecf_with(g, resolve, &p("attn_k_norm.weight")),
                ffn_norm: vecf_with(g, resolve, &p("ffn_norm.weight"))?,
                w_gate: tensor_with(g, resolve, &p("ffn_gate.weight"))?,
                w_up: tensor_with(g, resolve, &p("ffn_up.weight"))?,
                w_down: tensor_with(g, resolve, &p("ffn_down.weight"))?,
            };
            for w in [&layer.wq, &layer.wk, &layer.wv, &layer.wo, &layer.w_gate, &layer.w_up, &layer.w_down] {
                *ftypes.entry(type_name(w.ty)).or_insert(0usize) += 1;
            }
            layers.push(layer);
        }
        let ffn_dim = if ffn_dim == 0 { layers[0].w_gate.rows } else { ffn_dim };
        let file_type = ftypes
            .iter()
            .map(|(k, v)| format!("{k}×{v}"))
            .collect::<Vec<_>>()
            .join(" ");

        let half = head_dim / 2;
        let freq_factors = opt_vecf_with(g, resolve, "rope_freqs.weight");
        let mut rope_inv = vec![0f32; half];
        for i in 0..half {
            let mut f = 1.0 / rope_base.powf((2 * i) as f32 / head_dim as f32);
            if let Some(ff) = &freq_factors {
                if i < ff.len() {
                    f /= ff[i];
                }
            }
            rope_inv[i] = f;
        }
        let kv_dim = n_kv_heads * head_dim;
        let ctx = if alloc_kv {
            // K and V in int8 + f32 scale per kv head, every layer
            let kv_per_token = (n_layers * (kv_dim * 2 + n_kv_heads * 8)) as u64;
            fit_ctx(ctx_req, train_ctx, kv_per_token, memory_budget())?
        } else {
            ctx_req.min(train_ctx).max(256)
        };
        let cfg = Config {
            arch,
            name,
            dim,
            n_layers,
            n_heads,
            n_kv_heads,
            head_dim,
            ffn_dim,
            vocab,
            eps,
            rope_base,
            neox,
            train_ctx,
            ctx,
            file_type,
        };
        Ok(Model {
            kc: if alloc_kv { vec![0i8; n_layers * ctx * kv_dim] } else { Vec::new() },
            vc: if alloc_kv { vec![0i8; n_layers * ctx * kv_dim] } else { Vec::new() },
            ks: if alloc_kv { vec![0f32; n_layers * ctx * n_kv_heads] } else { Vec::new() },
            vs: if alloc_kv { vec![0f32; n_layers * ctx * n_kv_heads] } else { Vec::new() },
            cfg,
            embd,
            out_norm,
            output,
            layers,
            rope_inv,
            pos: 0,
        })
    }

    fn rope(&self, v: &mut [f32], pos: usize) {
        let hd = self.cfg.head_dim;
        let half = hd / 2;
        for h in 0..v.len() / hd {
            let x = &mut v[h * hd..(h + 1) * hd];
            for i in 0..half {
                let th = pos as f32 * self.rope_inv[i];
                let (s, c) = th.sin_cos();
                let (a, b) = if self.cfg.neox { (i, i + half) } else { (2 * i, 2 * i + 1) };
                let x0 = x[a];
                let x1 = x[b];
                x[a] = x0 * c - x1 * s;
                x[b] = x0 * s + x1 * c;
            }
        }
    }

    /// Run a batch of tokens starting at self.pos; returns logits of the last token.
    /// Token embedding rows for `toks` (bsz × dim).
    pub fn embed(&self, toks: &[u32]) -> Vec<f32> {
        let dim = self.cfg.dim;
        let mut x = vec![0f32; toks.len() * dim];
        for (b, &t) in toks.iter().enumerate() {
            let t = (t as usize).min(self.cfg.vocab - 1);
            dequant_row(self.embd.ty, self.embd.row(t), &mut x[b * dim..(b + 1) * dim]);
        }
        x
    }

    pub fn run(&mut self, toks: &[u32], want_logits: bool) -> Vec<f32> {
        let x = self.embed(toks);
        self.run_embd(x, want_logits)
    }

    /// Forward pass over input embeddings (bsz × dim), e.g. token embeddings mixed with
    /// projected image features. Appends to the KV cache at the current position.
    pub fn run_embd(&mut self, mut x: Vec<f32>, want_logits: bool) -> Vec<f32> {
        let c = self.cfg.clone();
        let (dim, hd, nh, nkv) = (c.dim, c.head_dim, c.n_heads, c.n_kv_heads);
        let bsz = x.len() / dim;
        let q_dim = nh * hd;
        let kv_dim = nkv * hd;
        let p0 = self.pos;
        assert!(p0 + bsz <= c.ctx, "context overflow");
        let mut hbuf = vec![0f32; dim.max(c.ffn_dim)];
        let mut acts: Vec<QAct> = (0..bsz).map(|_| QAct::default()).collect();
        let mut q = vec![0f32; bsz * q_dim];
        let mut kk = vec![0f32; bsz * kv_dim];
        let mut vv = vec![0f32; bsz * kv_dim];
        let mut att_out = vec![0f32; bsz * q_dim];
        let mut proj = vec![0f32; bsz * dim];
        let mut gate = vec![0f32; bsz * c.ffn_dim];
        let mut up = vec![0f32; bsz * c.ffn_dim];
        let mut scores = vec![0f32; p0 + bsz];
        let scale = 1.0 / (hd as f32).sqrt();
        let group = nh / nkv;

        for li in 0..c.n_layers {
            let layer = &self.layers[li];
            for b in 0..bsz {
                rmsnorm(&mut hbuf[..dim], &x[b * dim..(b + 1) * dim], &layer.attn_norm, c.eps);
                acts[b].quantize(&hbuf[..dim]);
            }
            matmul(&layer.wq, &acts, &mut q);
            matmul(&layer.wk, &acts, &mut kk);
            matmul(&layer.wv, &acts, &mut vv);
            for b in 0..bsz {
                let qb = &mut q[b * q_dim..(b + 1) * q_dim];
                let kb = &mut kk[b * kv_dim..(b + 1) * kv_dim];
                let vb = &mut vv[b * kv_dim..(b + 1) * kv_dim];
                if let Some(bias) = &layer.bq {
                    for i in 0..q_dim {
                        qb[i] += bias[i];
                    }
                }
                if let Some(bias) = &layer.bk {
                    for i in 0..kv_dim {
                        kb[i] += bias[i];
                    }
                }
                if let Some(bias) = &layer.bv {
                    for i in 0..kv_dim {
                        vb[i] += bias[i];
                    }
                }
                if let Some(nw) = &layer.q_norm {
                    for h in 0..nh {
                        rmsnorm_inplace(&mut qb[h * hd..(h + 1) * hd], nw, c.eps);
                    }
                }
                if let Some(nw) = &layer.k_norm {
                    for h in 0..nkv {
                        rmsnorm_inplace(&mut kb[h * hd..(h + 1) * hd], nw, c.eps);
                    }
                }
            }
            for b in 0..bsz {
                let pos = p0 + b;
                let mut qb = q[b * q_dim..(b + 1) * q_dim].to_vec();
                self.rope(&mut qb, pos);
                q[b * q_dim..(b + 1) * q_dim].copy_from_slice(&qb);
                let mut kb = kk[b * kv_dim..(b + 1) * kv_dim].to_vec();
                self.rope(&mut kb, pos);
                let off = (li * c.ctx + pos) * kv_dim;
                let soff = (li * c.ctx + pos) * nkv;
                let vb = &vv[b * kv_dim..(b + 1) * kv_dim];
                for kvh in 0..nkv {
                    let hs = kvh * hd;
                    self.ks[soff + kvh] = quant_kv_head(&kb[hs..hs + hd], &mut self.kc[off + hs..off + hs + hd]);
                    self.vs[soff + kvh] = quant_kv_head(&vb[hs..hs + hd], &mut self.vc[off + hs..off + hs + hd]);
                }
            }
            // attention
            let lbase = li * c.ctx * kv_dim;
            let s_lbase = li * c.ctx * nkv;
            for b in 0..bsz {
                let n = p0 + b + 1;
                for h in 0..nh {
                    let kvh = h / group;
                    let qh = &q[b * q_dim + h * hd..b * q_dim + (h + 1) * hd];
                    let mut mx = f32::NEG_INFINITY;
                    for t in 0..n {
                        let kt = &self.kc[lbase + t * kv_dim + kvh * hd..lbase + t * kv_dim + (kvh + 1) * hd];
                        let mut s = 0f32;
                        for i in 0..hd {
                            s += qh[i] * (kt[i] as f32);
                        }
                        s *= self.ks[s_lbase + t * nkv + kvh] * scale;
                        scores[t] = s;
                        if s > mx {
                            mx = s;
                        }
                    }
                    let mut sum = 0f32;
                    for t in 0..n {
                        let e = (scores[t] - mx).exp();
                        scores[t] = e;
                        sum += e;
                    }
                    let inv = 1.0 / sum;
                    let o = &mut att_out[b * q_dim + h * hd..b * q_dim + (h + 1) * hd];
                    o.iter_mut().for_each(|v| *v = 0.0);
                    for t in 0..n {
                        let w = scores[t] * inv * self.vs[s_lbase + t * nkv + kvh];
                        let vt = &self.vc[lbase + t * kv_dim + kvh * hd..lbase + t * kv_dim + (kvh + 1) * hd];
                        for i in 0..hd {
                            o[i] += w * (vt[i] as f32);
                        }
                    }
                }
            }
            for b in 0..bsz {
                acts[b].quantize(&att_out[b * q_dim..(b + 1) * q_dim]);
            }
            matmul(&layer.wo, &acts, &mut proj);
            for i in 0..bsz * dim {
                x[i] += proj[i];
            }
            // FFN
            for b in 0..bsz {
                rmsnorm(&mut hbuf[..dim], &x[b * dim..(b + 1) * dim], &layer.ffn_norm, c.eps);
                acts[b].quantize(&hbuf[..dim]);
            }
            matmul(&layer.w_gate, &acts, &mut gate);
            matmul(&layer.w_up, &acts, &mut up);
            let f = c.ffn_dim;
            for b in 0..bsz {
                let g = &gate[b * f..(b + 1) * f];
                let u = &up[b * f..(b + 1) * f];
                for i in 0..f {
                    let gv = g[i];
                    hbuf[i] = gv / (1.0 + (-gv).exp()) * u[i];
                }
                acts[b].quantize(&hbuf[..f]);
            }
            matmul(&layer.w_down, &acts, &mut proj);
            for i in 0..bsz * dim {
                x[i] += proj[i];
            }
        }
        self.pos += bsz;
        if !want_logits {
            return Vec::new();
        }
        let last = &x[(bsz - 1) * dim..bsz * dim];
        rmsnorm(&mut hbuf[..dim], last, &self.out_norm, c.eps);
        let mut a = [QAct::default()];
        a[0].quantize(&hbuf[..dim]);
        let mut logits = vec![0f32; c.vocab];
        matmul(&self.output, &a, &mut logits);
        logits
    }

    pub fn kv_bytes(&self) -> usize {
        self.kc.len() + self.vc.len() + (self.ks.len() + self.vs.len()) * 4
    }

    pub fn gpu_manifest(&self) -> crate::json::J {
        use crate::json::J;
        let wj = |w: &W| {
            J::obj()
                .set("ty", w.ty as usize)
                .set("ptr", w.ptr as usize)
                .set("len", w.len)
                .set("cols", w.cols)
                .set("rows", w.rows)
        };
        let vj = |v: &[f32]| J::obj().set("ptr", v.as_ptr() as usize).set("len", v.len());
        let ovj = |o: &Option<Vec<f32>>| o.as_ref().map_or(J::Null, |v| vj(v));
        let c = &self.cfg;
        let cfg = J::obj()
            .set("arch", c.arch.as_str())
            .set("name", c.name.as_str())
            .set("dim", c.dim)
            .set("n_layers", c.n_layers)
            .set("n_heads", c.n_heads)
            .set("n_kv_heads", c.n_kv_heads)
            .set("head_dim", c.head_dim)
            .set("ffn_dim", c.ffn_dim)
            .set("vocab", c.vocab)
            .set("eps", c.eps as f64)
            .set("rope_base", c.rope_base as f64)
            .set("neox", c.neox)
            .set("ctx", c.ctx);
        let layers = self
            .layers
            .iter()
            .map(|l| {
                J::obj()
                    .set("attn_norm", vj(&l.attn_norm))
                    .set("ffn_norm", vj(&l.ffn_norm))
                    .set("wq", wj(&l.wq))
                    .set("wk", wj(&l.wk))
                    .set("wv", wj(&l.wv))
                    .set("wo", wj(&l.wo))
                    .set("w_gate", wj(&l.w_gate))
                    .set("w_up", wj(&l.w_up))
                    .set("w_down", wj(&l.w_down))
                    .set("bq", ovj(&l.bq))
                    .set("bk", ovj(&l.bk))
                    .set("bv", ovj(&l.bv))
                    .set("q_norm", ovj(&l.q_norm))
                    .set("k_norm", ovj(&l.k_norm))
            })
            .collect();
        J::obj()
            .set("cfg", cfg)
            .set("embd", wj(&self.embd))
            .set("output", wj(&self.output))
            .set("out_norm", vj(&self.out_norm))
            .set("rope_inv", vj(&self.rope_inv))
            .set("layers", J::Arr(layers))
    }
}

impl crate::traits::LanguageModel for Model {
    fn forward(&mut self, toks: &[u32], want_logits: bool) -> Vec<f32> {
        self.run(toks, want_logits)
    }
    fn set_pos(&mut self, pos: usize) {
        self.pos = pos.min(self.cfg.ctx);
    }
    fn pos(&self) -> usize {
        self.pos
    }
    fn ctx(&self) -> usize {
        self.cfg.ctx
    }
    fn arch(&self) -> &str {
        &self.cfg.arch
    }
    fn gpu_manifest(&self) -> Option<crate::json::J> {
        Some(Model::gpu_manifest(self))
    }
    fn release_cpu_kv(&mut self) {
        self.kc = Vec::new();
        self.vc = Vec::new();
        self.ks = Vec::new();
        self.vs = Vec::new();
    }
}

#[inline]
fn quant_kv_head(src: &[f32], dst: &mut [i8]) -> f32 {
    let mut amax = 0.0f32;
    for &v in src {
        let a = v.abs();
        if a > amax {
            amax = a;
        }
    }
    if amax == 0.0 {
        dst.fill(0);
        return 0.0;
    }
    let inv = 127.0 / amax;
    for (d, &s) in dst.iter_mut().zip(src) {
        *d = (s * inv).round().clamp(-127.0, 127.0) as i8;
    }
    amax / 127.0
}

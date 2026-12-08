use super::quant_tests::random_row;
use crate::gguf::Gguf;
use crate::model::Model;
use crate::quant::dequant_row;
use crate::quant::XorShift;
use crate::testutil::{add_bpe_tokenizer, GgufBuilder, V};
use crate::traits::LanguageModel;

pub struct Opts {
    pub arch: &'static str,
    pub wty: u32,
    pub bias: bool,
    pub qk_norm: bool,
    pub freqs: bool,
    pub tied: bool,
    pub tokenizer: bool,
    pub key_length: bool,
}

impl Default for Opts {
    fn default() -> Self {
        Opts { arch: "llama", wty: 0, bias: false, qk_norm: false, freqs: false, tied: false, tokenizer: false, key_length: false }
    }
}

pub const DIM: usize = 64;
pub const HEADS: usize = 4;
pub const KV: usize = 2;
pub const HD: usize = 16;
pub const FFN: usize = 128;
pub const LAYERS: usize = 2;

pub fn tiny_gguf(o: &Opts) -> (Vec<u8>, usize) {
    let mut rng = XorShift(99);
    let mut g = GgufBuilder::new();
    let vocab = if o.tokenizer { add_bpe_tokenizer(&mut g, "qwen2", &[("h", "i")]) } else { 300 };
    let a = o.arch;
    g.kv("general.architecture", V::Str(a.into()))
        .kv("general.name", V::Str("tiny".into()))
        .kv(&format!("{a}.embedding_length"), V::U32(DIM as u32))
        .kv(&format!("{a}.block_count"), V::U32(LAYERS as u32))
        .kv(&format!("{a}.attention.head_count"), V::U32(HEADS as u32))
        .kv(&format!("{a}.attention.head_count_kv"), V::U32(KV as u32))
        .kv(&format!("{a}.feed_forward_length"), V::U32(FFN as u32))
        .kv(&format!("{a}.attention.layer_norm_rms_epsilon"), V::F32(1e-5))
        .kv(&format!("{a}.rope.freq_base"), V::F32(10000.0))
        .kv(&format!("{a}.context_length"), V::U32(512));
    if o.key_length {
        g.kv(&format!("{a}.attention.key_length"), V::U32(HD as u32));
    }
    let mut mat = |g: &mut GgufBuilder, name: &str, cols: usize, rows: usize, ty: u32| {
        let mut data = Vec::new();
        for _ in 0..rows {
            if ty == 0 {
                for _ in 0..cols {
                    data.extend_from_slice(&(rng.f() * 0.3).to_le_bytes());
                }
            } else {
                data.extend(random_row(ty, cols, &mut rng));
            }
        }
        g.tensor(name, &[cols as u64, rows as u64], ty, data);
    };
    mat(&mut g, "token_embd.weight", DIM, vocab, if o.wty == 0 { 0 } else { 8 });
    if !o.tied {
        mat(&mut g, "output.weight", DIM, vocab, o.wty);
    }
    let ones = |n: usize| vec![1.0f32; n];
    g.f32_tensor("output_norm.weight", &[DIM as u64], &ones(DIM));
    if o.freqs {
        let f: Vec<f32> = (0..HD / 2).map(|i| 1.0 + i as f32).collect();
        g.f32_tensor("rope_freqs.weight", &[(HD / 2) as u64], &f);
    }
    for l in 0..LAYERS {
        let p = |s: &str| format!("blk.{l}.{s}");
        g.f32_tensor(&p("attn_norm.weight"), &[DIM as u64], &ones(DIM));
        g.f32_tensor(&p("ffn_norm.weight"), &[DIM as u64], &ones(DIM));
        mat(&mut g, &p("attn_q.weight"), DIM, HEADS * HD, o.wty);
        mat(&mut g, &p("attn_k.weight"), DIM, KV * HD, o.wty);
        mat(&mut g, &p("attn_v.weight"), DIM, KV * HD, o.wty);
        mat(&mut g, &p("attn_output.weight"), HEADS * HD, DIM, o.wty);
        mat(&mut g, &p("ffn_gate.weight"), DIM, FFN, o.wty);
        mat(&mut g, &p("ffn_up.weight"), DIM, FFN, o.wty);
        mat(&mut g, &p("ffn_down.weight"), FFN, DIM, o.wty);
        if o.bias {
            let b: Vec<f32> = (0..HEADS * HD).map(|i| (i as f32 * 0.01).sin()).collect();
            g.f32_tensor(&p("attn_q.bias"), &[(HEADS * HD) as u64], &b);
            g.f32_tensor(&p("attn_k.bias"), &[(KV * HD) as u64], &b[..KV * HD]);
            g.f32_tensor(&p("attn_v.bias"), &[(KV * HD) as u64], &b[..KV * HD]);
        }
        if o.qk_norm {
            let w: Vec<f32> = (0..HD).map(|i| 0.5 + i as f32 * 0.05).collect();
            g.f32_tensor(&p("attn_q_norm.weight"), &[HD as u64], &w);
            g.f32_tensor(&p("attn_k_norm.weight"), &[HD as u64], &w);
        }
    }
    (g.build(), vocab)
}

pub fn load(bytes: &[u8], ctx: usize) -> Result<Model, String> {
    let g = Gguf::parse(bytes, bytes.len() as u64)?;
    Model::load(&g, bytes.as_ptr(), ctx)
}

// ---------- naive reference implementation (independent of model.rs) ----------

fn mat_f32(g: &Gguf, b: &[u8], name: &str) -> (Vec<f32>, usize, usize) {
    let t = &g.tensors[name];
    let cols = t.dims[0] as usize;
    let rows = t.dims.get(1).copied().unwrap_or(1) as usize;
    let mut out = vec![0f32; cols * rows];
    let rb = t.nbytes / rows;
    for r in 0..rows {
        let off = t.offset as usize;
        dequant_row(t.ty, &b[off + r * rb..off + (r + 1) * rb], &mut out[r * cols..(r + 1) * cols]);
    }
    (out, cols, rows)
}

fn mv(w: &(Vec<f32>, usize, usize), x: &[f32]) -> Vec<f32> {
    (0..w.2).map(|r| (0..w.1).map(|c| w.0[r * w.1 + c] * x[c]).sum()).collect()
}

fn rms(x: &[f32], w: &[f32]) -> Vec<f32> {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let s = 1.0 / (ms + 1e-5).sqrt();
    x.iter().zip(w).map(|(a, b)| a * s * b).collect()
}

fn reference_logits(bytes: &[u8], toks: &[u32], neox: bool) -> Vec<f32> {
    let g = Gguf::parse(bytes, bytes.len() as u64).unwrap();
    let get = |n: &str| g.tensors.get(n).map(|_| mat_f32(&g, bytes, n).0);
    let emb = mat_f32(&g, bytes, "token_embd.weight");
    let out = if g.tensors.contains_key("output.weight") { mat_f32(&g, bytes, "output.weight") } else { emb.clone() };
    let freqs = get("rope_freqs.weight");
    let rope = |v: &mut [f32], pos: usize| {
        for h in 0..v.len() / HD {
            for i in 0..HD / 2 {
                let mut f = 1.0 / 10000f32.powf(2.0 * i as f32 / HD as f32);
                if let Some(ff) = &freqs {
                    f /= ff[i];
                }
                let (s, c) = (pos as f32 * f).sin_cos();
                let (a, b) = if neox { (h * HD + i, h * HD + i + HD / 2) } else { (h * HD + 2 * i, h * HD + 2 * i + 1) };
                let (x0, x1) = (v[a], v[b]);
                v[a] = x0 * c - x1 * s;
                v[b] = x0 * s + x1 * c;
            }
        }
    };
    let mut kcache: Vec<Vec<Vec<f32>>> = vec![vec![]; LAYERS];
    let mut vcache: Vec<Vec<Vec<f32>>> = vec![vec![]; LAYERS];
    let mut last = vec![];
    for (pos, &t) in toks.iter().enumerate() {
        let mut x = emb.0[t as usize * DIM..(t as usize + 1) * DIM].to_vec();
        for l in 0..LAYERS {
            let p = |s: &str| format!("blk.{l}.{s}");
            let h = rms(&x, &get(&p("attn_norm.weight")).unwrap());
            let mut q = mv(&mat_f32(&g, bytes, &p("attn_q.weight")), &h);
            let mut k = mv(&mat_f32(&g, bytes, &p("attn_k.weight")), &h);
            let mut v = mv(&mat_f32(&g, bytes, &p("attn_v.weight")), &h);
            if let Some(b) = get(&p("attn_q.bias")) {
                q.iter_mut().zip(&b).for_each(|(a, b)| *a += b);
                k.iter_mut().zip(&get(&p("attn_k.bias")).unwrap()).for_each(|(a, b)| *a += b);
                v.iter_mut().zip(&get(&p("attn_v.bias")).unwrap()).for_each(|(a, b)| *a += b);
            }
            if let Some(nw) = get(&p("attn_q_norm.weight")) {
                for hh in 0..HEADS {
                    let r = rms(&q[hh * HD..(hh + 1) * HD], &nw);
                    q[hh * HD..(hh + 1) * HD].copy_from_slice(&r);
                }
                let kw = get(&p("attn_k_norm.weight")).unwrap();
                for hh in 0..KV {
                    let r = rms(&k[hh * HD..(hh + 1) * HD], &kw);
                    k[hh * HD..(hh + 1) * HD].copy_from_slice(&r);
                }
            }
            rope(&mut q, pos);
            rope(&mut k, pos);
            kcache[l].push(k);
            vcache[l].push(v);
            let mut att = vec![0f32; HEADS * HD];
            for hh in 0..HEADS {
                let kh = hh / (HEADS / KV);
                let sc: Vec<f32> = (0..=pos)
                    .map(|t| (0..HD).map(|i| q[hh * HD + i] * kcache[l][t][kh * HD + i]).sum::<f32>() / (HD as f32).sqrt())
                    .collect();
                let m = sc.iter().cloned().fold(f32::MIN, f32::max);
                let e: Vec<f32> = sc.iter().map(|s| (s - m).exp()).collect();
                let z: f32 = e.iter().sum();
                for t in 0..=pos {
                    for i in 0..HD {
                        att[hh * HD + i] += e[t] / z * vcache[l][t][kh * HD + i];
                    }
                }
            }
            let o = mv(&mat_f32(&g, bytes, &p("attn_output.weight")), &att);
            x.iter_mut().zip(&o).for_each(|(a, b)| *a += b);
            let h = rms(&x, &get(&p("ffn_norm.weight")).unwrap());
            let gt = mv(&mat_f32(&g, bytes, &p("ffn_gate.weight")), &h);
            let up = mv(&mat_f32(&g, bytes, &p("ffn_up.weight")), &h);
            let act: Vec<f32> = gt.iter().zip(&up).map(|(g, u)| g / (1.0 + (-g).exp()) * u).collect();
            let d = mv(&mat_f32(&g, bytes, &p("ffn_down.weight")), &act);
            x.iter_mut().zip(&d).for_each(|(a, b)| *a += b);
        }
        last = mv(&out, &rms(&x, &get("output_norm.weight").unwrap()));
    }
    last
}

fn assert_close(a: &[f32], b: &[f32], tol: f32, what: &str) {
    assert_eq!(a.len(), b.len());
    let scale = b.iter().map(|v| v.abs()).fold(0f32, f32::max).max(1e-3);
    let err = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
    assert!(err / scale < tol, "{what}: max err {err} vs scale {scale}");
}

fn check_against_reference(o: Opts, neox: bool, tol: f32) {
    let (b, _) = tiny_gguf(&o);
    let toks = [3u32, 17, 42, 5, 99, 7];
    let mut m = load(&b, 64).unwrap();
    let got = m.run(&toks, true);
    let want = reference_logits(&b, &toks, neox);
    assert_close(&got, &want, tol, o.arch);
}

#[test]
fn llama_matches_reference() {
    check_against_reference(Opts::default(), false, 0.03);
}

#[test]
fn llama_rope_freqs_matches_reference() {
    check_against_reference(Opts { freqs: true, tied: true, ..Default::default() }, false, 0.03);
}

#[test]
fn qwen2_bias_matches_reference() {
    check_against_reference(Opts { arch: "qwen2", bias: true, ..Default::default() }, true, 0.03);
}

#[test]
fn qwen3_qk_norm_matches_reference() {
    check_against_reference(Opts { arch: "qwen3", qk_norm: true, key_length: true, ..Default::default() }, true, 0.03);
}

#[test]
fn q8_weights_match_reference() {
    check_against_reference(Opts { arch: "qwen2", wty: 8, ..Default::default() }, true, 0.05);
}

#[test]
fn batched_equals_sequential_and_rewind() {
    let (b, _) = tiny_gguf(&Opts { arch: "qwen2", wty: 8, ..Default::default() });
    let toks = [1u32, 2, 3, 4, 5, 6, 7, 8];
    let mut m = load(&b, 64).unwrap();
    let batched = m.run(&toks, true);
    assert_eq!(m.pos, 8);
    let mut m2 = load(&b, 64).unwrap();
    let mut seq = vec![];
    for t in toks {
        seq = m2.run(&[t], true);
    }
    assert_close(&batched, &seq, 1e-3, "batched vs sequential");
    // rewind and replay the tail: same result (KV cache reuse)
    m.set_pos(5);
    let replay = m.forward(&toks[5..], true);
    assert_close(&replay, &batched, 1e-4, "rewind");
    // no logits requested
    m.set_pos(0);
    assert!(m.forward(&toks[..2], false).is_empty());
    assert_eq!(m.pos(), 2);
    assert_eq!(m.ctx(), 256); // ctx is clamped to >= 256
    assert_eq!(m.arch(), "qwen2");
    assert!(m.kv_bytes() > 0);
}

#[test]
fn config_parsed() {
    let (b, vocab) = tiny_gguf(&Opts { arch: "qwen3", key_length: true, wty: 8, ..Default::default() });
    let m = load(&b, 100_000).unwrap();
    let c = &m.cfg;
    assert_eq!((c.dim, c.n_layers, c.n_heads, c.n_kv_heads, c.head_dim, c.ffn_dim, c.vocab), (DIM, LAYERS, HEADS, KV, HD, FFN, vocab));
    assert_eq!(c.ctx, 512); // clamped to training context
    assert!(c.neox);
    assert!(c.file_type.contains("Q8_0"));
    assert_eq!(c.name, "tiny");
}

#[test]
fn load_errors() {
    let (b, _) = tiny_gguf(&Opts { arch: "gemma", ..Default::default() });
    assert!(load(&b, 64).err().unwrap().contains("not supported"));
    let mut g = GgufBuilder::new();
    g.kv("general.architecture", V::Str("llama".into()));
    let b = g.build();
    assert!(load(&b, 64).err().unwrap().contains("embedding_length"));
    let mut g = GgufBuilder::new();
    g.kv("general.architecture", V::Str("llama".into()))
        .kv("llama.embedding_length", V::U32(32))
        .kv("llama.block_count", V::U32(1))
        .kv("llama.attention.head_count", V::U32(2));
    let b = g.build();
    assert!(load(&b, 64).err().unwrap().contains("token_embd"));
    let mut g = GgufBuilder::new();
    g.kv("general.architecture", V::Str("llama".into()))
        .kv("llama.embedding_length", V::U32(32))
        .kv("llama.block_count", V::U32(1))
        .kv("llama.attention.head_count", V::U32(2))
        .tensor("token_embd.weight", &[32, 4], 20, vec![0; 64]);
    let b = g.build();
    assert!(load(&b, 64).err().unwrap().contains("unsupported type"));
}

#[test]
fn context_is_capped_by_memory_and_training_length() {
    use crate::model::fit_ctx;
    // plenty of memory: asked size, capped by training context, floor 256
    assert_eq!(fit_ctx(4096, 32768, 1000, u64::MAX), Ok(4096));
    assert_eq!(fit_ctx(8192, 2048, 1000, u64::MAX), Ok(2048));
    assert_eq!(fit_ctx(10, 2048, 1000, u64::MAX), Ok(256));
    // memory for only 1000 tokens
    assert_eq!(fit_ctx(4096, 32768, 1000, 1_000_000), Ok(1000));
    // not even 256 tokens fit
    assert!(fit_ctx(4096, 32768, 1000, 100_000).unwrap_err().contains("not enough memory"));
}

#[test]
fn f16_rounding_is_nearest_even() {
    use crate::quant::{f16_to_f32, f32_to_f16};
    for v in [0.0f32, 1.0, -2.5, 0.1, 3.14159, 65504.0, 1e-5, -6.1e-5, 1234.567] {
        let back = f16_to_f32(f32_to_f16(v));
        let tol = (v.abs() * 0.0005).max(6e-8);
        assert!((back - v).abs() <= tol, "{v} -> {back}");
    }
    assert_eq!(f32_to_f16(1.0 + 1.0 / 2048.0), 0x3c00); // tie rounds to even
    assert_eq!(f32_to_f16(1.0 + 3.0 / 2048.0), 0x3c02);
    assert_eq!(f32_to_f16(1e6), 0x7c00);
    assert_eq!(f32_to_f16(-1e6), 0xfc00);
    assert!(f16_to_f32(f32_to_f16(f32::NAN)).is_nan());
}

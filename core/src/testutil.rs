//! Test support: synthetic GGUF builder, deterministic RNG, and fakes for the agent traits.
#![cfg(test)]

use crate::traits::{Clock, LanguageModel, TextCodec};
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::rc::Rc;

// ---------------- GGUF builder ----------------

pub enum V {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    ArrStr(Vec<String>),
    ArrF32(Vec<f32>),
    ArrI32(Vec<i32>),
    U64(u64),
    I64(i64),
    F64(f64),
}

pub struct GgufBuilder {
    kv: Vec<(String, V)>,
    tensors: Vec<(String, Vec<u64>, u32, Vec<u8>)>,
    pub version: u32,
}

fn wstr(o: &mut Vec<u8>, s: &str) {
    o.extend_from_slice(&(s.len() as u64).to_le_bytes());
    o.extend_from_slice(s.as_bytes());
}

impl GgufBuilder {
    pub fn new() -> Self {
        GgufBuilder { kv: Vec::new(), tensors: Vec::new(), version: 3 }
    }
    pub fn kv(&mut self, k: &str, v: V) -> &mut Self {
        self.kv.push((k.to_string(), v));
        self
    }
    pub fn tensor(&mut self, name: &str, dims: &[u64], ty: u32, data: Vec<u8>) -> &mut Self {
        self.tensors.push((name.to_string(), dims.to_vec(), ty, data));
        self
    }
    pub fn f32_tensor(&mut self, name: &str, dims: &[u64], vals: &[f32]) -> &mut Self {
        let mut b = Vec::with_capacity(vals.len() * 4);
        for v in vals {
            b.extend_from_slice(&v.to_le_bytes());
        }
        self.tensor(name, dims, 0, b)
    }
    pub fn build(&self) -> Vec<u8> {
        let mut o = Vec::new();
        o.extend_from_slice(b"GGUF");
        o.extend_from_slice(&self.version.to_le_bytes());
        o.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        o.extend_from_slice(&(self.kv.len() as u64).to_le_bytes());
        for (k, v) in &self.kv {
            wstr(&mut o, k);
            match v {
                V::U8(x) => {
                    o.extend_from_slice(&0u32.to_le_bytes());
                    o.push(*x)
                }
                V::I8(x) => {
                    o.extend_from_slice(&1u32.to_le_bytes());
                    o.push(*x as u8)
                }
                V::U16(x) => {
                    o.extend_from_slice(&2u32.to_le_bytes());
                    o.extend_from_slice(&x.to_le_bytes())
                }
                V::I16(x) => {
                    o.extend_from_slice(&3u32.to_le_bytes());
                    o.extend_from_slice(&x.to_le_bytes())
                }
                V::U32(x) => {
                    o.extend_from_slice(&4u32.to_le_bytes());
                    o.extend_from_slice(&x.to_le_bytes())
                }
                V::I32(x) => {
                    o.extend_from_slice(&5u32.to_le_bytes());
                    o.extend_from_slice(&x.to_le_bytes())
                }
                V::F32(x) => {
                    o.extend_from_slice(&6u32.to_le_bytes());
                    o.extend_from_slice(&x.to_le_bytes())
                }
                V::Bool(x) => {
                    o.extend_from_slice(&7u32.to_le_bytes());
                    o.push(*x as u8)
                }
                V::Str(s) => {
                    o.extend_from_slice(&8u32.to_le_bytes());
                    wstr(&mut o, s)
                }
                V::ArrStr(a) => {
                    o.extend_from_slice(&9u32.to_le_bytes());
                    o.extend_from_slice(&8u32.to_le_bytes());
                    o.extend_from_slice(&(a.len() as u64).to_le_bytes());
                    for s in a {
                        wstr(&mut o, s);
                    }
                }
                V::ArrF32(a) => {
                    o.extend_from_slice(&9u32.to_le_bytes());
                    o.extend_from_slice(&6u32.to_le_bytes());
                    o.extend_from_slice(&(a.len() as u64).to_le_bytes());
                    for x in a {
                        o.extend_from_slice(&x.to_le_bytes());
                    }
                }
                V::ArrI32(a) => {
                    o.extend_from_slice(&9u32.to_le_bytes());
                    o.extend_from_slice(&5u32.to_le_bytes());
                    o.extend_from_slice(&(a.len() as u64).to_le_bytes());
                    for x in a {
                        o.extend_from_slice(&x.to_le_bytes());
                    }
                }
                V::U64(x) => {
                    o.extend_from_slice(&10u32.to_le_bytes());
                    o.extend_from_slice(&x.to_le_bytes())
                }
                V::I64(x) => {
                    o.extend_from_slice(&11u32.to_le_bytes());
                    o.extend_from_slice(&x.to_le_bytes())
                }
                V::F64(x) => {
                    o.extend_from_slice(&12u32.to_le_bytes());
                    o.extend_from_slice(&x.to_le_bytes())
                }
            }
        }
        let mut off = 0u64;
        let mut offs = Vec::new();
        for (name, dims, ty, data) in &self.tensors {
            wstr(&mut o, name);
            o.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for d in dims {
                o.extend_from_slice(&d.to_le_bytes());
            }
            o.extend_from_slice(&ty.to_le_bytes());
            o.extend_from_slice(&off.to_le_bytes());
            offs.push(off);
            off += (data.len() as u64 + 31) / 32 * 32;
        }
        while o.len() % 32 != 0 {
            o.push(0);
        }
        for (_, _, _, data) in &self.tensors {
            o.extend_from_slice(data);
            while o.len() % 32 != 0 {
                o.push(0);
            }
        }
        o
    }
}

/// GPT-2 byte→unicode table (independent copy for tests).
pub fn byte_chars() -> Vec<char> {
    let mut out = Vec::new();
    let mut n = 0;
    for b in 0..256u32 {
        let keep = (33..=126).contains(&b) || (0xA1..=0xAC).contains(&b) || (0xAE..=0xFF).contains(&b);
        out.push(if keep {
            char::from_u32(b).unwrap()
        } else {
            n += 1;
            char::from_u32(255 + n).unwrap()
        });
    }
    out
}

/// Byte-level BPE vocab: 256 byte tokens + given merges + ChatML specials.
pub fn bpe_vocab(merges: &[(&str, &str)]) -> (Vec<String>, Vec<String>, Vec<i32>) {
    let bc = byte_chars();
    let mut toks: Vec<String> = bc.iter().map(|c| c.to_string()).collect();
    let mut ms = Vec::new();
    for (a, b) in merges {
        let enc = |s: &str| -> String { s.bytes().map(|x| bc[x as usize]).collect() };
        let (ea, eb) = (enc(a), enc(b));
        let m = format!("{ea}{eb}");
        if !toks.contains(&m) {
            toks.push(m);
        }
        ms.push(format!("{ea} {eb}"));
    }
    let mut types = vec![1; toks.len()];
    for s in ["<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>"] {
        toks.push(s.to_string());
        types.push(if s.contains("think") { 4 } else { 3 });
    }
    (toks, ms, types)
}

pub fn add_bpe_tokenizer(g: &mut GgufBuilder, pre: &str, merges: &[(&str, &str)]) -> usize {
    let (toks, ms, types) = bpe_vocab(merges);
    let n = toks.len();
    let eos = toks.iter().position(|t| t == "<|im_end|>").unwrap() as u32;
    g.kv("tokenizer.ggml.model", V::Str("gpt2".into()))
        .kv("tokenizer.ggml.pre", V::Str(pre.into()))
        .kv("tokenizer.ggml.tokens", V::ArrStr(toks))
        .kv("tokenizer.ggml.token_type", V::ArrI32(types))
        .kv("tokenizer.ggml.merges", V::ArrStr(ms))
        .kv("tokenizer.ggml.eos_token_id", V::U32(eos))
        .kv("tokenizer.ggml.add_bos_token", V::Bool(false));
    n
}

// ---------------- fakes for the agent ----------------

/// Fake codec: one token per char (ids assigned on first sight), plus named specials.
pub struct FakeCodec {
    pub specials: Vec<(String, u32)>,
    map: RefCell<HashMap<char, u32>>,
    rev: RefCell<HashMap<u32, char>>,
    pub eos: Option<u32>,
    pub bos: Option<u32>,
    pub add_bos: bool,
}

pub const SPECIAL_BASE: u32 = 1000;

impl FakeCodec {
    pub fn chatml() -> FakeCodec {
        let names = ["<|im_start|>", "<|im_end|>", "<|endoftext|>"];
        Self::with(&names)
    }
    pub fn with(names: &[&str]) -> FakeCodec {
        FakeCodec {
            specials: names.iter().enumerate().map(|(i, s)| (s.to_string(), SPECIAL_BASE + i as u32)).collect(),
            map: RefCell::new(HashMap::new()),
            rev: RefCell::new(HashMap::new()),
            eos: None,
            bos: None,
            add_bos: false,
        }
    }
    pub fn id(&self, c: char) -> u32 {
        let mut m = self.map.borrow_mut();
        let n = m.len() as u32 + 1;
        let id = *m.entry(c).or_insert(n);
        self.rev.borrow_mut().insert(id, c);
        id
    }
    pub fn ids(&self, s: &str) -> Vec<u32> {
        let mut v = Vec::new();
        self.encode(s, true, &mut v);
        v
    }
}

impl TextCodec for FakeCodec {
    fn encode(&self, text: &str, special: bool, out: &mut Vec<u32>) {
        let mut rest = text;
        while !rest.is_empty() {
            if special {
                if let Some((s, id)) = self.specials.iter().find(|(s, _)| rest.starts_with(s.as_str())) {
                    out.push(*id);
                    rest = &rest[s.len()..];
                    continue;
                }
            }
            let c = rest.chars().next().unwrap();
            out.push(self.id(c));
            rest = &rest[c.len_utf8()..];
        }
    }
    fn token_bytes(&self, id: u32) -> Vec<u8> {
        if let Some((s, _)) = self.specials.iter().find(|(_, i)| *i == id) {
            return s.as_bytes().to_vec();
        }
        self.rev.borrow().get(&id).map(|c| c.to_string().into_bytes()).unwrap_or_default()
    }
    fn is_control(&self, id: u32) -> bool {
        id >= SPECIAL_BASE
    }
    fn token_id(&self, s: &str) -> Option<u32> {
        self.specials.iter().find(|(n, _)| n == s).map(|(_, i)| *i)
    }
    fn bos(&self) -> Option<u32> {
        self.bos
    }
    fn eos(&self) -> Option<u32> {
        self.eos
    }
    fn add_bos(&self) -> bool {
        self.add_bos
    }
}

/// Shared log of what the fake model was asked to do.
#[derive(Default)]
pub struct LmLog {
    pub forwards: RefCell<Vec<(usize, Vec<u32>)>>, // (start pos, tokens)
    pub set_pos: RefCell<Vec<usize>>,
}

/// Fake LM: replays scripted replies. Each reply is a token sequence; logits are one-hot.
pub struct FakeLm {
    pub replies: Rc<RefCell<Vec<Vec<u32>>>>,
    cur: Vec<u32>,
    idx: usize,
    pub pos: usize,
    pub ctx: usize,
    pub vocab: usize,
    pub arch: String,
    pub log: Rc<LmLog>,
}

impl FakeLm {
    pub fn new(replies: Vec<Vec<u32>>, ctx: usize, log: Rc<LmLog>) -> FakeLm {
        FakeLm {
            replies: Rc::new(RefCell::new(replies)),
            cur: Vec::new(),
            idx: 0,
            pos: 0,
            ctx,
            vocab: 2048,
            arch: "qwen2".into(),
            log,
        }
    }
}

impl LanguageModel for FakeLm {
    fn forward(&mut self, toks: &[u32], want_logits: bool) -> Vec<f32> {
        self.log.forwards.borrow_mut().push((self.pos, toks.to_vec()));
        self.pos += toks.len();
        if !want_logits {
            return Vec::new();
        }
        // Once a reply is fully replayed, the next logits request starts the next reply.
        if self.idx >= self.cur.len() {
            let mut r = self.replies.borrow_mut();
            self.cur = if r.is_empty() { vec![] } else { r.remove(0) };
            self.idx = 0;
        }
        let mut l = vec![0f32; self.vocab];
        let t = self.cur.get(self.idx).copied().unwrap_or(1);
        self.idx += 1;
        l[t as usize] = 10.0;
        l
    }
    fn set_pos(&mut self, pos: usize) {
        self.log.set_pos.borrow_mut().push(pos);
        self.pos = pos;
    }
    fn pos(&self) -> usize {
        self.pos
    }
    fn ctx(&self) -> usize {
        self.ctx
    }
    fn arch(&self) -> &str {
        &self.arch
    }
}

pub struct FakeClock(pub Cell<f64>);
impl Clock for FakeClock {
    fn now_ms(&self) -> f64 {
        let v = self.0.get() + 10.0;
        self.0.set(v);
        v
    }
}

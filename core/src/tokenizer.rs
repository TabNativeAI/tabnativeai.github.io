//! Tokenizer built from GGUF metadata: byte-level BPE ("gpt2") and SentencePiece ("llama").

use crate::gguf::{Gguf, Meta};
use std::collections::HashMap;

#[derive(PartialEq, Clone, Copy)]
enum Kind {
    Bpe,
    Spm,
}

#[derive(PartialEq, Clone, Copy)]
enum Pre {
    Llama3, // llama3 / qwen2 style regex
    Gpt2,   // gpt2 style regex
}

pub struct Tokenizer {
    kind: Kind,
    pre: Pre,
    digits_max: usize,
    pub tokens: Vec<String>,
    types: Vec<i32>,
    scores: Vec<f32>,
    vocab: HashMap<String, u32>,
    merges: HashMap<(u32, u32), (u32, u32)>, // (a,b) -> (rank, merged)
    specials: Vec<(String, u32)>,             // sorted by length desc
    byte_enc: [char; 256],
    byte_dec: HashMap<char, u8>,
    pub bos: Option<u32>,
    pub eos: Option<u32>,
    pub add_bos: bool,
    ignore_merges: bool,
}

fn bytes_to_unicode() -> [char; 256] {
    let mut out = ['\0'; 256];
    let mut n = 0u32;
    for b in 0..256u32 {
        let keep = (b'!' as u32..=b'~' as u32).contains(&b)
            || (0xA1..=0xAC).contains(&b)
            || (0xAE..=0xFF).contains(&b);
        out[b as usize] = if keep {
            char::from_u32(b).unwrap()
        } else {
            let c = char::from_u32(256 + n).unwrap();
            n += 1;
            c
        };
    }
    out
}

impl Tokenizer {
    pub fn from_gguf(g: &Gguf) -> Result<Tokenizer, String> {
        let model = g.get_s("tokenizer.ggml.model").unwrap_or("gpt2");
        let kind = match model {
            "gpt2" => Kind::Bpe,
            "llama" => Kind::Spm,
            m => return Err(format!("tokenizer '{m}' not supported")),
        };
        let pre_name = g.get_s("tokenizer.ggml.pre").unwrap_or("default").to_string();
        let (pre, digits_max) = match pre_name.as_str() {
            "qwen2" | "deepseek-llm" => (Pre::Llama3, 1),
            "smollm" | "gpt-2" | "gpt2" | "starcoder" | "refact" => (Pre::Gpt2, 1),
            _ => (Pre::Llama3, 3),
        };
        let tokens: Vec<String> = g
            .meta
            .get("tokenizer.ggml.tokens")
            .and_then(|m| m.as_arr())
            .ok_or("missing tokenizer.ggml.tokens")?
            .iter()
            .map(|m| m.as_str().unwrap_or("").to_string())
            .collect();
        let types: Vec<i32> = g
            .meta
            .get("tokenizer.ggml.token_type")
            .and_then(|m| m.as_arr())
            .map(|a| a.iter().map(|m| match m { Meta::I(v) => *v as i32, Meta::U(v) => *v as i32, _ => 1 }).collect())
            .unwrap_or_else(|| vec![1; tokens.len()]);
        let scores: Vec<f32> = g
            .meta
            .get("tokenizer.ggml.scores")
            .and_then(|m| m.as_arr())
            .map(|a| a.iter().map(|m| m.as_f64().unwrap_or(0.0) as f32).collect())
            .unwrap_or_default();
        let mut vocab = HashMap::with_capacity(tokens.len());
        for (i, t) in tokens.iter().enumerate() {
            vocab.entry(t.clone()).or_insert(i as u32);
        }
        let mut merges = HashMap::new();
        if let Some(arr) = g.meta.get("tokenizer.ggml.merges").and_then(|m| m.as_arr()) {
            for (rank, m) in arr.iter().enumerate() {
                if let Some(s) = m.as_str() {
                    if let Some((a, b)) = s.split_once(' ') {
                        if let (Some(&ia), Some(&ib)) = (vocab.get(a), vocab.get(b)) {
                            let mut ab = String::with_capacity(a.len() + b.len());
                            ab.push_str(a);
                            ab.push_str(b);
                            if let Some(&im) = vocab.get(&ab) {
                                merges.entry((ia, ib)).or_insert((rank as u32, im));
                            }
                        }
                    }
                }
            }
        }
        let mut specials: Vec<(String, u32)> = tokens
            .iter()
            .enumerate()
            .filter(|(i, t)| {
                let ty = types.get(*i).copied().unwrap_or(1);
                (ty == 3 || ty == 4) && t.len() > 1
            })
            .map(|(i, t)| (t.clone(), i as u32))
            .collect();
        specials.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        let byte_enc = bytes_to_unicode();
        let mut byte_dec = HashMap::new();
        for (b, c) in byte_enc.iter().enumerate() {
            byte_dec.insert(*c, b as u8);
        }
        let bos = g.get_u("tokenizer.ggml.bos_token_id").map(|v| v as u32);
        let eos = g.get_u("tokenizer.ggml.eos_token_id").map(|v| v as u32);
        let add_bos = g
            .meta
            .get("tokenizer.ggml.add_bos_token")
            .map(|m| matches!(m, Meta::Bool(true)))
            .unwrap_or(kind == Kind::Spm);
        Ok(Tokenizer {
            kind,
            pre,
            digits_max,
            tokens,
            types,
            scores,
            vocab,
            merges,
            specials,
            byte_enc,
            byte_dec,
            bos,
            eos,
            add_bos,
            ignore_merges: pre_name == "llama-bpe",
        })
    }

    pub fn token_id(&self, s: &str) -> Option<u32> {
        self.vocab.get(s).copied()
    }

    pub fn is_control(&self, id: u32) -> bool {
        matches!(self.types.get(id as usize), Some(3))
    }

    /// Encode text. When `special` is true, control/user-defined token strings are recognized.
    pub fn encode(&self, text: &str, special: bool, out: &mut Vec<u32>) {
        if !special {
            self.encode_plain(text, out);
            return;
        }
        let mut rest = text;
        'outer: while !rest.is_empty() {
            // find earliest special occurrence
            let mut best: Option<(usize, usize, u32)> = None;
            for (s, id) in &self.specials {
                if let Some(p) = rest.find(s.as_str()) {
                    if best.map_or(true, |(bp, bl, _)| p < bp || (p == bp && s.len() > bl)) {
                        best = Some((p, s.len(), *id));
                    }
                }
            }
            match best {
                Some((p, l, id)) => {
                    if p > 0 {
                        self.encode_plain(&rest[..p], out);
                    }
                    out.push(id);
                    rest = &rest[p + l..];
                }
                None => {
                    self.encode_plain(rest, out);
                    break 'outer;
                }
            }
        }
    }

    fn encode_plain(&self, text: &str, out: &mut Vec<u32>) {
        if text.is_empty() {
            return;
        }
        match self.kind {
            Kind::Bpe => {
                for piece in self.pretokenize(text) {
                    self.bpe_piece(piece, out);
                }
            }
            Kind::Spm => self.spm(text, out),
        }
    }

    fn pretokenize<'a>(&self, text: &'a str) -> Vec<&'a str> {
        let cs: Vec<(usize, char)> = text.char_indices().collect();
        let n = cs.len();
        let byte_at = |i: usize| if i < n { cs[i].0 } else { text.len() };
        let is_l = |c: char| c.is_alphabetic();
        let is_n = |c: char| c.is_numeric();
        let is_s = |c: char| c.is_whitespace();
        let is_p = |c: char| !c.is_whitespace() && !c.is_alphabetic() && !c.is_numeric();
        let mut out = Vec::new();
        let mut i = 0;
        while i < n {
            let c = cs[i].1;
            let mut j = i;
            // contractions
            if c == '\'' && i + 1 < n {
                let c1 = cs[i + 1].1.to_ascii_lowercase();
                let c2 = if i + 2 < n { cs[i + 2].1.to_ascii_lowercase() } else { '\0' };
                let l = match (c1, c2) {
                    ('s' | 't' | 'm' | 'd', _) => 2,
                    ('r', 'e') | ('v', 'e') | ('l', 'l') => 3,
                    _ => 0,
                };
                if l > 0 {
                    out.push(&text[byte_at(i)..byte_at(i + l)]);
                    i += l;
                    continue;
                }
            }
            match self.pre {
                Pre::Llama3 => {
                    // [^\r\n\p{L}\p{N}]?\p{L}+
                    if is_l(c) {
                        j = i;
                    } else if !is_n(c) && c != '\r' && c != '\n' && i + 1 < n && is_l(cs[i + 1].1) {
                        j = i + 1;
                    }
                    if j < n && is_l(cs[j].1) {
                        let mut e = j;
                        while e < n && is_l(cs[e].1) {
                            e += 1;
                        }
                        out.push(&text[byte_at(i)..byte_at(e)]);
                        i = e;
                        continue;
                    }
                    // \p{N}{1,k}
                    if is_n(c) {
                        let mut e = i;
                        while e < n && is_n(cs[e].1) && e - i < self.digits_max {
                            e += 1;
                        }
                        out.push(&text[byte_at(i)..byte_at(e)]);
                        i = e;
                        continue;
                    }
                    // ' ?[^\s\p{L}\p{N}]+[\r\n]*'
                    let mut j = i;
                    if c == ' ' && i + 1 < n && is_p(cs[i + 1].1) {
                        j = i + 1;
                    }
                    if j < n && is_p(cs[j].1) {
                        let mut e = j;
                        while e < n && is_p(cs[e].1) {
                            e += 1;
                        }
                        while e < n && (cs[e].1 == '\r' || cs[e].1 == '\n') {
                            e += 1;
                        }
                        out.push(&text[byte_at(i)..byte_at(e)]);
                        i = e;
                        continue;
                    }
                }
                Pre::Gpt2 => {
                    let j = if c == ' ' && i + 1 < n && !is_s(cs[i + 1].1) { i + 1 } else { i };
                    if j < n {
                        let cj = cs[j].1;
                        let class: Option<fn(char) -> bool> = if is_l(cj) {
                            Some(|c: char| c.is_alphabetic())
                        } else if is_n(cj) {
                            None // digits handled individually
                        } else if is_p(cj) {
                            Some(|c: char| !c.is_whitespace() && !c.is_alphabetic() && !c.is_numeric())
                        } else {
                            Some(|_| false)
                        };
                        if is_n(cj) {
                            if j > i {
                                out.push(&text[byte_at(i)..byte_at(j)]);
                            }
                            out.push(&text[byte_at(j)..byte_at(j + 1)]);
                            i = j + 1;
                            continue;
                        }
                        if let Some(f) = class {
                            if f(cj) {
                                let mut e = j;
                                while e < n && f(cs[e].1) {
                                    e += 1;
                                }
                                out.push(&text[byte_at(i)..byte_at(e)]);
                                i = e;
                                continue;
                            }
                        }
                    }
                }
            }
            if is_s(c) {
                let mut e = i;
                while e < n && is_s(cs[e].1) {
                    e += 1;
                }
                if self.pre == Pre::Llama3 {
                    // \s*[\r\n]+
                    let mut last_nl = None;
                    for k in i..e {
                        if cs[k].1 == '\r' || cs[k].1 == '\n' {
                            last_nl = Some(k);
                        }
                    }
                    if let Some(k) = last_nl {
                        out.push(&text[byte_at(i)..byte_at(k + 1)]);
                        i = k + 1;
                        continue;
                    }
                }
                // \s+(?!\S) | \s+
                let end = if e == n || e - i == 1 { e } else { e - 1 };
                out.push(&text[byte_at(i)..byte_at(end)]);
                i = end;
                continue;
            }
            out.push(&text[byte_at(i)..byte_at(i + 1)]);
            i += 1;
        }
        out
    }

    fn bpe_piece(&self, piece: &str, out: &mut Vec<u32>) {
        let mapped: String = piece.bytes().map(|b| self.byte_enc[b as usize]).collect();
        if self.ignore_merges {
            if let Some(&id) = self.vocab.get(&mapped) {
                out.push(id);
                return;
            }
        }
        let mut syms: Vec<u32> = Vec::with_capacity(mapped.len());
        let mut buf = [0u8; 4];
        for ch in mapped.chars() {
            match self.vocab.get(ch.encode_utf8(&mut buf) as &str) {
                Some(&id) => syms.push(id),
                None => {} // should not happen for byte-level vocab
            }
        }
        loop {
            let mut best: Option<(usize, u32, u32)> = None;
            for i in 0..syms.len().saturating_sub(1) {
                if let Some(&(rank, merged)) = self.merges.get(&(syms[i], syms[i + 1])) {
                    if best.map_or(true, |(_, r, _)| rank < r) {
                        best = Some((i, rank, merged));
                    }
                }
            }
            match best {
                Some((i, _, m)) => {
                    syms[i] = m;
                    syms.remove(i + 1);
                }
                None => break,
            }
        }
        out.extend_from_slice(&syms);
    }

    fn spm(&self, text: &str, out: &mut Vec<u32>) {
        let s = format!("▁{}", text.replace(' ', "▁"));
        let mut syms: Vec<String> = s.chars().map(|c| c.to_string()).collect();
        loop {
            let mut best: Option<(usize, f32)> = None;
            for i in 0..syms.len().saturating_sub(1) {
                let cat = format!("{}{}", syms[i], syms[i + 1]);
                if let Some(&id) = self.vocab.get(&cat) {
                    let sc = self.scores.get(id as usize).copied().unwrap_or(0.0);
                    if best.map_or(true, |(_, b)| sc > b) {
                        best = Some((i, sc));
                    }
                }
            }
            match best {
                Some((i, _)) => {
                    let nxt = syms.remove(i + 1);
                    syms[i].push_str(&nxt);
                }
                None => break,
            }
        }
        for sy in syms {
            match self.vocab.get(&sy) {
                Some(&id) => out.push(id),
                None => {
                    for b in sy.bytes() {
                        if let Some(&id) = self.vocab.get(&format!("<0x{b:02X}>")) {
                            out.push(id);
                        }
                    }
                }
            }
        }
    }

    /// Raw bytes for a token (control tokens yield their literal text).
    pub fn token_bytes(&self, id: u32) -> Vec<u8> {
        let t = match self.tokens.get(id as usize) {
            Some(t) => t,
            None => return Vec::new(),
        };
        let ty = self.types.get(id as usize).copied().unwrap_or(1);
        if ty == 3 || ty == 4 {
            return t.as_bytes().to_vec();
        }
        match self.kind {
            Kind::Bpe => t.chars().map(|c| self.byte_dec.get(&c).copied().unwrap_or(b'?')).collect(),
            Kind::Spm => {
                if ty == 6 && t.len() == 6 && t.starts_with("<0x") {
                    if let Ok(b) = u8::from_str_radix(&t[3..5], 16) {
                        return vec![b];
                    }
                }
                t.replace('▁', " ").into_bytes()
            }
        }
    }
}

impl crate::traits::TextCodec for Tokenizer {
    fn encode(&self, text: &str, special: bool, out: &mut Vec<u32>) {
        Tokenizer::encode(self, text, special, out)
    }
    fn token_bytes(&self, id: u32) -> Vec<u8> {
        Tokenizer::token_bytes(self, id)
    }
    fn is_control(&self, id: u32) -> bool {
        Tokenizer::is_control(self, id)
    }
    fn token_id(&self, s: &str) -> Option<u32> {
        Tokenizer::token_id(self, s)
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

/// Incremental UTF-8 decoder: accumulates bytes and emits complete characters.
#[derive(Default)]
pub struct Utf8Stream {
    pending: Vec<u8>,
}

impl Utf8Stream {
    pub fn push(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        match std::str::from_utf8(&self.pending) {
            Ok(s) => {
                let s = s.to_string();
                self.pending.clear();
                s
            }
            Err(e) => {
                let valid = e.valid_up_to();
                if e.error_len().is_some() {
                    // invalid sequence: flush lossily
                    let s = String::from_utf8_lossy(&self.pending).into_owned();
                    self.pending.clear();
                    return s;
                }
                let s = String::from_utf8_lossy(&self.pending[..valid]).into_owned();
                self.pending.drain(..valid);
                s
            }
        }
    }
}

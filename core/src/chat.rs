//! Chat templates (rendered as segments so only template text may contain control tokens)
//! and token sampling.

use crate::traits::TextCodec;

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Template {
    ChatMl,
    Llama3,
    Zephyr,
    Plain,
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Role {
    System,
    User,
    Assistant,
    Tool,
}

impl Role {
    pub fn name(&self) -> &'static str {
        match self {
            Role::System => "system",
            Role::User => "user",
            Role::Assistant => "assistant",
            Role::Tool => "tool",
        }
    }
}

#[derive(Clone, Debug)]
pub struct Msg {
    pub role: Role,
    pub content: String,
    pub tool_name: String,
    /// Exact token ids when known (assistant turns we generated) — replayed verbatim.
    pub ids: Vec<u32>,
}

impl Msg {
    pub fn new(role: Role, content: impl Into<String>) -> Msg {
        Msg { role, content: content.into(), tool_name: String::new(), ids: Vec::new() }
    }
}

/// A piece of the rendered prompt. `special`: may contain control-token strings (template
/// text and the user's own system prompt only). `ids`: pre-tokenized (overrides `text`).
pub struct Seg {
    pub text: String,
    pub special: bool,
    pub ids: Vec<u32>,
}

fn t(s: &str) -> Seg {
    Seg { text: s.to_string(), special: true, ids: Vec::new() }
}
fn c(s: &str) -> Seg {
    Seg { text: s.to_string(), special: false, ids: Vec::new() }
}
/// Message body: system prompt is trusted, generated turns replay their ids, the rest is data.
fn body(m: &Msg) -> Seg {
    Seg { text: m.content.clone(), special: m.role == Role::System, ids: m.ids.clone() }
}

impl Template {
    pub fn detect(tok: &dyn TextCodec) -> Template {
        if tok.token_id("<|im_start|>").is_some() {
            Template::ChatMl
        } else if tok.token_id("<|start_header_id|>").is_some() {
            Template::Llama3
        } else if tok.token_id("<|user|>").is_some() {
            Template::Zephyr
        } else {
            Template::Plain
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            Template::ChatMl => "chatml",
            Template::Llama3 => "llama3",
            Template::Zephyr => "zephyr",
            Template::Plain => "plain",
        }
    }

    /// Strings whose generation ends the assistant turn.
    pub fn stop_strings(&self) -> &'static [&'static str] {
        match self {
            Template::ChatMl => &["<|im_end|>", "<|endoftext|>", "<|im_start|>"],
            Template::Llama3 => &["<|eot_id|>", "<|end_of_text|>", "<|eom_id|>", "<|start_header_id|>"],
            Template::Zephyr => &["</s>", "<|user|>", "<|system|>"],
            Template::Plain => &["\n### User:", "\n### System:"],
        }
    }

    /// Render messages; `gen_prefix` is appended after the assistant header (e.g. empty think).
    pub fn render(&self, msgs: &[Msg], gen_prefix: &str) -> Vec<Seg> {
        let mut s = Vec::new();
        for m in msgs {
            match self {
                Template::ChatMl => {
                    if m.role == Role::Tool {
                        s.push(t("<|im_start|>user\n<tool_response>\n"));
                        s.push(c(&m.content));
                        s.push(t("\n</tool_response><|im_end|>\n"));
                    } else {
                        s.push(t(&format!("<|im_start|>{}\n", m.role.name())));
                        s.push(body(m));
                        s.push(t("<|im_end|>\n"));
                    }
                }
                Template::Llama3 => {
                    let role = match m.role {
                        Role::Tool => "ipython",
                        r => r.name(),
                    };
                    s.push(t(&format!("<|start_header_id|>{role}<|end_header_id|>\n\n")));
                    s.push(body(m));
                    s.push(t("<|eot_id|>"));
                }
                Template::Zephyr => {
                    let role = match m.role {
                        Role::Tool => "user",
                        r => r.name(),
                    };
                    s.push(t(&format!("<|{role}|>\n")));
                    if m.role == Role::Tool {
                        s.push(t("<tool_response>\n"));
                        s.push(c(&m.content));
                        s.push(t("\n</tool_response>"));
                    } else {
                        s.push(body(m));
                    }
                    s.push(t("</s>\n"));
                }
                Template::Plain => {
                    let role = match m.role {
                        Role::System => "System",
                        Role::User => "User",
                        Role::Assistant => "Assistant",
                        Role::Tool => "Tool",
                    };
                    s.push(c(&format!("### {role}:\n{}\n\n", m.content)));
                }
            }
        }
        match self {
            Template::ChatMl => s.push(t("<|im_start|>assistant\n")),
            Template::Llama3 => s.push(t("<|start_header_id|>assistant<|end_header_id|>\n\n")),
            Template::Zephyr => s.push(t("<|assistant|>\n")),
            Template::Plain => s.push(c("### Assistant:\n")),
        }
        if !gen_prefix.is_empty() {
            s.push(t(gen_prefix));
        }
        s
    }
}

pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed.max(1).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }
    pub fn next_f32(&mut self) -> f32 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        ((x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32) / (1u64 << 24) as f32
    }
}

#[derive(Clone, Debug)]
pub struct SampleCfg {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    pub rep_penalty: f32,
    pub rep_window: usize,
}

impl Default for SampleCfg {
    fn default() -> Self {
        SampleCfg { temperature: 0.4, top_k: 40, top_p: 0.95, min_p: 0.05, rep_penalty: 1.0, rep_window: 64 }
    }
}

pub fn sample(logits: &mut [f32], recent: &[u32], cfg: &SampleCfg, rng: &mut Rng) -> u32 {
    if cfg.rep_penalty != 1.0 {
        let start = recent.len().saturating_sub(cfg.rep_window);
        for &tk in &recent[start..] {
            if let Some(l) = logits.get_mut(tk as usize) {
                *l = if *l > 0.0 { *l / cfg.rep_penalty } else { *l * cfg.rep_penalty };
            }
        }
    }
    if cfg.temperature <= 0.0 {
        let mut best = 0;
        for i in 1..logits.len() {
            if logits[i] > logits[best] {
                best = i;
            }
        }
        return best as u32;
    }
    // top-k candidates via partial selection
    let k = if cfg.top_k == 0 { logits.len() } else { cfg.top_k.min(logits.len()) };
    let mut idx: Vec<u32> = (0..logits.len() as u32).collect();
    if k < idx.len() {
        idx.select_nth_unstable_by(k - 1, |a, b| logits[*b as usize].partial_cmp(&logits[*a as usize]).unwrap_or(std::cmp::Ordering::Equal));
        idx.truncate(k);
    }
    idx.sort_by(|a, b| logits[*b as usize].partial_cmp(&logits[*a as usize]).unwrap_or(std::cmp::Ordering::Equal));
    let mx = logits[idx[0] as usize];
    let mut probs: Vec<f32> = idx.iter().map(|&i| ((logits[i as usize] - mx) / cfg.temperature).exp()).collect();
    let sum: f32 = probs.iter().sum();
    probs.iter_mut().for_each(|p| *p /= sum);
    // min-p
    let thr = probs[0] * cfg.min_p;
    let mut n = probs.iter().take_while(|&&p| p >= thr).count().max(1);
    // top-p
    let mut cum = 0.0;
    for i in 0..n {
        cum += probs[i];
        if cum >= cfg.top_p {
            n = i + 1;
            break;
        }
    }
    let total: f32 = probs[..n].iter().sum();
    let mut r = rng.next_f32() * total;
    for i in 0..n {
        r -= probs[i];
        if r <= 0.0 {
            return idx[i];
        }
    }
    idx[n - 1]
}

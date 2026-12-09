//! Autonomous agent loop. The host (JS) drives it by calling `step()` repeatedly; each call
//! does a bounded amount of work (one prefill chunk or one generated token) and returns an
//! event, so the host can stay responsive, stream output and stop at any time.

use crate::chat::{sample, Msg, Rng, Role, SampleCfg, Template};
use crate::json::{self, J};
use crate::tokenizer::Utf8Stream;
use crate::traits::{Clock, LanguageModel, TextCodec};

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Mode {
    Auto,
    Ask,
    Off,
}

impl Mode {
    fn parse(s: &str) -> Mode {
        match s {
            "ask" => Mode::Ask,
            "off" => Mode::Off,
            _ => Mode::Auto,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Tool {
    pub name: String,
    pub description: String,
    pub params: J,
    pub mode: Mode,
}

pub struct Settings {
    pub system: String,
    pub tools: Vec<Tool>,
    pub max_steps: usize,
    pub max_tokens: usize,
    pub max_result_chars: usize,
    pub think: bool,
    pub prefill_chunk: usize,
    pub sample: SampleCfg,
    pub seed: u64,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            system: String::new(),
            tools: Vec::new(),
            max_steps: 12,
            max_tokens: 768,
            max_result_chars: 4000,
            think: false,
            prefill_chunk: 32,
            sample: SampleCfg::default(),
            seed: 42,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Call {
    pub id: u32,
    pub name: String,
    pub args: J,
}

enum State {
    Idle,
    Prefill { toks: Vec<u32>, done: usize, t0: f64 },
    Gen,
    WaitTools,
}

enum PendingGpu {
    Prefill { toks: Vec<u32>, done: usize, end: usize, last: bool, pos: usize, t0: f64 },
    GenTool { tok: u32, pos: usize, piece: String },
    GenNext { tok: u32, pos: usize, piece: String },
}

pub struct Agent {
    pub tok: Box<dyn TextCodec>,
    pub model: Box<dyn LanguageModel>,
    clock: Box<dyn Clock>,
    pub tpl: Template,
    pub set: Settings,
    pub msgs: Vec<Msg>,
    state: State,
    ctx_toks: Vec<u32>, // tokens currently in the KV cache
    gen_start: usize,   // index in ctx_toks where the current reply starts (incl. prefix)
    unfed: Option<u32>, // last generated token not yet fed to the model
    next_tok: Option<u32>,
    gen_text: String,
    gen_count: usize,
    utf8: Utf8Stream,
    rng: Rng,
    steps: usize,
    next_id: u32,
    pending: Vec<Call>,
    recent_calls: Vec<(String, String, String)>, // (name, args_json, result) for current user turn
    repeat_blocks: usize,
    force_answer: bool,
    stop_ids: Vec<u32>,
    gen_prefix: String,
    gen_t0: f64,
    gpu_pending: Option<PendingGpu>,
    pub stats: J,
}

impl Agent {
    pub fn new(tok: Box<dyn TextCodec>, model: Box<dyn LanguageModel>, clock: Box<dyn Clock>) -> Agent {
        let tpl = Template::detect(tok.as_ref());
        let mut stop_ids: Vec<u32> = tpl.stop_strings().iter().filter_map(|s| tok.token_id(s)).collect();
        if let Some(e) = tok.eos() {
            stop_ids.push(e);
        }
        Agent {
            tok,
            model,
            clock,
            tpl,
            set: Settings::default(),
            msgs: Vec::new(),
            state: State::Idle,
            ctx_toks: Vec::new(),
            gen_start: 0,
            unfed: None,
            next_tok: None,
            gen_text: String::new(),
            gen_count: 0,
            utf8: Utf8Stream::default(),
            rng: Rng::new(42),
            steps: 0,
            next_id: 1,
            pending: Vec::new(),
            recent_calls: Vec::new(),
            repeat_blocks: 0,
            force_answer: false,
            stop_ids,
            gen_prefix: String::new(),
            gen_t0: 0.0,
            gpu_pending: None,
            stats: J::obj(),
        }
    }

    fn now(&self) -> f64 {
        self.clock.now_ms()
    }

    pub fn configure(&mut self, cfg: &J) {
        if let Some(s) = cfg.gs("system") {
            self.set.system = s.to_string();
        }
        if let Some(arr) = cfg.get("tools").and_then(|t| t.arr()) {
            self.set.tools = arr
                .iter()
                .filter_map(|t| {
                    Some(Tool {
                        name: t.gs("name")?.to_string(),
                        description: t.gs("description").unwrap_or("").to_string(),
                        params: t.get("parameters").cloned().unwrap_or(J::obj().set("type", "object")),
                        mode: Mode::parse(t.gs("mode").unwrap_or("auto")),
                    })
                })
                .collect();
        }
        let s = &mut self.set;
        if let Some(v) = cfg.gn("max_steps") {
            s.max_steps = v.max(0.0) as usize;
        }
        if let Some(v) = cfg.gn("max_tokens") {
            s.max_tokens = (v as usize).clamp(16, 8192);
        }
        if let Some(v) = cfg.gn("max_result_chars") {
            s.max_result_chars = (v as usize).max(200);
        }
        if let Some(v) = cfg.gb("think") {
            s.think = v;
        }
        if let Some(v) = cfg.gn("prefill_chunk") {
            s.prefill_chunk = (v as usize).clamp(1, 512);
        }
        if let Some(v) = cfg.gn("temperature") {
            s.sample.temperature = v as f32;
        }
        if let Some(v) = cfg.gn("top_p") {
            s.sample.top_p = v as f32;
        }
        if let Some(v) = cfg.gn("top_k") {
            s.sample.top_k = v as usize;
        }
        if let Some(v) = cfg.gn("min_p") {
            s.sample.min_p = v as f32;
        }
        if let Some(v) = cfg.gn("rep_penalty") {
            s.sample.rep_penalty = v as f32;
        }
        if let Some(v) = cfg.gn("seed") {
            s.seed = v as u64;
            self.rng = Rng::new(s.seed);
        }
    }

    fn tool(&self, name: &str) -> Option<&Tool> {
        self.set.tools.iter().find(|t| t.name == name)
    }

    /// System prompt including the tool manifest (only tools that are not Off).
    pub fn system_text(&self) -> String {
        let mut s = self.set.system.clone();
        if self.set.think && !self.uses_think_tags() {
            s.push_str("\n\nBefore answering or calling a tool, think step by step inside <think>...</think> tags.");
        }
        if self.force_answer {
            s.push_str("\n\nDo not call any tools. Answer the user directly using the information you already have.");
            return s;
        }
        let tools: Vec<&Tool> = self.set.tools.iter().filter(|t| t.mode != Mode::Off).collect();
        if !tools.is_empty() {
            s.push_str("\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>");
            for t in &tools {
                let f = J::obj()
                    .set("name", t.name.as_str())
                    .set("description", t.description.as_str())
                    .set("parameters", t.params.clone());
                s.push('\n');
                s.push_str(&J::obj().set("type", "function").set("function", f).dump());
            }
            s.push_str("\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>\n\nOnly call a tool when needed. Never echo \"# Tools\" or output JSON for greetings, identity questions, or general conversation—answer directly in plain text. Never repeat a tool call with identical arguments if you already have its result. Once you have enough information, reply directly to the user.");
        }
        s
    }

    fn full_msgs(&self) -> Vec<Msg> {
        let mut v = Vec::with_capacity(self.msgs.len() + 1);
        let sys = self.system_text();
        if !sys.is_empty() {
            v.push(Msg::new(Role::System, sys));
        }
        v.extend(self.msgs.iter().cloned());
        v
    }

    fn uses_think_tags(&self) -> bool {
        self.tok.token_id("<think>").is_some() && self.model.arch() == "qwen3"
    }

    fn render_tokens(&self, msgs: &[Msg], gen_prefix: &str) -> Vec<u32> {
        let mut out = Vec::new();
        if self.tok.add_bos() {
            if let Some(b) = self.tok.bos() {
                out.push(b);
            }
        }
        for seg in self.tpl.render(msgs, gen_prefix) {
            if seg.ids.is_empty() {
                self.tok.encode(&seg.text, seg.special, &mut out);
            } else {
                out.extend_from_slice(&seg.ids);
            }
        }
        out
    }

    /// Full prompt text as the model sees it (for transparency).
    pub fn context_text(&self) -> String {
        let mut s = String::new();
        for seg in self.tpl.render(&self.full_msgs(), &self.gen_prefix) {
            s.push_str(&seg.text);
        }
        s
    }

    pub fn is_busy(&self) -> bool {
        !matches!(self.state, State::Idle)
    }

    pub fn user(&mut self, text: &str) -> J {
        if matches!(self.state, State::Prefill { .. } | State::Gen) {
            return J::obj().set("ev", "error").set("message", "agent is busy");
        }
        // Unanswered tool calls get cancelled when the user speaks.
        for c in std::mem::take(&mut self.pending) {
            self.push_tool_msg(&c.name, &format!("[{}] Cancelled: the user sent a new message instead.", c.name));
        }
        self.msgs.push(Msg::new(Role::User, text));
        self.steps = 0;
        self.recent_calls.clear();
        self.repeat_blocks = 0;
        self.force_answer = false;
        self.begin_prefill();
        J::obj().set("ev", "started")
    }

    fn begin_prefill(&mut self) {
        self.gen_prefix = if self.uses_think_tags() && !self.set.think {
            "<think>\n\n</think>\n\n".to_string()
        } else {
            String::new()
        };
        let ctx = self.model.ctx();
        let budget = ctx.saturating_sub(self.set.max_tokens.min(ctx / 2));
        let mut toks = self.render_tokens(&self.full_msgs(), &self.gen_prefix);
        let mut dropped = 0;
        while toks.len() > budget && self.msgs.len() > 1 {
            // drop the oldest message (keep the latest user request)
            self.msgs.remove(0);
            // never start history with a dangling tool/assistant message
            while self.msgs.len() > 1 && self.msgs[0].role != Role::User {
                self.msgs.remove(0);
            }
            dropped += 1;
            toks = self.render_tokens(&self.full_msgs(), &self.gen_prefix);
        }
        if toks.len() > budget {
            // still too long: hard-truncate the last message content
            if let Some(m) = self.msgs.last_mut() {
                let keep = m.content.len() * budget / toks.len().max(1) * 9 / 10;
                let mut k = keep.min(m.content.len());
                while !m.content.is_char_boundary(k) {
                    k -= 1;
                }
                m.content.truncate(k);
                m.content.push_str("\n…[truncated to fit context]");
            }
            toks = self.render_tokens(&self.full_msgs(), &self.gen_prefix);
            toks.truncate(budget);
        }
        // reuse KV cache for the common prefix
        let mut common = 0;
        while common < self.ctx_toks.len() && common < toks.len() && self.ctx_toks[common] == toks[common] {
            common += 1;
        }
        if common == toks.len() {
            common = common.saturating_sub(1); // need logits for the last token
        }
        self.ctx_toks.truncate(common);
        self.model.set_pos(common);
        self.stats = J::obj()
            .set("prompt_tokens", toks.len())
            .set("cached_tokens", common)
            .set("dropped_messages", dropped as f64);
        self.state = State::Prefill { toks, done: common, t0: self.now() };
        self.gen_text.clear();
        self.gen_text.push_str(&self.gen_prefix);
        self.gen_count = 0;
        self.utf8 = Utf8Stream::default();
    }

    pub fn step(&mut self) -> J {
        match std::mem::replace(&mut self.state, State::Idle) {
            State::Idle => J::obj().set("ev", "idle"),
            State::WaitTools => {
                self.state = State::WaitTools;
                J::obj().set("ev", "waiting")
            }
            State::Prefill { toks, done, t0 } => {
                let n = self.set.prefill_chunk.min(toks.len() - done);
                let end = done + n;
                let last = end == toks.len();
                let mut logits = self.model.forward(&toks[done..end], last);
                self.finish_prefill(toks, done, end, last, t0, &mut logits)
            }
            State::Gen => self.gen_step(),
        }
    }

    fn finish_prefill(&mut self, toks: Vec<u32>, done: usize, end: usize, last: bool, t0: f64, logits: &mut [f32]) -> J {
        self.ctx_toks.extend_from_slice(&toks[done..end]);
        if last {
            let mut pre = Vec::new();
            self.tok.encode(&self.gen_prefix, true, &mut pre);
            self.gen_start = self.ctx_toks.len().saturating_sub(pre.len());
            let t = sample(logits, &[], &self.set.sample, &mut self.rng);
            self.next_tok = Some(t);
            self.state = State::Gen;
            let ms = self.now() - t0;
            let cached = self.stats.gn("cached_tokens").unwrap_or(0.0) as usize;
            let processed = toks.len() - cached;
            self.stats = self
                .stats
                .clone()
                .set("prefill_ms", ms)
                .set("prefill_tps", processed as f64 / (ms / 1000.0).max(1e-6));
            self.gen_t0 = self.now();
            J::obj()
                .set("ev", "prefill")
                .set("done", end)
                .set("total", toks.len())
                .set("ms", ms)
                .set("prefix", self.gen_prefix.as_str())
        } else {
            let ev = J::obj().set("ev", "prefill").set("done", end).set("total", toks.len());
            self.state = State::Prefill { toks, done: end, t0 };
            ev
        }
    }

    fn finish_gen(&mut self, t: u32, piece: String, logits: &mut [f32]) -> J {
        self.ctx_toks.push(t);
        let nt = sample(logits, &self.ctx_toks[self.gen_start..], &self.set.sample, &mut self.rng);
        self.next_tok = Some(nt);
        self.state = State::Gen;
        let el = (self.now() - self.gen_t0) / 1000.0;
        J::obj()
            .set("ev", "token")
            .set("text", piece)
            .set("n", self.gen_count)
            .set("tps", self.gen_count as f64 / el.max(1e-6))
    }

    /// Prepare the next step for an external GPU runner; returns `ev: "gpu_forward"` when
    /// a forward pass is needed, or completes immediately for idle/stop/max_tokens.
    pub fn gpu_step(&mut self) -> J {
        self.gpu_pending = None;
        match std::mem::replace(&mut self.state, State::Idle) {
            State::Idle => J::obj().set("ev", "idle"),
            State::WaitTools => {
                self.state = State::WaitTools;
                J::obj().set("ev", "waiting")
            }
            State::Prefill { toks, done, t0 } => {
                let n = self.set.prefill_chunk.min(toks.len() - done);
                let end = done + n;
                let last = end == toks.len();
                let pos = self.model.pos();
                let arr: Vec<J> = toks[done..end].iter().map(|&t| J::from(t as usize)).collect();
                self.gpu_pending = Some(PendingGpu::Prefill { toks, done, end, last, pos, t0 });
                J::obj()
                    .set("ev", "gpu_forward")
                    .set("pos", pos)
                    .set("want_logits", last)
                    .set("toks", J::Arr(arr))
            }
            State::Gen => {
                let t = match self.next_tok.take() {
                    Some(t) => t,
                    None => return self.finish("error"),
                };
                if self.stop_ids.contains(&t) {
                    return self.finish("stop");
                }
                let piece = if self.tok.is_control(t) && !self.uses_think_tags() {
                    String::new()
                } else {
                    self.utf8.push(&self.tok.token_bytes(t))
                };
                self.gen_text.push_str(&piece);
                self.gen_count += 1;
                for s in self.tpl.stop_strings() {
                    if let Some(p) = self.gen_text.find(s) {
                        self.gen_text.truncate(p);
                        self.gen_start = usize::MAX;
                        return self.finish_with_piece("stop", piece);
                    }
                }
                let pos = self.model.pos();
                if let Some(p) = self.gen_text.rfind("</tool_call>") {
                    if self.gen_text[..p].contains("<tool_call>") {
                        self.gen_text.truncate(p + "</tool_call>".len());
                        self.gpu_pending = Some(PendingGpu::GenTool { tok: t, pos, piece });
                        return J::obj()
                            .set("ev", "gpu_forward")
                            .set("pos", pos)
                            .set("want_logits", false)
                            .set("toks", J::Arr(vec![J::from(t as usize)]));
                    }
                }
                if self.gen_count >= self.set.max_tokens || self.ctx_toks.len() + 1 >= self.model.ctx() {
                    self.unfed = Some(t);
                    return self.finish_with_piece("max_tokens", piece);
                }
                self.gpu_pending = Some(PendingGpu::GenNext { tok: t, pos, piece });
                J::obj()
                    .set("ev", "gpu_forward")
                    .set("pos", pos)
                    .set("want_logits", true)
                    .set("toks", J::Arr(vec![J::from(t as usize)]))
            }
        }
    }

    /// Complete a step after the external GPU runner wrote `logits` (if `want_logits`).
    pub fn gpu_step_done(&mut self, logits: &mut [f32]) -> J {
        match self.gpu_pending.take() {
            Some(PendingGpu::Prefill { toks, done, end, last, pos, t0 }) => {
                self.model.set_pos(pos + (end - done));
                self.finish_prefill(toks, done, end, last, t0, logits)
            }
            Some(PendingGpu::GenTool { tok, pos, piece }) => {
                self.model.set_pos(pos + 1);
                self.ctx_toks.push(tok);
                self.finish_with_piece("tool_call", piece)
            }
            Some(PendingGpu::GenNext { tok, pos, piece }) => {
                self.model.set_pos(pos + 1);
                self.finish_gen(tok, piece, logits)
            }
            None => J::obj().set("ev", "error").set("message", "no pending gpu_step"),
        }
    }

    fn gen_step(&mut self) -> J {
        let t = match self.next_tok.take() {
            Some(t) => t,
            None => return self.finish("error"),
        };
        if self.stop_ids.contains(&t) {
            return self.finish("stop");
        }
        let piece = if self.tok.is_control(t) && !self.uses_think_tags() {
            String::new()
        } else {
            self.utf8.push(&self.tok.token_bytes(t))
        };
        self.gen_text.push_str(&piece);
        self.gen_count += 1;
        // stop strings (in case they were produced as plain text)
        for s in self.tpl.stop_strings() {
            if let Some(p) = self.gen_text.find(s) {
                self.gen_text.truncate(p);
                self.gen_start = usize::MAX; // ids no longer match the text: re-tokenize later
                return self.finish_with_piece("stop", piece);
            }
        }
        if let Some(p) = self.gen_text.rfind("</tool_call>") {
            if self.gen_text[..p].contains("<tool_call>") {
                self.gen_text.truncate(p + "</tool_call>".len());
                // feed the closing token so the cache matches the stored text
                let _ = self.model.forward(&[t], false);
                self.ctx_toks.push(t);
                return self.finish_with_piece("tool_call", piece);
            }
        }
        if self.gen_count >= self.set.max_tokens || self.ctx_toks.len() + 1 >= self.model.ctx() {
            self.unfed = Some(t);
            return self.finish_with_piece("max_tokens", piece);
        }
        let mut logits = self.model.forward(&[t], true);
        self.finish_gen(t, piece, &mut logits)
    }

    fn finish_with_piece(&mut self, reason: &str, piece: String) -> J {
        let mut ev = self.finish(reason);
        if let J::Obj(ref mut o) = ev {
            o.push(("text".into(), J::Str(piece)));
        }
        ev
    }

    /// Abort generation (soft stop). Keeps the partial answer in history.
    pub fn stop(&mut self) -> J {
        match self.state {
            State::Gen | State::Prefill { .. } => {
                let ev = self.finish("stopped");
                self.pending.clear();
                self.state = State::Idle;
                ev
            }
            State::WaitTools => {
                for c in std::mem::take(&mut self.pending) {
                    self.push_tool_msg(&c.name, "Cancelled by the user.");
                }
                self.state = State::Idle;
                J::obj().set("ev", "done").set("reason", "stopped")
            }
            State::Idle => J::obj().set("ev", "idle"),
        }
    }

    fn finish(&mut self, reason: &str) -> J {
        let was_prefill = matches!(self.state, State::Prefill { .. });
        self.state = State::Idle;
        let raw = std::mem::take(&mut self.gen_text);
        let el = (self.now() - self.gen_t0) / 1000.0;
        self.stats = self
            .stats
            .clone()
            .set("gen_tokens", self.gen_count)
            .set("gen_tps", if was_prefill { 0.0 } else { self.gen_count as f64 / el.max(1e-6) });
        let mut ids = if was_prefill || self.gen_start > self.ctx_toks.len() {
            Vec::new()
        } else {
            self.ctx_toks[self.gen_start..].to_vec()
        };
        if let Some(t) = self.unfed.take() {
            if !ids.is_empty() {
                ids.push(t);
            }
        }
        if !raw.trim().is_empty() || reason != "stopped" {
            self.msgs.push(Msg { ids, ..Msg::new(Role::Assistant, raw.clone()) });
        }
        let was_forced = std::mem::take(&mut self.force_answer);
        let calls = if reason == "stopped" || was_forced { Vec::new() } else { parse_tool_calls(&raw) };
        if calls.is_empty() {
            return J::obj().set("ev", "done").set("reason", reason).set("stats", self.stats.clone());
        }
        self.steps += 1;
        if self.steps > self.set.max_steps {
            for (name, _) in &calls {
                self.push_tool_msg(name, "Not executed: step limit reached.");
            }
            return J::obj()
                .set("ev", "done")
                .set("reason", "max_steps")
                .set("stats", self.stats.clone());
        }
        let mut out = Vec::new();
        let mut auto_errors = 0;
        let mut step_repeat_blocks = 0;
        let total_calls = calls.len();
        for (name, args) in calls {
            let id = self.next_id;
            self.next_id += 1;
            let mode = self.tool(&name).map(|t| t.mode);
            let mut e = J::obj().set("id", id).set("name", name.as_str()).set("args", args.clone());
            let args_dump = args.dump();
            let same_results: Vec<&str> = self
                .recent_calls
                .iter()
                .filter(|(n, a, _)| n == &name && a == &args_dump)
                .map(|(_, _, r)| r.as_str())
                .collect();
            let is_stuck_repeat = same_results.len() >= 2
                && same_results[same_results.len() - 1] == same_results[same_results.len() - 2];
            match mode {
                None | Some(Mode::Off) => {
                    let msg = if mode.is_none() {
                        let avail: Vec<&str> = self.set.tools.iter().filter(|t| t.mode != Mode::Off).map(|t| t.name.as_str()).collect();
                        format!("Error: unknown tool '{name}'. Available tools: {}.", avail.join(", "))
                    } else {
                        format!("Error: tool '{name}' is disabled by the user.")
                    };
                    self.push_tool_msg(&name, &msg);
                    e = e.set("blocked", msg);
                    auto_errors += 1;
                }
                Some(_) if is_stuck_repeat => {
                    let msg = format!(
                        "Blocked: '{name}' was already called with identical arguments and returned the same result. Stop calling '{name}' and answer the user with what you already have."
                    );
                    self.push_tool_msg(&name, &msg);
                    e = e.set("blocked", msg);
                    auto_errors += 1;
                    step_repeat_blocks += 1;
                }
                Some(m) => {
                    e = e.set("needs_approval", m == Mode::Ask);
                    self.pending.push(Call { id, name: name.clone(), args });
                }
            }
            out.push(e);
        }
        if step_repeat_blocks > 0 && step_repeat_blocks == total_calls {
            self.repeat_blocks += 1;
            if self.repeat_blocks >= 2 {
                return J::obj()
                    .set("ev", "done")
                    .set("reason", "loop_detected")
                    .set("stats", self.stats.clone());
            }
            // Strip tools from the next turn so the model produces a final reply instead of looping.
            self.force_answer = true;
        } else {
            self.repeat_blocks = 0;
        }
        if self.pending.is_empty() && auto_errors > 0 {
            self.begin_prefill();
        } else {
            self.state = State::WaitTools;
        }
        J::obj()
            .set("ev", "tool_calls")
            .set("calls", J::Arr(out))
            .set("step", self.steps)
            .set("max_steps", self.set.max_steps)
            .set("stats", self.stats.clone())
    }

    fn push_tool_msg(&mut self, name: &str, content: &str) {
        let mut c = content.to_string();
        if c.len() > self.set.max_result_chars {
            let mut k = self.set.max_result_chars;
            while !c.is_char_boundary(k) {
                k -= 1;
            }
            c.truncate(k);
            c.push_str("\n…[truncated]");
        }
        self.msgs.push(Msg { tool_name: name.to_string(), ..Msg::new(Role::Tool, c) });
    }

    pub fn tool_result(&mut self, r: &J) -> J {
        let id = r.gn("id").unwrap_or(-1.0) as u32;
        let pos = match self.pending.iter().position(|c| c.id == id) {
            Some(p) => p,
            None => return J::obj().set("ev", "error").set("message", "unknown tool call id"),
        };
        let call = self.pending.remove(pos);
        let ok = r.gb("ok").unwrap_or(true);
        let text = match r.get("result") {
            Some(J::Str(s)) => s.clone(),
            Some(v) => v.dump(),
            None => String::new(),
        };
        let content = if ok { text } else { format!("Error: {text}") };
        let args_dump = call.args.dump();
        let repeated_same = self
            .recent_calls
            .iter()
            .rev()
            .any(|(n, a, r)| n == &call.name && a == &args_dump && r == &content);
        self.recent_calls.push((call.name.clone(), args_dump, content.clone()));
        let msg = if repeated_same {
            format!("{content}\n[Note: this returned the same result as your previous identical call. Do not repeat it; use what you have or answer the user.]")
        } else {
            content
        };
        self.push_tool_msg(&call.name, &msg);
        if self.pending.is_empty() && matches!(self.state, State::WaitTools) {
            self.begin_prefill();
            return J::obj().set("ev", "resumed");
        }
        J::obj().set("ev", "ok").set("pending", self.pending.len())
    }

    /// Time the raw forward pass: one batched prefill of `n_prefill` tokens, then `n_gen`
    /// single-token steps. Invalidates the KV cache (the next turn re-reads the prompt).
    pub fn bench(&mut self, n_prefill: usize, n_gen: usize) -> J {
        if self.is_busy() {
            return J::obj().set("ev", "error").set("message", "agent is busy");
        }
        let n_prefill = n_prefill.clamp(1, self.model.ctx() / 2);
        let n_gen = n_gen.clamp(1, self.model.ctx() / 4);
        self.ctx_toks.clear();
        self.model.set_pos(0);
        let toks: Vec<u32> = (0..n_prefill as u32).map(|i| 100 + i % 1000).collect();
        let t0 = self.now();
        let mut i = 0;
        while i < toks.len() {
            let e = (i + self.set.prefill_chunk).min(toks.len());
            self.model.forward(&toks[i..e], e == toks.len());
            i = e;
        }
        let t1 = self.now();
        for k in 0..n_gen {
            self.model.forward(&[200 + k as u32], true);
        }
        let t2 = self.now();
        self.model.set_pos(0);
        J::obj()
            .set("prefill_tps", n_prefill as f64 / ((t1 - t0) / 1000.0).max(1e-9))
            .set("gen_tps", n_gen as f64 / ((t2 - t1) / 1000.0).max(1e-9))
            .set("prefill_tokens", n_prefill)
            .set("gen_tokens", n_gen)
    }

    pub fn reset(&mut self) {
        self.msgs.clear();
        self.pending.clear();
        self.recent_calls.clear();
        self.repeat_blocks = 0;
        self.force_answer = false;
        self.state = State::Idle;
        self.steps = 0;
    }

    pub fn transcript(&self) -> J {
        J::Arr(
            self.msgs
                .iter()
                .map(|m| {
                    J::obj()
                        .set("role", m.role.name())
                        .set("content", m.content.as_str())
                        .set("tool", m.tool_name.as_str())
                })
                .collect(),
        )
    }
}

/// Extract tool calls from generated text. Accepts Hermes `<tool_call>{json}</tool_call>`
/// blocks, and a bare JSON object `{"name":..,"arguments"|"parameters":..}` as fallback.
pub fn parse_tool_calls(text: &str) -> Vec<(String, J)> {
    let clean = strip_think(text);
    let mut out = Vec::new();
    let mut rest = clean.as_str();
    while let Some(p) = rest.find("<tool_call>") {
        let after = &rest[p + "<tool_call>".len()..];
        let end = after.find("</tool_call>").unwrap_or(after.len());
        if let Some(c) = call_from_json(after[..end].trim()) {
            out.push(c);
        }
        rest = &after[end.min(after.len())..];
    }
    if out.is_empty() {
        // Fallback for models that skip the tags: any embedded {"name":..,"arguments":..} object.
        let t = clean.as_str();
        let mut i = 0;
        while let Some(p) = t[i..].find('{') {
            let at = i + p;
            if let Ok((v, n)) = json::parse_prefix(&t[at..]) {
                if v.gs("name").is_some() && (v.get("arguments").is_some() || v.get("parameters").is_some()) {
                    if let Some(c) = call_from_json(&t[at..at + n]) {
                        out.push(c);
                    }
                    i = at + n;
                    continue;
                }
            }
            i = at + 1;
        }
    }
    out
}

fn strip_think(t: &str) -> String {
    let mut out = String::with_capacity(t.len());
    let mut rest = t;
    while let Some(start) = rest.find("<think>") {
        out.push_str(&rest[..start]);
        let after = &rest[start + 7..];
        match after.find("</think>") {
            Some(end) => rest = &after[end + 8..],
            None => {
                rest = "";
                break;
            }
        }
    }
    out.push_str(rest);
    if let Some(p) = out.find("</think>") {
        out = out[p + 8..].to_string();
    }
    out
}

fn call_from_json(s: &str) -> Option<(String, J)> {
    let s = s.trim().trim_start_matches("```json").trim_start_matches("```").trim();
    let v = match json::parse_prefix(s) {
        Ok((v, _)) => v,
        Err(_) => return None,
    };
    let name = v.gs("name")?.to_string();
    let args = v.get("arguments").or_else(|| v.get("parameters")).cloned().unwrap_or(J::obj());
    let args = match args {
        J::Str(s) => json::parse(&s).unwrap_or(J::obj().set("input", s)),
        a => a,
    };
    Some((name, args))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn parses_calls() {
        let c = parse_tool_calls("ok <tool_call>\n{\"name\": \"calculator\", \"arguments\": {\"expression\": \"2+2\"}}\n</tool_call>");
        assert_eq!(c.len(), 1);
        assert_eq!(c[0].0, "calculator");
        assert_eq!(c[0].1.gs("expression"), Some("2+2"));
        let c = parse_tool_calls("{\"name\": \"page_read\", \"parameters\": {}}");
        assert_eq!(c[0].0, "page_read");
        assert!(parse_tool_calls("Just an answer.").is_empty());
        assert!(parse_tool_calls("<think><tool_call>{\"name\":\"calculator\",\"arguments\":{\"expression\":\"1+1\"}}</tool_call></think>Done").is_empty());
        let c = parse_tool_calls("reasoning...</think><tool_call>{\"name\":\"calculator\",\"arguments\":{\"expression\":\"3+3\"}}</tool_call>");
        assert_eq!(c.len(), 1);
        assert_eq!(c[0].0, "calculator");
    }
}

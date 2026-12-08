//! Engine: owns the model bytes and the agent; exposes a JSON-in/JSON-out command API.
//! Platform-independent (used by the WASM FFI and by tests).

use crate::agent::Agent;
use crate::gguf::Gguf;
use crate::json::{self, J};
use crate::model::Model;
use crate::tokenizer::Tokenizer;
use crate::traits::Clock;

pub struct StagedModel {
    gguf: Gguf,
    tensors: std::collections::HashMap<String, Vec<u8>>,
    total_bytes: u64,
}

pub struct GpuStaged {
    gguf: Gguf,
    small_names: Vec<String>,
    total_bytes: u64,
}

pub struct Engine {
    agent: Option<Agent>,
    buf: Vec<u8>,
    staged: Option<StagedModel>,
    gpu_staged: Option<GpuStaged>,
    gpu_logits: Vec<f32>,
    clock: fn() -> Box<dyn Clock>,
}

fn err(msg: impl Into<String>) -> J {
    J::obj().set("ev", "error").set("message", msg.into())
}

impl Engine {
    pub fn new(clock: fn() -> Box<dyn Clock>) -> Engine {
        Engine { agent: None, buf: Vec::new(), staged: None, gpu_staged: None, gpu_logits: Vec::new(), clock }
    }

    pub fn gpu_logits_ptr(&mut self, n: usize) -> *mut f32 {
        self.gpu_logits.resize(n, 0.0);
        self.gpu_logits.as_mut_ptr()
    }

    /// Reserve a buffer for `n` model bytes; returns a pointer the host writes into.
    pub fn alloc_model(&mut self, n: usize) -> Option<*mut u8> {
        self.unload();
        let mut v: Vec<u8> = Vec::new();
        if v.try_reserve_exact(n).is_err() {
            return None;
        }
        v.resize(n, 0);
        self.buf = v;
        Some(self.buf.as_mut_ptr())
    }

    pub fn model_buf_mut(&mut self) -> &mut Vec<u8> {
        &mut self.buf
    }

    pub fn unload(&mut self) {
        self.agent = None; // drop model (borrows buf/staged) before buffers
        self.buf = Vec::new();
        self.staged = None;
        self.gpu_staged = None;
    }

    /// Stage a direct-to-GPU model load: parses only the GGUF header and returns
    /// small 1D norm/bias tensors (to read into WASM) + 2D weight tensors (to stream
    /// directly from Blob to GPUBuffer without touching WASM memory).
    pub fn begin_gpu_model(&mut self, header: &[u8], file_len: u64) -> J {
        self.unload();
        let g = match Gguf::parse(header, file_len) {
            Ok(g) => g,
            Err(e) => return err(e),
        };
        if let Err(e) = Tokenizer::from_gguf(&g) {
            return err(e);
        }
        let arch = g.get_s("general.architecture").unwrap_or("llama");
        if !crate::model::SUPPORTED_ARCHS.contains(&arch) {
            return err(format!("architecture '{arch}' is not supported"));
        }
        let n_layers = g.get_u(&format!("{arch}.block_count")).unwrap_or(0) as usize;
        let mut small_names = Vec::new();
        let mut small = Vec::new();
        let mut add_small = |name: &str| {
            if let Some(t) = g.tensors.get(name) {
                if crate::gguf::type_block(t.ty).is_none() {
                    return;
                }
                small_names.push(name.to_string());
                small.push(J::obj().set("name", name).set("offset", t.offset).set("len", t.nbytes));
            }
        };
        add_small("output_norm.weight");
        add_small("rope_freqs.weight");
        for l in 0..n_layers {
            for s in ["attn_norm.weight", "ffn_norm.weight", "attn_q.bias", "attn_k.bias", "attn_v.bias", "attn_q_norm.weight", "attn_k_norm.weight"] {
                add_small(&format!("blk.{l}.{s}"));
            }
        }
        let mut weights = Vec::new();
        let mut add_w = |name: &str| -> Result<(), String> {
            let t = g.tensors.get(name).ok_or_else(|| format!("missing tensor {name}"))?;
            if crate::gguf::type_block(t.ty).is_none() {
                return Err(format!("tensor {name} has unsupported type {}", t.ty));
            }
            let cols = t.dims[0] as usize;
            let rows = t.dims[1..].iter().product::<u64>().max(1) as usize;
            weights.push(
                J::obj()
                    .set("name", name)
                    .set("ty", t.ty as usize)
                    .set("offset", t.offset)
                    .set("len", t.nbytes)
                    .set("cols", cols)
                    .set("rows", rows),
            );
            Ok(())
        };
        if let Err(e) = add_w("token_embd.weight") {
            return err(e);
        }
        if g.tensors.contains_key("output.weight") {
            if let Err(e) = add_w("output.weight") {
                return err(e);
            }
        }
        for l in 0..n_layers {
            for s in ["attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"] {
                if let Err(e) = add_w(&format!("blk.{l}.{s}")) {
                    return err(e);
                }
            }
        }
        self.gpu_staged = Some(GpuStaged { gguf: g, small_names, total_bytes: file_len });
        J::obj().set("ok", true).set("small", J::Arr(small)).set("weights", J::Arr(weights))
    }

    /// Finish direct-to-GPU model load using the packed small-tensor bytes.
    pub fn finish_gpu_model(&mut self, small_bytes: &[u8], ctx: usize) -> J {
        let Some(gs) = self.gpu_staged.take() else {
            return err("no gpu-staged model");
        };
        let mut off_map = std::collections::HashMap::with_capacity(gs.small_names.len());
        let mut off = 0usize;
        for name in &gs.small_names {
            if let Some(t) = gs.gguf.tensors.get(name) {
                if off + t.nbytes > small_bytes.len() {
                    return err("small tensor buffer truncated");
                }
                off_map.insert(name.as_str(), unsafe { small_bytes.as_ptr().add(off) });
                off += t.nbytes;
            }
        }
        let model = match Model::load_gpu(&gs.gguf, &|name, _| off_map.get(name).copied().unwrap_or(core::ptr::null()), ctx) {
            Ok(m) => m,
            Err(e) => return err(e),
        };
        let tok = match Tokenizer::from_gguf(&gs.gguf) {
            Ok(t) => t,
            Err(e) => return err(e),
        };
        self.activate_model(model, tok, gs.total_bytes)
    }

    /// Stage a >2 GB GGUF by parsing its header and allocating one buffer per tensor
    /// (bypassing wasm32's 2.14 GB `isize::MAX` single-`Vec` limit).
    pub fn begin_model(&mut self, header: &[u8], file_len: u64) -> J {
        self.unload();
        let g = match Gguf::parse(header, file_len) {
            Ok(g) => g,
            Err(e) => return err(e),
        };
        if let Err(e) = Tokenizer::from_gguf(&g) {
            return err(e);
        }
        let mut tensors = std::collections::HashMap::with_capacity(g.tensors.len());
        let mut specs = Vec::with_capacity(g.tensors.len());
        for (name, t) in &g.tensors {
            let mut v = Vec::new();
            if v.try_reserve_exact(t.nbytes).is_err() {
                return err(format!("not enough memory for tensor {name} ({} MB)", t.nbytes >> 20));
            }
            v.resize(t.nbytes, 0);
            let ptr = v.as_ptr() as usize;
            tensors.insert(name.clone(), v);
            specs.push(J::obj().set("ptr", ptr).set("offset", t.offset).set("len", t.nbytes));
        }
        self.staged = Some(StagedModel { gguf: g, tensors, total_bytes: file_len });
        J::obj().set("ok", true).set("tensors", J::Arr(specs))
    }

    /// Finish loading a staged >2 GB model after the host has populated its tensor buffers.
    pub fn finish_model(&mut self, ctx: usize) -> J {
        let Some(staged) = self.staged.as_ref() else {
            return err("no staged model");
        };
        let map = &staged.tensors;
        let model = match Model::load_with(&staged.gguf, &|name, _| map[name].as_ptr(), ctx) {
            Ok(m) => m,
            Err(e) => {
                self.staged = None;
                return err(e);
            }
        };
        let tok = match Tokenizer::from_gguf(&staged.gguf) {
            Ok(t) => t,
            Err(e) => {
                self.staged = None;
                return err(e);
            }
        };
        let total = staged.total_bytes;
        let info = self.activate_model(model, tok, total);
        info
    }

    fn activate_model(&mut self, model: Model, tok: Tokenizer, bytes: u64) -> J {
        let c = model.cfg.clone();
        let kv = model.kv_bytes();
        let agent = Agent::new(Box::new(tok), Box::new(model), (self.clock)());
        let info = J::obj()
            .set("ev", "loaded")
            .set("name", c.name.as_str())
            .set("arch", c.arch.as_str())
            .set("layers", c.n_layers)
            .set("dim", c.dim)
            .set("heads", c.n_heads)
            .set("kv_heads", c.n_kv_heads)
            .set("head_dim", c.head_dim)
            .set("vocab", c.vocab)
            .set("ctx", c.ctx)
            .set("train_ctx", c.train_ctx)
            .set("quant", c.file_type.as_str())
            .set("template", agent.tpl.name())
            .set("bytes", bytes)
            .set("kv_bytes", kv);
        self.agent = Some(agent);
        info
    }

    /// Parse the model in the buffer and create the agent.
    pub fn load(&mut self, ctx: usize) -> J {
        self.agent = None;
        let g = match Gguf::parse(&self.buf, self.buf.len() as u64) {
            Ok(g) => g,
            Err(e) => return err(e),
        };
        let tok = match Tokenizer::from_gguf(&g) {
            Ok(t) => t,
            Err(e) => return err(e),
        };
        let model = match Model::load(&g, self.buf.as_ptr(), ctx) {
            Ok(m) => m,
            Err(e) => return err(e),
        };
        self.activate_model(model, tok, self.buf.len() as u64)
    }

    /// Inspect a GGUF header (`bytes` may be a prefix of a file of `file_len` bytes) and report
    /// whether this engine can run it — used before loading or while downloading.
    /// Text of a PDF: `{ok, text, pages}` or `{ev:"error", message}`.
    pub fn pdf_text(bytes: &[u8]) -> J {
        match crate::pdf::extract_text(bytes) {
            Ok((text, pages)) => J::obj().set("ok", true).set("pages", pages).set("text", text),
            Err(e) => err(e),
        }
    }

    pub fn inspect(bytes: &[u8], file_len: u64) -> J {
        let g = match Gguf::parse(bytes, file_len) {
            Ok(g) => g,
            Err(e) => return err(e).set("supported", false),
        };
        let arch = g.get_s("general.architecture").unwrap_or("?").to_string();
        let mut problems = Vec::new();
        if !crate::model::SUPPORTED_ARCHS.contains(&arch.as_str()) {
            problems.push(J::Str(format!("architecture '{arch}' not supported")));
        }
        let tk = g.get_s("tokenizer.ggml.model").unwrap_or("?");
        if tk != "gpt2" && tk != "llama" {
            problems.push(J::Str(format!("tokenizer '{tk}' not supported")));
        }
        let mut params = 0u64;
        let mut types = std::collections::BTreeMap::new();
        for t in g.tensors.values() {
            params += t.dims.iter().product::<u64>();
            if crate::gguf::type_block(t.ty).is_none() {
                problems.push(J::Str(format!("tensor type {} not supported", t.ty)));
            }
            *types.entry(crate::gguf::type_name(t.ty)).or_insert(0usize) += 1;
        }
        problems.dedup();
        J::obj()
            .set("ev", "inspect")
            .set("name", g.get_s("general.name").unwrap_or(""))
            .set("arch", arch.as_str())
            .set("params", params as f64)
            .set("tensors", g.tensors.len())
            .set("types", J::Obj(types.into_iter().map(|(k, v)| (k.to_string(), J::from(v))).collect()))
            .set("train_ctx", g.get_u(&format!("{arch}.context_length")).unwrap_or(0) as f64)
            .set("supported", problems.is_empty())
            .set("problems", J::Arr(problems))
    }

    pub fn loaded(&self) -> bool {
        self.agent.is_some()
    }

    /// Install an already-built agent (used by tests and alternative backends).
    pub fn set_agent(&mut self, a: Agent) {
        self.agent = Some(a);
    }

    /// Dispatch a command. `cmd` is the command name, `arg` its JSON argument (may be Null).
    pub fn command(&mut self, cmd: &str, arg: &str) -> J {
        let a = if arg.trim().is_empty() {
            J::Null
        } else {
            match json::parse(arg) {
                Ok(v) => v,
                Err(e) => return err(format!("bad JSON argument: {e}")),
            }
        };
        if cmd == "native_tool" {
            let name = a.gs("name").unwrap_or("");
            let args = a.get("args").cloned().unwrap_or(J::obj());
            return match crate::tools::run_native(name, &args) {
                Some(Ok(r)) => J::obj().set("ok", true).set("result", r),
                Some(Err(e)) => J::obj().set("ok", false).set("result", e),
                None => J::obj().set("ok", false).set("result", format!("no native tool '{name}'")),
            };
        }
        if cmd == "selftest" {
            // Verifies the compiled kernels (SIMD in WASM) against float references.
            let mut ok = true;
            let mut res = Vec::new();
            for ty in crate::quant::ALL_TYPES {
                let e = crate::quant::kernel_error(ty, 7 + ty as u64);
                let pass = e < 0.02;
                ok &= pass;
                res.push(J::obj().set("type", crate::gguf::type_name(ty)).set("rel_err", e as f64).set("pass", pass));
            }
            let calc_ok = crate::tools::calc("2^10+sqrt(16)").ok() == Some(1028.0);
            let json_ok = json::parse(r#"{"a":[1,"\u00e9"]}"#).is_ok();
            ok &= calc_ok && json_ok;
            return J::obj().set("ok", ok).set("kernels", J::Arr(res)).set("calc", calc_ok).set("json", json_ok);
        }
        if cmd == "parse_tool_calls" {
            let calls = crate::agent::parse_tool_calls(a.str().unwrap_or(""));
            return J::Arr(calls.into_iter().map(|(n, a)| J::obj().set("name", n).set("args", a)).collect());
        }
        let ag = match self.agent.as_mut() {
            Some(a) => a,
            None => return err("no model loaded"),
        };
        match cmd {
            "configure" => {
                ag.configure(&a);
                J::obj().set("ev", "ok")
            }
            "user" => ag.user(a.str().unwrap_or("")),
            "step" => ag.step(),
            "gpu_step" => ag.gpu_step(),
            "gpu_step_done" => ag.gpu_step_done(&mut self.gpu_logits),
            "gpu_manifest" => ag.model.gpu_manifest().unwrap_or_else(|| err("gpu manifest unavailable")),
            "gpu_enable" => {
                ag.model.release_cpu_kv();
                self.buf = Vec::new();
                self.staged = None;
                J::obj().set("ok", true)
            }
            "tool_result" => ag.tool_result(&a),
            "stop" => ag.stop(),
            "reset" => {
                ag.reset();
                J::obj().set("ev", "ok")
            }
            "transcript" => ag.transcript(),
            "context" => J::obj().set("text", ag.context_text()),
            "busy" => J::Bool(ag.is_busy()),
            "bench" => ag.bench(a.gn("prefill").unwrap_or(128.0) as usize, a.gn("gen").unwrap_or(16.0) as usize),
            "tokenize" => {
                let mut ids = Vec::new();
                ag.tok.encode(a.str().unwrap_or(""), true, &mut ids);
                J::Arr(ids.into_iter().map(J::from).collect())
            }
            _ => err(format!("unknown command '{cmd}'")),
        }
    }
}

//! Abstractions the agent depends on (dependency inversion): the agent loop knows nothing
//! about transformers, GGUF or BPE — only these interfaces. Concrete implementations live in
//! `model.rs` / `tokenizer.rs`; tests use small fakes.

/// A causal language model with an internal KV cache.
pub trait LanguageModel {
    /// Process `toks` starting at the current position; return logits of the last token
    /// when `want_logits` (otherwise an empty Vec). Advances the position.
    fn forward(&mut self, toks: &[u32], want_logits: bool) -> Vec<f32>;
    /// Rewind/forward the cache position (tokens past it are discarded).
    fn set_pos(&mut self, pos: usize);
    fn pos(&self) -> usize;
    /// Maximum context length in tokens.
    fn ctx(&self) -> usize;
    /// Architecture name, e.g. "qwen3" (used for template quirks).
    fn arch(&self) -> &str;
    /// Optional tensor/config manifest for GPU offloading.
    fn gpu_manifest(&self) -> Option<crate::json::J> {
        None
    }
    /// Release CPU KV cache buffers once GPU owns them.
    fn release_cpu_kv(&mut self) {}
}

/// Text <-> token conversion.
pub trait TextCodec {
    /// Encode text; when `special`, control-token strings are recognized.
    fn encode(&self, text: &str, special: bool, out: &mut Vec<u32>);
    /// Raw bytes for a token.
    fn token_bytes(&self, id: u32) -> Vec<u8>;
    fn is_control(&self, id: u32) -> bool;
    fn token_id(&self, s: &str) -> Option<u32>;
    fn bos(&self) -> Option<u32>;
    fn eos(&self) -> Option<u32>;
    fn add_bos(&self) -> bool;
}

/// Monotonic time source in milliseconds.
pub trait Clock {
    fn now_ms(&self) -> f64;
}

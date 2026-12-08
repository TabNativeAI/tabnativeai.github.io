use crate::gguf::Gguf;
use crate::testutil::{add_bpe_tokenizer, GgufBuilder, V};
use crate::tokenizer::{Tokenizer, Utf8Stream};
use crate::traits::TextCodec;

fn bpe(pre: &str) -> Tokenizer {
    let mut g = GgufBuilder::new();
    add_bpe_tokenizer(&mut g, pre, &[("h", "e"), ("l", "l"), ("he", "ll"), ("hell", "o"), (" ", "w"), ("o", "r")]);
    let b = g.build();
    Tokenizer::from_gguf(&Gguf::parse(&b, b.len() as u64).unwrap()).unwrap()
}

fn decode(t: &Tokenizer, ids: &[u32]) -> String {
    let mut s = Utf8Stream::default();
    let mut out = String::new();
    for &i in ids {
        out.push_str(&s.push(&t.token_bytes(i)));
    }
    out
}

fn enc(t: &Tokenizer, s: &str, special: bool) -> Vec<u32> {
    let mut v = Vec::new();
    t.encode(s, special, &mut v);
    v
}

#[test]
fn bpe_merges_apply() {
    let t = bpe("qwen2");
    let ids = enc(&t, "hello", false);
    assert_eq!(ids.len(), 1, "hello should merge to one token");
    assert_eq!(decode(&t, &ids), "hello");
}

#[test]
fn bpe_roundtrip_many_pretokenizers() {
    let text = "Hello world!  It's 12345 apples.\n\n  Ünïcødé 🚀 tabs\tand 'LL  done   ";
    for pre in ["qwen2", "llama-bpe", "smollm", "default", "gpt2"] {
        let t = bpe(pre);
        let ids = enc(&t, text, false);
        assert_eq!(decode(&t, &ids), text, "roundtrip failed for pre={pre}");
    }
}

#[test]
fn specials_only_when_allowed() {
    let t = bpe("qwen2");
    let s = "<|im_start|>user\nhi<|im_end|>";
    let with = enc(&t, s, true);
    let without = enc(&t, s, false);
    let im_start = t.token_id("<|im_start|>").unwrap();
    assert_eq!(with[0], im_start);
    assert!(!without.contains(&im_start), "special tokens must not be injectable from content");
    assert_eq!(decode(&t, &with), s);
    assert!(t.is_control(im_start));
    assert!(!t.is_control(5));
    // user-defined (type 4) tokens are matched too but are not "control"
    let think = t.token_id("<think>").unwrap();
    assert!(!t.is_control(think));
    assert_eq!(enc(&t, "<think>x", true)[0], think);
}

#[test]
fn trait_impl_matches() {
    let t = bpe("qwen2");
    let c: &dyn TextCodec = &t;
    let mut v = Vec::new();
    c.encode("hello", false, &mut v);
    assert_eq!(v.len(), 1);
    assert_eq!(c.token_bytes(v[0]), b"hello");
    assert!(c.eos().is_some());
    assert_eq!(c.bos(), None);
    assert!(!c.add_bos());
    assert!(c.token_id("<|im_end|>").is_some());
    assert!(!c.is_control(0));
    assert!(t.token_bytes(999_999).is_empty());
}

#[test]
fn digit_grouping() {
    // llama3 groups up to 3 digits, qwen2 splits each digit
    let l3 = bpe("llama-bpe");
    let q2 = bpe("qwen2");
    assert_eq!(enc(&l3, "1234", false).len(), 4); // no digit merges in vocab: 4 byte tokens either way
    assert_eq!(decode(&q2, &enc(&q2, "1234", false)), "1234");
}

#[test]
fn rejects_unknown_tokenizer() {
    let mut g = GgufBuilder::new();
    g.kv("tokenizer.ggml.model", V::Str("bert".into()));
    let b = g.build();
    assert!(Tokenizer::from_gguf(&Gguf::parse(&b, b.len() as u64).unwrap()).is_err());
    let mut g = GgufBuilder::new();
    g.kv("tokenizer.ggml.model", V::Str("gpt2".into()));
    let b = g.build();
    assert!(Tokenizer::from_gguf(&Gguf::parse(&b, b.len() as u64).unwrap()).err().unwrap().contains("tokens"));
}

fn spm() -> Tokenizer {
    let mut toks = vec!["<unk>".to_string(), "<s>".into(), "</s>".into()];
    let mut types = vec![2, 3, 3];
    let mut scores = vec![0.0, 0.0, 0.0];
    for b in 0..256 {
        toks.push(format!("<0x{b:02X}>"));
        types.push(6);
        scores.push(0.0);
    }
    for (p, s) in [("▁", -1.0), ("h", -2.0), ("i", -2.0), ("▁h", -1.5), ("▁hi", -0.5), ("t", -2.0), ("▁t", -1.6)] {
        toks.push(p.into());
        types.push(1);
        scores.push(s);
    }
    let mut g = GgufBuilder::new();
    g.kv("tokenizer.ggml.model", V::Str("llama".into()))
        .kv("tokenizer.ggml.tokens", V::ArrStr(toks))
        .kv("tokenizer.ggml.token_type", V::ArrI32(types))
        .kv("tokenizer.ggml.scores", V::ArrF32(scores))
        .kv("tokenizer.ggml.bos_token_id", V::U32(1))
        .kv("tokenizer.ggml.eos_token_id", V::U32(2));
    let b = g.build();
    Tokenizer::from_gguf(&Gguf::parse(&b, b.len() as u64).unwrap()).unwrap()
}

#[test]
fn spm_merges_and_byte_fallback() {
    let t = spm();
    assert!(t.add_bos);
    assert_eq!(t.bos, Some(1));
    let ids = enc(&t, "hi", false);
    assert_eq!(ids, vec![t.token_id("▁hi").unwrap()]);
    let ids = enc(&t, "hi é", false);
    assert_eq!(decode(&t, &ids), " hi é"); // SPM adds a leading space
    assert!(ids.iter().any(|&i| t.token_bytes(i).len() == 1 && t.token_bytes(i)[0] >= 0x80));
    assert_eq!(decode(&t, &enc(&t, "</s>", true)), "</s>");
}

#[test]
fn utf8_stream_buffers_partial_chars() {
    let mut s = Utf8Stream::default();
    let bytes = "é".as_bytes();
    assert_eq!(s.push(&bytes[..1]), "");
    assert_eq!(s.push(&bytes[1..]), "é");
    assert_eq!(s.push(&[b'a', 0xE2]), "a");
    assert_eq!(s.push(&[0x82, 0xAC]), "€");
    // invalid sequence is flushed lossily
    assert_eq!(s.push(&[0xFF, b'b']), "\u{FFFD}b");
}

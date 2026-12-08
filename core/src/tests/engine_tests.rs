use super::model_tests::{tiny_gguf, Opts};
use crate::engine::Engine;
use crate::host_clock;
use crate::json::J;

fn loaded_engine() -> Engine {
    let (bytes, _) = tiny_gguf(&Opts { arch: "qwen2", wty: 8, tokenizer: true, ..Default::default() });
    let mut e = Engine::new(host_clock);
    let p = e.alloc_model(bytes.len()).unwrap();
    unsafe { core::ptr::copy_nonoverlapping(bytes.as_ptr(), p, bytes.len()) };
    let info = e.load(256);
    assert_eq!(info.gs("ev"), Some("loaded"), "{}", info.dump());
    e
}

#[test]
fn commands_without_model() {
    let mut e = Engine::new(host_clock);
    assert!(!e.loaded());
    assert_eq!(e.command("step", "").gs("ev"), Some("error"));
    assert!(e.command("step", "{bad").gs("message").unwrap().contains("bad JSON"));
    let r = e.command("native_tool", r#"{"name":"calculator","args":{"expression":"2+2"}}"#);
    assert_eq!(r.gs("result"), Some("4"));
    assert_eq!(r.gb("ok"), Some(true));
    let r = e.command("native_tool", r#"{"name":"calculator","args":{"expression":"2+"}}"#);
    assert_eq!(r.gb("ok"), Some(false));
    let r = e.command("native_tool", r#"{"name":"zzz"}"#);
    assert!(r.gs("result").unwrap().contains("no native tool"));
    let st = e.command("selftest", "");
    assert_eq!(st.gb("ok"), Some(true), "{}", st.dump());
    assert_eq!(st.get("kernels").unwrap().arr().unwrap().len(), 13);
    let r = e.command("parse_tool_calls", r#""<tool_call>{\"name\":\"x\",\"arguments\":{}}</tool_call>""#);
    assert_eq!(r.arr().unwrap()[0].gs("name"), Some("x"));
}

#[test]
fn load_errors_reported() {
    let mut e = Engine::new(host_clock);
    e.alloc_model(16).unwrap();
    assert!(e.load(256).gs("message").unwrap().contains("truncated") || e.load(256).gs("ev") == Some("error"));
    // valid GGUF without tokenizer
    let (bytes, _) = tiny_gguf(&Opts::default());
    *e.model_buf_mut() = bytes;
    assert!(e.load(256).gs("message").unwrap().contains("tokens"));
    // tokenizer present but model broken
    let (bytes, _) = tiny_gguf(&Opts { arch: "gemma", tokenizer: true, ..Default::default() });
    *e.model_buf_mut() = bytes;
    assert!(e.load(256).gs("message").unwrap().contains("not supported"));
    assert!(e.alloc_model(usize::MAX / 2).is_none(), "huge alloc fails gracefully");
}

#[test]
fn full_pipeline_runs() {
    let mut e = loaded_engine();
    assert!(e.loaded());
    assert_eq!(e.command("configure", r#"{"system":"be brief","max_tokens":12,"temperature":0.8,"seed":3}"#).gs("ev"), Some("ok"));
    assert_eq!(e.command("user", r#""hi""#).gs("ev"), Some("started"));
    assert_eq!(e.command("busy", ""), J::Bool(true));
    let mut done = None;
    for _ in 0..1000 {
        let ev = e.command("step", "");
        if ev.gs("ev") == Some("done") || ev.gs("ev") == Some("tool_calls") {
            done = Some(ev);
            break;
        }
    }
    let done = done.expect("agent finished");
    assert!(done.get("stats").is_some());
    assert!(e.command("context", "").gs("text").unwrap().contains("be brief"));
    assert!(e.command("transcript", "").arr().unwrap().len() >= 2);
    assert_eq!(e.command("stop", "").gs("ev").is_some(), true);
    assert_eq!(e.command("reset", "").gs("ev"), Some("ok"));
    assert_eq!(e.command("tool_result", r#"{"id":1}"#).gs("ev"), Some("error"));
    assert_eq!(e.command("whatever", "").gs("ev"), Some("error"));
    let b = e.command("bench", r#"{"prefill":40,"gen":3}"#);
    assert!(b.gn("prefill_tps").unwrap() > 0.0 && b.gn("gen_tps").unwrap() > 0.0, "{}", b.dump());
    assert_eq!(e.command("tokenize", r#""hi""#).arr().unwrap().len(), 1);
    e.unload();
    assert!(!e.loaded());
}

#[test]
fn set_agent_injection() {
    use crate::agent::Agent;
    use crate::testutil::{FakeClock, FakeCodec, FakeLm, LmLog};
    use std::rc::Rc;
    let codec = FakeCodec::chatml();
    let reply = codec.ids("yo<|im_end|>");
    let lm = FakeLm::new(vec![reply], 1024, Rc::new(LmLog::default()));
    let mut e = Engine::new(host_clock);
    e.set_agent(Agent::new(Box::new(codec), Box::new(lm), Box::new(FakeClock(Default::default()))));
    assert!(e.loaded());
    e.command("user", r#""q""#);
    let mut text = String::new();
    for _ in 0..100 {
        let ev = e.command("step", "");
        text.push_str(ev.gs("text").unwrap_or(""));
        if ev.gs("ev") == Some("done") {
            break;
        }
    }
    assert_eq!(text, "yo");
}

#[test]
fn inspect_reports_support() {
    let (bytes, _) = tiny_gguf(&Opts { arch: "qwen2", wty: 8, tokenizer: true, ..Default::default() });
    let r = Engine::inspect(&bytes, bytes.len() as u64);
    assert_eq!(r.gb("supported"), Some(true), "{}", r.dump());
    assert_eq!(r.gs("arch"), Some("qwen2"));
    assert!(r.gn("params").unwrap() > 0.0);
    let (bytes, _) = tiny_gguf(&Opts { arch: "gemma", ..Default::default() });
    let r = Engine::inspect(&bytes, bytes.len() as u64);
    assert_eq!(r.gb("supported"), Some(false));
    assert_eq!(r.get("problems").unwrap().arr().unwrap().len(), 2); // arch + tokenizer
    let r = Engine::inspect(b"junk", 4);
    assert_eq!(r.gb("supported"), Some(false));
    let mut g = crate::testutil::GgufBuilder::new();
    g.tensor("x", &[32], 20, vec![0; 32]);
    let b = g.build();
    assert!(Engine::inspect(&b, b.len() as u64).get("problems").unwrap().dump().contains("tensor type 20"));
}

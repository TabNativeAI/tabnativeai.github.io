use crate::agent::{parse_tool_calls, Agent};
use crate::chat::{Msg, Role};
use crate::json::{parse, J};
use crate::testutil::{FakeClock, FakeCodec, FakeLm, LmLog};
use crate::traits::TextCodec;
use std::cell::Cell;
use std::rc::Rc;

const END: &str = "<|im_end|>";

fn build(codec: FakeCodec, replies: &[&str], ctx: usize, arch: &str) -> (Agent, Rc<LmLog>) {
    let log = Rc::new(LmLog::default());
    let reps = replies.iter().map(|r| codec.ids(r)).collect();
    let mut lm = FakeLm::new(reps, ctx, log.clone());
    lm.arch = arch.into();
    let a = Agent::new(Box::new(codec), Box::new(lm), Box::new(FakeClock(Cell::new(0.0))));
    (a, log)
}

fn agent(replies: &[&str]) -> (Agent, Rc<LmLog>) {
    build(FakeCodec::chatml(), replies, 4096, "qwen2")
}

fn tools_cfg(mode: &str) -> J {
    parse(&format!(
        r#"{{"system":"You are a test agent.","tools":[
            {{"name":"calculator","description":"math","parameters":{{"type":"object","properties":{{"expression":{{"type":"string"}}}}}},"mode":"{mode}"}},
            {{"name":"page_read","description":"read page","mode":"off"}}
        ]}}"#
    ))
    .unwrap()
}

/// Step until a terminal-ish event; returns (all events, streamed text).
fn run(a: &mut Agent) -> (Vec<J>, String) {
    let mut evs = Vec::new();
    let mut text = String::new();
    for _ in 0..100_000 {
        let e = a.step();
        if let Some(t) = e.gs("text") {
            text.push_str(t);
        }
        let ev = e.gs("ev").unwrap().to_string();
        evs.push(e);
        if ev == "done" || ev == "tool_calls" || ev == "idle" || ev == "waiting" || ev == "error" {
            break;
        }
    }
    (evs, text)
}

fn last_ev(evs: &[J]) -> &J {
    evs.last().unwrap()
}

#[test]
fn simple_answer() {
    let (mut a, log) = agent(&[&format!("Hello there!{END}")]);
    a.configure(&parse(r#"{"system":"sys","temperature":0}"#).unwrap());
    assert!(!a.is_busy());
    assert_eq!(a.user("hi").gs("ev"), Some("started"));
    assert!(a.is_busy());
    let (evs, text) = run(&mut a);
    assert_eq!(text, "Hello there!");
    let done = last_ev(&evs);
    assert_eq!(done.gs("ev"), Some("done"));
    assert_eq!(done.gs("reason"), Some("stop"));
    assert!(evs.iter().any(|e| e.gs("ev") == Some("prefill")));
    let stats = done.get("stats").unwrap();
    assert!(stats.gn("gen_tokens").unwrap() > 0.0);
    assert!(stats.gn("prompt_tokens").unwrap() > 0.0);
    let tr = a.transcript();
    let tr = tr.arr().unwrap();
    assert_eq!(tr.len(), 2);
    assert_eq!(tr[1].gs("role"), Some("assistant"));
    assert_eq!(tr[1].gs("content"), Some("Hello there!"));
    assert!(!log.forwards.borrow().is_empty());
    assert_eq!(a.step().gs("ev"), Some("idle"));
    assert!(a.context_text().contains("<|im_start|>system\nsys"));
}

#[test]
fn tool_call_auto_roundtrip_and_kv_reuse() {
    let call = r#"<tool_call>{"name":"calculator","arguments":{"expression":"6*7"}}</tool_call>"#;
    let (mut a, log) = agent(&[call, &format!("It is 42.{END}")]);
    a.configure(&tools_cfg("auto"));
    a.user("what is 6*7?");
    let (evs, _) = run(&mut a);
    let tc = last_ev(&evs);
    assert_eq!(tc.gs("ev"), Some("tool_calls"));
    let calls = tc.get("calls").unwrap().arr().unwrap();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].gs("name"), Some("calculator"));
    assert_eq!(calls[0].gb("needs_approval"), Some(false));
    assert_eq!(calls[0].get("args").unwrap().gs("expression"), Some("6*7"));
    assert_eq!(a.step().gs("ev"), Some("waiting"));
    let id = calls[0].gn("id").unwrap();
    // unknown id is rejected
    assert_eq!(a.tool_result(&J::obj().set("id", 999.0)).gs("ev"), Some("error"));
    let r = a.tool_result(&J::obj().set("id", id).set("ok", true).set("result", "42"));
    assert_eq!(r.gs("ev"), Some("resumed"));
    let (evs, text) = run(&mut a);
    assert_eq!(text, "It is 42.");
    assert_eq!(last_ev(&evs).gs("reason"), Some("stop"));
    // second prefill reused the cached prefix
    let sp = log.set_pos.borrow();
    assert!(sp.len() >= 2 && sp[1] > 0, "expected KV prefix reuse, set_pos = {:?}", *sp);
    let ctx = a.context_text();
    assert!(ctx.contains("<tool_response>\n42\n</tool_response>"));
    assert!(ctx.contains("\"name\":\"calculator\""));
    assert!(!ctx.contains("page_read"), "Off tools are hidden from the model");
}

#[test]
fn ask_mode_flags_approval_and_error_results() {
    let call = r#"<tool_call>{"name":"calculator","arguments":{"expression":"1"}}</tool_call>"#;
    let (mut a, _) = agent(&[call, &format!("ok{END}")]);
    a.configure(&tools_cfg("ask"));
    a.user("x");
    let (evs, _) = run(&mut a);
    let c = &last_ev(&evs).get("calls").unwrap().arr().unwrap()[0];
    assert_eq!(c.gb("needs_approval"), Some(true));
    // a denial is reported as an error result and the loop continues
    a.tool_result(&J::obj().set("id", c.gn("id").unwrap()).set("ok", false).set("result", "User denied"));
    assert!(a.context_text().contains("Error: User denied"));
    let (evs, _) = run(&mut a);
    assert_eq!(last_ev(&evs).gs("ev"), Some("done"));
}

#[test]
fn blocked_and_unknown_tools_continue_automatically() {
    let call = r#"<tool_call>{"name":"page_read","arguments":{}}</tool_call>"#;
    let (mut a, _) = agent(&[call, &format!("fine{END}")]);
    a.configure(&tools_cfg("auto"));
    a.user("x");
    let (evs, _) = run(&mut a);
    let tc = last_ev(&evs);
    let c = &tc.get("calls").unwrap().arr().unwrap()[0];
    assert!(c.gs("blocked").unwrap().contains("disabled"));
    // agent already resumed on its own
    let (evs, text) = run(&mut a);
    assert_eq!(text, "fine");
    assert_eq!(last_ev(&evs).gs("ev"), Some("done"));

    let call = r#"<tool_call>{"name":"nope","arguments":{}}</tool_call>"#;
    let (mut a, _) = agent(&[call, &format!("ok{END}")]);
    a.configure(&tools_cfg("auto"));
    a.user("x");
    let (evs, _) = run(&mut a);
    let c = &last_ev(&evs).get("calls").unwrap().arr().unwrap()[0];
    let msg = c.gs("blocked").unwrap();
    assert!(msg.contains("unknown tool"));
    // the model is told what it can use instead; disabled tools are not advertised
    assert!(msg.contains("Available tools: calculator."), "{msg}");
    assert!(!msg.contains("page_read"));
}

#[test]
fn step_limit_stops_runaway_loops() {
    let call = r#"<tool_call>{"name":"calculator","arguments":{"expression":"1"}}</tool_call>"#;
    let (mut a, _) = agent(&[call, call, call]);
    let mut cfg = tools_cfg("auto");
    if let J::Obj(ref mut o) = cfg {
        o.push(("max_steps".into(), J::Num(1.0)));
    }
    a.configure(&cfg);
    a.user("loop");
    let (evs, _) = run(&mut a);
    let id = last_ev(&evs).get("calls").unwrap().arr().unwrap()[0].gn("id").unwrap();
    a.tool_result(&J::obj().set("id", id).set("result", "1"));
    let (evs, _) = run(&mut a);
    let e = last_ev(&evs);
    assert_eq!(e.gs("ev"), Some("done"));
    assert_eq!(e.gs("reason"), Some("max_steps"));
    assert!(a.context_text().contains("step limit"));
}

#[test]
fn stop_during_generation_and_waiting() {
    let (mut a, _) = agent(&[&format!("a long answer that goes on{END}")]);
    a.user("x");
    for _ in 0..5 {
        a.step();
    }
    let e = a.stop();
    assert_eq!(e.gs("reason"), Some("stopped"));
    assert!(!a.is_busy());
    assert_eq!(a.stop().gs("ev"), Some("idle"));

    let call = r#"<tool_call>{"name":"calculator","arguments":{"expression":"1"}}</tool_call>"#;
    let (mut a, _) = agent(&[call]);
    a.configure(&tools_cfg("auto"));
    a.user("x");
    run(&mut a);
    let e = a.stop();
    assert_eq!(e.gs("reason"), Some("stopped"));
    assert!(a.context_text().contains("Cancelled by the user"));
}

#[test]
fn busy_and_new_message_cancels_pending() {
    let call = r#"<tool_call>{"name":"calculator","arguments":{"expression":"1"}}</tool_call>"#;
    let (mut a, _) = agent(&[call, &format!("ok{END}")]);
    a.configure(&tools_cfg("auto"));
    a.user("x");
    assert_eq!(a.user("again").gs("ev"), Some("error")); // busy while prefilling
    run(&mut a);
    // waiting for tools: a new user message cancels the pending call
    assert_eq!(a.user("never mind").gs("ev"), Some("started"));
    assert!(a.context_text().contains("Cancelled: the user sent a new message"));
    a.reset();
    assert!(a.transcript().arr().unwrap().is_empty());
    assert!(!a.is_busy());
}

#[test]
fn max_tokens_and_result_truncation() {
    let (mut a, _) = agent(&["abcdefghijklmnopqrstuvwxyz0123456789"]);
    a.configure(&parse(r#"{"max_tokens":16,"max_result_chars":200}"#).unwrap());
    a.user("x");
    let (evs, text) = run(&mut a);
    assert_eq!(last_ev(&evs).gs("reason"), Some("max_tokens"));
    assert_eq!(text.chars().count(), 16);

    let call = r#"<tool_call>{"name":"calculator","arguments":{"expression":"1"}}</tool_call>"#;
    let (mut a, _) = agent(&[call, &format!("ok{END}")]);
    let mut cfg = tools_cfg("auto");
    if let J::Obj(ref mut o) = cfg {
        o.push(("max_result_chars".into(), J::Num(200.0)));
    }
    a.configure(&cfg);
    a.user("x");
    let (evs, _) = run(&mut a);
    let id = last_ev(&evs).get("calls").unwrap().arr().unwrap()[0].gn("id").unwrap();
    let big = "é".repeat(500);
    a.tool_result(&J::obj().set("id", id).set("result", J::obj().set("data", big)));
    assert!(a.context_text().contains("…[truncated]"));
}

#[test]
fn context_overflow_drops_old_messages() {
    let (mut a, _) = build(FakeCodec::chatml(), &[&format!("ok{END}"), &format!("ok{END}")], 300, "qwen2");
    a.configure(&parse(r#"{"max_tokens":50}"#).unwrap());
    for i in 0..6 {
        a.msgs.push(Msg::new(if i % 2 == 0 { Role::User } else { Role::Assistant }, "x".repeat(60)));
    }
    a.user("latest");
    let (evs, _) = run(&mut a);
    let st = last_ev(&evs).get("stats").unwrap();
    assert!(st.gn("dropped_messages").unwrap() > 0.0);
    assert!(a.context_text().contains("latest"));
    // a single message larger than the context is hard-truncated
    a.reset();
    a.user(&"y".repeat(5000));
    assert!(a.context_text().contains("[truncated to fit context]"));
}

#[test]
fn qwen3_no_think_prefix_and_think_toggle() {
    let codec = FakeCodec::with(&["<|im_start|>", "<|im_end|>", "<think>", "</think>"]);
    let (mut a, _) = build(codec, &[&format!("hi{END}")], 4096, "qwen3");
    a.user("x");
    assert!(a.context_text().ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"));
    let (evs, _) = run(&mut a);
    let pf = evs.iter().find(|e| e.gs("prefix").is_some()).unwrap();
    assert!(pf.gs("prefix").unwrap().contains("</think>"));
    a.configure(&parse(r#"{"think":true}"#).unwrap());
    a.reset();
    a.user("y");
    assert!(a.context_text().ends_with("<|im_start|>assistant\n"));
}

#[test]
fn configure_all_fields_and_eos_and_bos() {
    let mut codec = FakeCodec::chatml();
    codec.bos = Some(1001);
    codec.add_bos = true;
    codec.eos = Some(1002);
    let (mut a, log) = build(codec, &["hi<|endoftext|>"], 4096, "llama");
    a.configure(
        &parse(r#"{"max_steps":3,"max_tokens":100,"max_result_chars":500,"think":false,"prefill_chunk":4,
                   "temperature":0.7,"top_p":0.9,"top_k":20,"min_p":0.1,"rep_penalty":1.2,"seed":5}"#)
        .unwrap(),
    );
    assert_eq!(a.set.max_steps, 3);
    assert_eq!(a.set.max_tokens, 100);
    assert_eq!(a.set.prefill_chunk, 4);
    assert_eq!(a.set.sample.top_k, 20);
    assert!((a.set.sample.rep_penalty - 1.2).abs() < 1e-6);
    a.user("x");
    let (evs, text) = run(&mut a);
    assert_eq!(text, "hi");
    assert!(evs.iter().filter(|e| e.gs("ev") == Some("prefill")).count() > 2, "chunked prefill");
    assert_eq!(log.forwards.borrow()[0].1[0], 1001, "BOS first");
}

#[test]
fn stop_string_in_plain_text() {
    // a model that emits the stop marker as plain characters (not the special id)
    let codec = FakeCodec::with(&["<|im_start|>"]);
    let (mut a, _) = build(codec, &["done<|im_end|>junk"], 4096, "qwen2");
    a.user("x");
    let (evs, _) = run(&mut a);
    assert_eq!(last_ev(&evs).gs("reason"), Some("stop"));
    assert_eq!(a.transcript().arr().unwrap()[1].gs("content"), Some("done"));
}

#[test]
fn tool_call_parsing_variants() {
    let c = parse_tool_calls("<tool_call>\n```json\n{\"name\":\"a\",\"arguments\":\"{\\\"x\\\":1}\"}\n```\n</tool_call>");
    assert_eq!(c[0].1.gn("x"), Some(1.0));
    let c = parse_tool_calls("<tool_call>{\"name\":\"a\",\"arguments\":\"not json\"}</tool_call>");
    assert_eq!(c[0].1.gs("input"), Some("not json"));
    let c = parse_tool_calls("<think>hmm</think>```json\n{\"name\":\"b\",\"arguments\":{}}\n```");
    assert_eq!(c[0].0, "b");
    // bare JSON embedded in prose (seen from 0.5B models)
    let c = parse_tool_calls("Using the calculator function:\n\n{\n \"name\": \"calculator\",\n \"arguments\": {\"expression\": \"(17.5 / 100) * 2340\"}\n}\nDone {not json}");
    assert_eq!(c.len(), 1);
    assert_eq!(c[0].1.gs("expression"), Some("(17.5 / 100) * 2340"));
    // objects without arguments are not calls
    assert!(parse_tool_calls("{\"name\":\"b\"}").is_empty());
    let c = parse_tool_calls("<tool_call>{\"name\":\"a\"}</tool_call> and <tool_call>{\"name\":\"b\",\"arguments\":{}}");
    assert_eq!(c.len(), 2);
    assert!(parse_tool_calls("<tool_call>garbage</tool_call>").is_empty());
    assert!(parse_tool_calls("{\"no_name\":1}").is_empty());
}

#[test]
fn special_tool_tags_and_exact_replay() {
    // Qwen-style vocab where tool tags are single special tokens
    let names = ["<|im_start|>", "<|im_end|>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>"];
    let codec = FakeCodec::with(&names);
    let tc = codec.token_id("<tool_call>").unwrap();
    let tr = codec.token_id("<tool_response>").unwrap();
    let call = r#"<tool_call>{"name":"calculator","arguments":{"expression":"6*7"}}</tool_call>"#;
    let (mut a, log) = build(codec, &[call, &format!("42{END}")], 4096, "qwen2");
    a.configure(&tools_cfg("auto"));
    a.user("x");
    let (evs, _) = run(&mut a);
    // the system prompt's tool instructions use the special token, like in training
    let first_prompt = log.forwards.borrow().iter().take_while(|(p, t)| *p == 0 || t.len() > 1).flat_map(|(_, t)| t.clone()).collect::<Vec<_>>();
    assert!(first_prompt.contains(&tc), "system prompt must contain the <tool_call> special id");
    // the generated reply started with the special token too
    let reply_ids = a.msgs.last().unwrap().ids.clone();
    assert_eq!(reply_ids.first(), Some(&tc));
    let id = last_ev(&evs).get("calls").unwrap().arr().unwrap()[0].gn("id").unwrap();
    a.tool_result(&J::obj().set("id", id).set("result", "42"));
    let (evs, _) = run(&mut a);
    let st = last_ev(&evs).get("stats").unwrap();
    let cached = st.gn("cached_tokens").unwrap() as usize;
    assert!(cached >= first_prompt.len() + reply_ids.len() - 1, "whole previous turn reused from KV cache (cached {cached})");
    // tool response wrapper is a special token, not characters
    let fw = log.forwards.borrow();
    assert!(fw.iter().any(|(_, t)| t.contains(&tr)));
}

#[test]
fn repeated_identical_tool_calls_are_nudged_blocked_and_forced_to_answer() {
    let call = r#"<tool_call>{"name":"calculator","arguments":{"expression":"1+1"}}</tool_call>"#;
    let (mut a, _) = agent(&[call, call, call, &format!("The answer is 2.{END}")]);
    a.configure(&tools_cfg("auto"));
    a.user("loop");

    // 1st call: executes normally
    let (evs, _) = run(&mut a);
    let id1 = last_ev(&evs).get("calls").unwrap().arr().unwrap()[0].gn("id").unwrap();
    assert!(last_ev(&evs).get("calls").unwrap().arr().unwrap()[0].gs("blocked").is_none());
    a.tool_result(&J::obj().set("id", id1).set("result", "2"));

    // 2nd identical call: executes, but tool message includes a nudge note
    let (evs, _) = run(&mut a);
    let id2 = last_ev(&evs).get("calls").unwrap().arr().unwrap()[0].gn("id").unwrap();
    a.tool_result(&J::obj().set("id", id2).set("result", "2"));
    assert!(a.msgs.last().unwrap().content.contains("Do not repeat it"));

    // 3rd identical call: blocked immediately and tools are removed on the next turn
    let (evs, _) = run(&mut a);
    let tc = last_ev(&evs);
    assert_eq!(tc.gs("ev"), Some("tool_calls"));
    assert!(tc.get("calls").unwrap().arr().unwrap()[0].gs("blocked").is_some());
    assert!(!a.system_text().contains("<tools>"), "tools should be suppressed for forced final answer");

    // 4th turn: model produces a final reply
    let (evs, text) = run(&mut a);
    let done = last_ev(&evs);
    assert_eq!(done.gs("ev"), Some("done"));
    assert_eq!(done.gs("reason"), Some("stop"));
    assert_eq!(text, "The answer is 2.");
}

#[test]
fn repeated_calls_with_changing_results_are_allowed() {
    let call = r#"<tool_call>{"name":"calculator","arguments":{"expression":"tick"}}</tool_call>"#;
    let (mut a, _) = agent(&[call, call, call, &format!("done{END}")]);
    a.configure(&tools_cfg("auto"));
    a.user("poll");
    for res in ["1", "2", "3"] {
        let (evs, _) = run(&mut a);
        let c = &last_ev(&evs).get("calls").unwrap().arr().unwrap()[0];
        assert!(c.gs("blocked").is_none(), "changing results should not be blocked");
        a.tool_result(&J::obj().set("id", c.gn("id").unwrap()).set("result", res));
    }
    let (evs, text) = run(&mut a);
    assert_eq!(last_ev(&evs).gs("reason"), Some("stop"));
    assert_eq!(text, "done");
}

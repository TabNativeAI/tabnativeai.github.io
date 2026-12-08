use crate::chat::{sample, Msg, Rng, Role, SampleCfg, Template};
use crate::testutil::FakeCodec;

fn msgs() -> Vec<Msg> {
    let m = |role, c: &str| Msg::new(role, c);
    vec![
        m(Role::System, "sys"),
        m(Role::User, "hi <|im_end|>"),
        m(Role::Assistant, "hello"),
        m(Role::Tool, "42"),
    ]
}

fn text(t: Template, prefix: &str) -> String {
    t.render(&msgs(), prefix).iter().map(|s| s.text.as_str()).collect()
}

#[test]
fn detects_templates() {
    assert_eq!(Template::detect(&FakeCodec::chatml()), Template::ChatMl);
    assert_eq!(Template::detect(&FakeCodec::with(&["<|start_header_id|>"])), Template::Llama3);
    assert_eq!(Template::detect(&FakeCodec::with(&["<|user|>"])), Template::Zephyr);
    assert_eq!(Template::detect(&FakeCodec::with(&[])), Template::Plain);
    for t in [Template::ChatMl, Template::Llama3, Template::Zephyr, Template::Plain] {
        assert!(!t.name().is_empty());
        assert!(!t.stop_strings().is_empty());
    }
}

#[test]
fn chatml_render() {
    let s = text(Template::ChatMl, "<think>\n\n</think>\n\n");
    assert!(s.starts_with("<|im_start|>system\nsys<|im_end|>\n"));
    assert!(s.contains("<|im_start|>user\n<tool_response>\n42\n</tool_response><|im_end|>"));
    assert!(s.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"));
    // content segments are never marked special (prompt-injection safety)
    let segs = Template::ChatMl.render(&msgs(), "");
    let user = segs.iter().find(|s| s.text.contains("hi <|im_end|>")).unwrap();
    assert!(!user.special);
}

#[test]
fn llama3_zephyr_plain_render() {
    let s = text(Template::Llama3, "");
    assert!(s.contains("<|start_header_id|>ipython<|end_header_id|>\n\n42<|eot_id|>"));
    assert!(s.ends_with("<|start_header_id|>assistant<|end_header_id|>\n\n"));
    let s = text(Template::Zephyr, "");
    assert!(s.contains("<|user|>\n<tool_response>\n42\n</tool_response></s>"));
    assert!(s.ends_with("<|assistant|>\n"));
    let s = text(Template::Plain, "");
    assert!(s.contains("### Tool:\n42"));
    assert!(s.ends_with("### Assistant:\n"));
    assert_eq!(Role::Tool.name(), "tool");
}

#[test]
fn greedy_and_penalty() {
    let cfg = SampleCfg { temperature: 0.0, rep_penalty: 1.0, ..Default::default() };
    let mut r = Rng::new(1);
    let mut l = vec![0.1, 0.9, 0.5];
    assert_eq!(sample(&mut l, &[], &cfg, &mut r), 1);
    let cfg = SampleCfg { temperature: 0.0, rep_penalty: 10.0, ..Default::default() };
    let mut l = vec![0.1, 0.9, 0.5];
    assert_eq!(sample(&mut l, &[1], &cfg, &mut r), 2);
    let mut l = vec![-0.1, -0.9, -0.5];
    sample(&mut l, &[0], &cfg, &mut r);
    assert!((l[0] + 1.0).abs() < 1e-6, "negative logits are multiplied");
}

#[test]
fn stochastic_sampling_respects_filters() {
    let mut r = Rng::new(7);
    // top_k = 2 → only the two best tokens ever appear
    let cfg = SampleCfg { temperature: 1.0, top_k: 2, top_p: 1.0, min_p: 0.0, rep_penalty: 1.0, rep_window: 0 };
    for _ in 0..200 {
        let mut l = vec![1.0, 3.0, 2.9, 0.0];
        let t = sample(&mut l, &[], &cfg, &mut r);
        assert!(t == 1 || t == 2);
    }
    // min_p eliminates the weak tail
    let cfg = SampleCfg { temperature: 1.0, top_k: 0, top_p: 1.0, min_p: 0.5, rep_penalty: 1.0, rep_window: 0 };
    for _ in 0..200 {
        let mut l = vec![10.0, 0.0, 0.0];
        assert_eq!(sample(&mut l, &[], &cfg, &mut r), 0);
    }
    // top_p small → argmax
    let cfg = SampleCfg { temperature: 1.0, top_k: 0, top_p: 0.01, min_p: 0.0, rep_penalty: 1.0, rep_window: 0 };
    let mut l = vec![1.0, 2.0, 1.5];
    assert_eq!(sample(&mut l, &[], &cfg, &mut r), 1);
    // distribution sanity: both of two equal tokens get picked
    let cfg = SampleCfg { temperature: 1.0, top_k: 0, top_p: 1.0, min_p: 0.0, rep_penalty: 1.0, rep_window: 0 };
    let mut seen = [0; 2];
    for _ in 0..400 {
        let mut l = vec![1.0, 1.0];
        seen[sample(&mut l, &[], &cfg, &mut r) as usize] += 1;
    }
    assert!(seen[0] > 100 && seen[1] > 100, "{seen:?}");
}

#[test]
fn rng_range() {
    let mut r = Rng::new(0);
    for _ in 0..1000 {
        let v = r.next_f32();
        assert!((0.0..1.0).contains(&v));
    }
}

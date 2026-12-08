use crate::json::{esc, parse, parse_prefix, J};

#[test]
fn roundtrip_values() {
    let src = r#"{"a":1,"b":[true,false,null],"c":"x\"y\\z\n\t\r","d":{"e":-2.5e3},"f":[]}"#;
    let v = parse(src).unwrap();
    assert_eq!(v.gn("a"), Some(1.0));
    assert_eq!(v.get("b").unwrap().arr().unwrap().len(), 3);
    assert_eq!(v.gs("c"), Some("x\"y\\z\n\t\r"));
    assert_eq!(v.get("d").unwrap().gn("e"), Some(-2500.0));
    let again = parse(&v.dump()).unwrap();
    assert_eq!(v, again);
}

#[test]
fn unicode_escapes() {
    let v = parse(r#""\u00e9\ud83d\ude00\b\f\/""#).unwrap();
    assert_eq!(v.str().unwrap(), "é😀\u{8}\u{c}/");
    let mut s = String::new();
    esc("\u{1}", &mut s);
    assert_eq!(s, "\"\\u0001\"");
}

#[test]
fn numbers_dump() {
    assert_eq!(J::Num(3.0).dump(), "3");
    assert_eq!(J::Num(0.5).dump(), "0.5");
    assert_eq!(J::Num(f64::NAN).dump(), "null");
    assert_eq!(J::Num(1e20).dump(), "100000000000000000000");
}

#[test]
fn accessors_and_builders() {
    let v = J::obj().set("s", "x").set("n", 2usize).set("b", true).set("u", 7u32).set("f", 1.5).set("a", vec![J::Null]).set("o", String::from("y"));
    assert_eq!(v.gs("s"), Some("x"));
    assert_eq!(v.gn("n"), Some(2.0));
    assert_eq!(v.gb("b"), Some(true));
    assert_eq!(v.gn("u"), Some(7.0));
    assert_eq!(v.get("missing"), None);
    assert_eq!(J::Str(" 4 ".into()).num(), Some(4.0));
    assert_eq!(J::Null.num(), None);
    assert_eq!(J::Null.str(), None);
    assert_eq!(J::Null.arr(), None);
    assert_eq!(J::Null.boolean(), None);
    assert_eq!(J::Null.get("x"), None);
    assert_eq!(J::Null.set("a", 1usize), J::Null);
    assert_eq!(v.dump(), r#"{"s":"x","n":2,"b":true,"u":7,"f":1.5,"a":[null],"o":"y"}"#);
}

#[test]
fn errors() {
    for bad in ["", "{", "[1,", "{\"a\" 1}", "{\"a\":1,}", "tru", "\"abc", "[1 2]", "{1:2}", "\"\\u12\"", "-", "1 2", "{\"a\":1 \"b\":2}"] {
        assert!(parse(bad).is_err(), "should fail: {bad}");
    }
    let deep = "[".repeat(100) + &"]".repeat(100);
    assert!(parse(&deep).is_err());
}

#[test]
fn prefix_parse() {
    let (v, n) = parse_prefix("  {\"a\":1} trailing").unwrap();
    assert_eq!(v.gn("a"), Some(1.0));
    assert_eq!(n, 9);
}

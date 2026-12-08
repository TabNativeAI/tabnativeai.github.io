use crate::json::J;
use crate::tools::{calc, decode_entities, html_to_text, run_native};

#[test]
fn calculator_ops() {
    let cases: &[(&str, f64)] = &[
        ("1+2-3", 0.0),
        ("7%3", 1.0),
        ("2**3", 8.0),
        ("2^3^2", 512.0),
        ("+5", 5.0),
        ("10/4", 2.5),
        ("1_000*2", 2000.0),
        ("1.5e3", 1500.0),
        ("2e-1", 0.2),
        ("pi", std::f64::consts::PI),
        ("E", std::f64::consts::E),
        ("abs(-2)", 2.0),
        ("floor(2.7)+ceil(2.1)+round(2.5)", 8.0),
        ("pow(2,5)", 32.0),
        ("min(3,1,2)", 1.0),
        ("log(1000)", 3.0),
        ("log2(8)", 3.0),
        ("ln(e)", 1.0),
        ("exp(0)", 1.0),
        ("sin(0)+cos(0)+tan(0)", 1.0),
        ("asin(0)+acos(1)+atan(0)", 0.0),
        ("6×7", 42.0),
        ("8÷2", 4.0),
        ("50%", 0.5),
        ("17.5% of 2340", 409.5),
        ("3 x 4", 12.0),
        ("2 times 5", 10.0),
    ];
    for (e, v) in cases {
        let got = calc(e).unwrap_or_else(|err| panic!("{e}: {err}"));
        assert!((got - v).abs() < 1e-9, "{e} = {got}, want {v}");
    }
}

#[test]
fn calculator_errors() {
    for e in ["", "1+", "(1", "foo", "foo(1)", "sqrt(1", "1/0", "2 $ 3", "1..2", "sqrt(1,2)"] {
        assert!(calc(e).is_err(), "expected error for {e:?}");
    }
}

#[test]
fn native_dispatch() {
    let ok = run_native("calculator", &J::obj().set("expression", "6*7")).unwrap().unwrap();
    assert_eq!(ok, "42");
    let ok = run_native("calculator", &J::obj().set("expr", "1/3")).unwrap().unwrap();
    assert_eq!(ok, "0.3333333333");
    assert!(run_native("calculator", &J::obj().set("expression", "x")).unwrap().is_err());
    let t = run_native("html_to_text", &J::obj().set("html", "<p>a</p>")).unwrap().unwrap();
    assert_eq!(t, "a");
    assert!(run_native("nope", &J::obj()).is_none());
}

#[test]
fn html_conversion_details() {
    let t = html_to_text("<!-- c --><div>A<br>B</div><table><tr><td>1</td><td>2</td></tr></table><noscript>x</noscript><svg><text>s</text></svg>");
    assert!(t.contains("A\nB"));
    assert!(t.contains("| 1 | 2"));
    assert!(!t.contains('x') && !t.contains('s'));
    // unterminated tag/comment are tolerated
    assert_eq!(html_to_text("hi <b"), "hi");
    assert_eq!(html_to_text("a<!-- never closed"), "a");
    assert_eq!(html_to_text("<title>T</title>body"), "Title: T\n\nbody");
}

#[test]
fn entities() {
    assert_eq!(decode_entities("a &amp; b &lt;&gt;&quot;&apos;&nbsp;&mdash;&ndash;&hellip;&copy;"), "a & b <>\"'\u{a0}—–…©".replace('\u{a0}', " "));
    assert_eq!(decode_entities("&#65;&#x42;&#X43;"), "ABC");
    assert_eq!(decode_entities("&unknown; & alone &#xZZ;"), "&unknown; & alone &#xZZ;");
    assert_eq!(decode_entities("plain"), "plain");
}

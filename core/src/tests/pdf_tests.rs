use crate::inflate::{inflate, zlib_decompress};
use crate::pdf::{decode_stream, extract_text, CMap, Dict, Lexer, Obj};

fn unhex(s: &str) -> Vec<u8> {
    (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap()).collect()
}

#[test]
fn inflate_stored_fixed_and_dynamic_blocks() {
    let stored = unhex("011100eeff73746f72656420626c6f636b2064617461");
    assert_eq!(inflate(&stored, 1 << 20).unwrap(), b"stored block data");
    let fixed = unhex("cb48cdc9c957c84022cbf38b725200");
    assert_eq!(inflate(&fixed, 1 << 20).unwrap(), b"hello hello hello world");
    let dynamic = include_bytes!("fixtures/dynamic.zlib");
    let want = include_bytes!("fixtures/dynamic.txt");
    assert_eq!(zlib_decompress(dynamic, 1 << 20).unwrap(), want.to_vec());
}

#[test]
fn inflate_rejects_bad_input_and_bombs() {
    assert!(inflate(&[], 100).is_err());
    assert!(inflate(&[0x07], 100).is_err()); // block type 3
    assert!(inflate(&unhex("011100eeff7374"), 100).is_err()); // truncated stored block
    assert!(inflate(&unhex("0111001100"), 100).is_err()); // length/nlen mismatch
    let dynamic = include_bytes!("fixtures/dynamic.zlib");
    assert!(zlib_decompress(dynamic, 100).unwrap_err().contains("too large"));
    assert!(zlib_decompress(&dynamic[..dynamic.len() / 2], 1 << 20).is_err());
}

#[test]
fn lexer_parses_pdf_objects() {
    let src = br"<< /Type /Page /Kids [1 0 R 2 0 R] /N -3.5 /S (a\(b\)\n\101) /H <48 65 6c6C6f> /B true /Z null /E /A#20B >>";
    let o = Lexer::new(src, 0).obj().unwrap();
    let Obj::Dict(d) = o else { panic!("{o:?}") };
    assert_eq!(d["Type"], Obj::Name("Page".into()));
    assert_eq!(d["Kids"], Obj::Arr(vec![Obj::Ref(1), Obj::Ref(2)]));
    assert_eq!(d["N"], Obj::Num(-3.5));
    assert_eq!(d["S"], Obj::Str(b"a(b)\nA".to_vec()));
    assert_eq!(d["H"], Obj::Str(b"Hello".to_vec()));
    assert_eq!(d["B"], Obj::Bool(true));
    assert_eq!(d["Z"], Obj::Null);
    assert_eq!(d["E"], Obj::Name("A B".into()));
    // nested parens, octal, line continuation, comments
    let mut lx = Lexer::new(b"% comment\n(x(y)z\\\nw\\0533) 12 Tj", 0);
    assert_eq!(lx.obj(), Some(Obj::Str(b"x(y)zw+3".to_vec())));
    assert_eq!(lx.obj(), Some(Obj::Num(12.0)));
    assert_eq!(lx.obj(), Some(Obj::Op("Tj".into())));
    assert_eq!(lx.obj(), None);
}

#[test]
fn stream_filters() {
    let mut d = Dict::new();
    d.insert("Filter".into(), Obj::Name("ASCIIHexDecode".into()));
    assert_eq!(decode_stream(&d, b"48 69>").unwrap(), b"Hi");
    d.insert("Filter".into(), Obj::Name("ASCII85Decode".into()));
    assert_eq!(decode_stream(&d, b"<~87cURD]i,\"Ebo80~>").unwrap(), b"Hello World!");
    assert_eq!(decode_stream(&d, b"z~>").unwrap(), vec![0u8; 4]);
    d.insert("Filter".into(), Obj::Name("DCTDecode".into()));
    assert!(decode_stream(&d, b"").unwrap_err().contains("unsupported filter"));
}

#[test]
fn cmap_bfchar_bfrange_and_codespace() {
    let cm = CMap::parse(b"1 begincodespacerange <00> <7F> <8000> <FFFF> endcodespacerange 2 beginbfchar <41> <0058> <8001> <00E9> endbfchar 1 beginbfrange <8010> <8012> [<0061> <0062> <0063>] endbfrange 1 beginbfrange <30> <32> <0031> endbfrange");
    let font_text = |s: &[u8]| {
        let mut out = String::new();
        let mut i = 0;
        while i < s.len() {
            let n = if s[i] < 0x80 { 1 } else { 2 };
            let code: u32 = s[i..i + n].iter().fold(0, |a, &b| a << 8 | b as u32);
            out.push_str(cm_lookup(&cm, n as u8, code));
            i += n;
        }
        out
    };
    fn cm_lookup(cm: &CMap, n: u8, code: u32) -> &str {
        cm.lookup(n, code).unwrap_or("?")
    }
    assert_eq!(font_text(&[0x41, 0x80, 0x01, 0x80, 0x11, 0x30, 0x32]), "Xéb13");
}

#[test]
fn extracts_text_from_synthetic_pdf() {
    let (text, pages) = extract_text(include_bytes!("fixtures/synthetic.pdf")).unwrap();
    assert_eq!(pages, 2);
    let p1 = text.split("[Page 2]").next().unwrap();
    assert!(p1.contains("Hello World"), "{text}");
    assert!(p1.contains("Kerning gap"), "TJ kerning joins, big gap = space: {text}");
    assert!(p1.contains("AB•"), "Differences + octal escapes: {text}");
    assert!(p1.contains("Hij"), "Type0 font through ToUnicode CMap: {text}");
    assert!(p1.contains("Inside form"), "form XObject text: {text}");
    assert!(p1.contains("Same line\nNext line"), "Tm line detection: {text}");
    assert!(!p1.contains("EI"), "inline image data skipped: {text}");
    assert!(text.contains("[Page 2]\nSecond page"), "page from an object stream, ASCII85+Flate: {text}");
}

#[test]
fn extracts_text_from_real_quartz_pdf() {
    let (text, pages) = extract_text(include_bytes!("fixtures/quartz.pdf")).unwrap();
    assert_eq!(pages, 1);
    for want in ["Quarterly Report", "Revenue grew to $4.2 million in Q3.", "Bluefin", "Lisbon"] {
        assert!(text.contains(want), "missing {want:?} in {text}");
    }
}

#[test]
fn rejects_encrypted_and_non_pdf() {
    assert!(extract_text(include_bytes!("fixtures/encrypted.pdf")).unwrap_err().contains("encrypted"));
    assert!(extract_text(b"hello").unwrap_err().contains("not a PDF"));
    assert!(extract_text(b"%PDF-1.4\n1 0 obj << /Type /Catalog >> endobj").unwrap_err().contains("no pages"));
}

#[test]
fn engine_pdf_text_reports_json() {
    let ok = crate::engine::Engine::pdf_text(include_bytes!("fixtures/synthetic.pdf"));
    assert_eq!(ok.gn("pages"), Some(2.0));
    let bad = crate::engine::Engine::pdf_text(b"nope");
    assert_eq!(bad.gs("ev"), Some("error"));
}

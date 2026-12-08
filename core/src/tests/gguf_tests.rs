use crate::gguf::{type_block, type_name, Gguf, Meta};
use crate::testutil::{GgufBuilder, V};

fn all_types() -> Vec<u8> {
    let mut g = GgufBuilder::new();
    g.kv("u8", V::U8(7))
        .kv("i8", V::I8(-3))
        .kv("u16", V::U16(600))
        .kv("i16", V::I16(-600))
        .kv("u32", V::U32(70000))
        .kv("i32", V::I32(-70000))
        .kv("f32", V::F32(1.5))
        .kv("bool", V::Bool(true))
        .kv("str", V::Str("hello".into()))
        .kv("arr", V::ArrStr(vec!["a".into(), "b".into()]))
        .kv("arrf", V::ArrF32(vec![0.5]))
        .kv("u64", V::U64(1 << 40))
        .kv("i64", V::I64(-5))
        .kv("f64", V::F64(2.25))
        .f32_tensor("t", &[4, 2], &[1.0; 8]);
    g.build()
}

#[test]
fn parses_all_metadata_types() {
    let b = all_types();
    let g = Gguf::parse(&b, b.len() as u64).unwrap();
    assert_eq!(g.get_u("u8"), Some(7));
    assert_eq!(g.meta["i8"].as_f64(), Some(-3.0));
    assert_eq!(g.get_u("i8"), None);
    assert_eq!(g.get_u("u16"), Some(600));
    assert_eq!(g.get_f("i16"), Some(-600.0));
    assert_eq!(g.get_u("u32"), Some(70000));
    assert_eq!(g.get_f("i32"), Some(-70000.0));
    assert_eq!(g.get_f("f32"), Some(1.5));
    assert_eq!(g.get_u("f32"), Some(1));
    assert_eq!(g.get_u("bool"), Some(1));
    assert_eq!(g.get_s("str"), Some("hello"));
    assert_eq!(g.get_s("u8"), None);
    assert_eq!(g.meta["arr"].as_arr().unwrap().len(), 2);
    assert!(g.meta["str"].as_arr().is_none());
    assert_eq!(g.get_u("u64"), Some(1 << 40));
    assert_eq!(g.get_f("i64"), Some(-5.0));
    assert_eq!(g.get_u("i64"), None);
    assert_eq!(g.get_f("f64"), Some(2.25));
    assert!(Meta::Str("x".into()).as_f64().is_none());
    let t = &g.tensors["t"];
    assert_eq!(t.dims, vec![4, 2]);
    assert_eq!(t.nbytes, 32);
    let off = t.offset as usize;
    assert_eq!(&b[off..off + 4], &1.0f32.to_le_bytes());
}

#[test]
fn rejects_bad_files() {
    assert!(Gguf::parse(b"NOPE\x03\0\0\0", 8).err().unwrap().contains("magic"));
    let mut g = GgufBuilder::new();
    g.version = 1;
    let b = g.build();
    assert!(Gguf::parse(&b, b.len() as u64).err().unwrap().contains("version"));
    let b = all_types();
    assert!(Gguf::parse(&b[..40], b.len() as u64).err().unwrap().contains("truncated"));
    // tensor beyond declared file length
    assert!(Gguf::parse(&b, (b.len() - 20) as u64).err().unwrap().contains("out of bounds"));
    // unknown metadata type
    let mut raw = b"GGUF".to_vec();
    raw.extend_from_slice(&3u32.to_le_bytes());
    raw.extend_from_slice(&0u64.to_le_bytes());
    raw.extend_from_slice(&1u64.to_le_bytes());
    raw.extend_from_slice(&1u64.to_le_bytes());
    raw.push(b'k');
    raw.extend_from_slice(&99u32.to_le_bytes());
    assert!(Gguf::parse(&raw, raw.len() as u64).err().unwrap().contains("unknown"));
}

#[test]
fn unsupported_tensor_type_has_zero_size() {
    let mut g = GgufBuilder::new();
    g.tensor("x", &[32], 20, vec![0; 32]); // IQ type, unsupported
    let b = g.build();
    let p = Gguf::parse(&b, b.len() as u64).unwrap();
    assert_eq!(p.tensors["x"].nbytes, 0);
}

#[test]
fn type_table() {
    for (ty, name) in [(0, "F32"), (1, "F16"), (2, "Q4_0"), (3, "Q4_1"), (6, "Q5_0"), (7, "Q5_1"), (8, "Q8_0"), (10, "Q2_K"), (11, "Q3_K"), (12, "Q4_K"), (13, "Q5_K"), (14, "Q6_K"), (30, "BF16")] {
        assert_eq!(type_name(ty), name);
        assert!(type_block(ty).is_some());
    }
    assert_eq!(type_name(99), "unsupported");
    assert!(type_block(99).is_none());
}

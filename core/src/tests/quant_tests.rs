use crate::quant::{dequant_row, dot_rows, f16_to_f32, f32_to_f16, kernel_error, synth_row, vec_dot, QAct, XorShift, ALL_TYPES};

pub fn random_row(ty: u32, n: usize, rng: &mut XorShift) -> Vec<u8> {
    synth_row(ty, n, rng)
}

#[test]
fn f16_conversion() {
    assert_eq!(f16_to_f32(0x0000), 0.0);
    assert_eq!(f16_to_f32(0x8000), -0.0);
    assert_eq!(f16_to_f32(0x3c00), 1.0);
    assert_eq!(f16_to_f32(0xc000), -2.0);
    assert_eq!(f16_to_f32(0x7c00), f32::INFINITY);
    assert!(f16_to_f32(0x7e00).is_nan());
    assert!((f16_to_f32(0x0001) - 5.960_464_5e-8).abs() < 1e-12); // smallest subnormal
    assert!((f16_to_f32(0x03ff) - 6.097_555e-5).abs() < 1e-9);
}

#[test]
fn activation_quantization() {
    let x: Vec<f32> = (0..64).map(|i| (i as f32 - 32.0) / 10.0).collect();
    let mut a = QAct::default();
    a.quantize(&x);
    assert_eq!(a.d.len(), 2);
    for i in 0..64 {
        let deq = a.q[i] as f32 * a.d[i / 32];
        assert!((deq - x[i]).abs() <= a.d[i / 32] * 0.51);
    }
    assert_eq!(a.s[0] + a.s[1], a.q[..32].iter().map(|&v| v as i32).sum::<i32>());
    assert_eq!(a.s[1], a.q[16..32].iter().map(|&v| v as i32).sum::<i32>());
    // all-zero block
    a.quantize(&[0.0; 32]);
    assert_eq!(a.d[0], 0.0);
    assert!(a.q.iter().all(|&v| v == 0));
}

fn check_type(ty: u32) {
    let mut rng = XorShift(0x1234 + ty as u64);
    let row = synth_row(ty, 512, &mut rng);
    let mut deq = vec![0f32; 512];
    dequant_row(ty, &row, &mut deq);
    assert!(deq.iter().all(|v| v.is_finite()), "type {ty} produced non-finite");
    assert!(deq.iter().any(|v| *v != 0.0), "type {ty} dequantized to zeros");
    let err = kernel_error(ty, 0x1234 + ty as u64);
    assert!(err < 0.02, "type {ty}: relative error {err}");
}

#[test]
fn all_types_listed() {
    for ty in ALL_TYPES {
        check_type(ty);
    }
}

#[test]
fn f16_roundtrip() {
    for v in [0.5f32, -2.0, 1.0, 0.0078125, 3.0e-9, 1.0e6] {
        let back = f16_to_f32(f32_to_f16(v));
        if v.abs() < 6e-5 {
            assert_eq!(back, 0.0);
        } else if v.abs() > 65504.0 {
            assert!(back.is_infinite());
        } else {
            assert!((back - v).abs() / v.abs() < 1e-3);
        }
    }
}

#[test]
fn q8_0() {
    check_type(8)
}
#[test]
fn q4_0() {
    check_type(2)
}
#[test]
fn q4_1() {
    check_type(3)
}
#[test]
fn q5_0() {
    check_type(6)
}
#[test]
fn q5_1() {
    check_type(7)
}
#[test]
fn q2_k() {
    check_type(10)
}
#[test]
fn q3_k() {
    check_type(11)
}
#[test]
fn q4_k() {
    check_type(12)
}
#[test]
fn q5_k() {
    check_type(13)
}
#[test]
fn q6_k() {
    check_type(14)
}
#[test]
fn f32_f16_bf16() {
    check_type(0);
    check_type(1);
    check_type(30);
}

#[test]
fn known_values_q8_0() {
    // one block: d = 0.5, q = 0..31 -> values 0,0.5,1,...
    let mut b = f32_to_f16(0.5).to_le_bytes().to_vec();
    b.extend((0..32).map(|i| i as u8));
    let mut out = vec![0f32; 32];
    dequant_row(8, &b, &mut out);
    assert_eq!(out[3], 1.5);
    assert_eq!(out[31], 15.5);
}

#[test]
fn known_values_q4_0() {
    // d = 1, nibble 8 => 0, low nibble 9 => 1 (first half), high nibble 7 => -1 (second half)
    let mut b = f32_to_f16(1.0).to_le_bytes().to_vec();
    b.extend(std::iter::repeat(0x79).take(16));
    let mut out = vec![0f32; 32];
    dequant_row(2, &b, &mut out);
    assert_eq!(out[0], 1.0);
    assert_eq!(out[16], -1.0);
}

#[test]
fn unsupported_type_is_zero() {
    let mut out = vec![1f32; 32];
    dequant_row(99, &[0; 64], &mut out);
    assert!(out.iter().all(|v| *v == 0.0));
    let mut a = QAct::default();
    a.quantize(&[1.0; 32]);
    assert_eq!(vec_dot(99, &[0; 64], &a), 0.0);
}

#[test]
fn batched_dot_matches_single() {
    let mut rng = XorShift(5);
    for ty in ALL_TYPES {
        let row = synth_row(ty, 512, &mut rng);
        let acts: Vec<QAct> = (0..5)
            .map(|_| {
                let x: Vec<f32> = (0..512).map(|_| rng.f()).collect();
                let mut a = QAct::default();
                a.quantize(&x);
                a
            })
            .collect();
        let mut out = vec![0f32; 5];
        dot_rows(ty, &row, &acts, &mut out);
        for (b, a) in acts.iter().enumerate() {
            assert!((out[b] - vec_dot(ty, &row, a)).abs() < 1e-4, "type {ty}");
        }
    }
}

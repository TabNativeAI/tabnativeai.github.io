//! Quantized weight formats (ggml compatible) and int8 dot-product kernels.
//!
//! Activations are quantized to blocks of 32 int8 values with one f32 scale per block
//! (like ggml's Q8_0). Every supported weight format is dotted against that in the
//! integer domain; the hot inner loop uses WASM SIMD128 when compiled for it.

#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1f) as u32;
    let mant = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            // subnormal
            let mut e = 127 - 15 + 1;
            let mut m = mant;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | ((e as u32) << 23) | ((m & 0x3ff) << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (mant << 13)
    } else {
        sign | ((exp + 127 - 15) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

/// 64K-entry f16→f32 table (256 KB), built on first use: scale decoding is on the hot path.
pub fn f16_table() -> &'static [f32] {
    static T: std::sync::OnceLock<Box<[f32]>> = std::sync::OnceLock::new();
    T.get_or_init(|| (0..=u16::MAX).map(f16_to_f32).collect())
}

#[test]
fn f16_table_matches() {
    let t = f16_table();
    for h in [0u16, 1, 0x3c00, 0xc000, 0x7bff, 0x8001] {
        assert_eq!(t[h as usize].to_bits(), f16_to_f32(h).to_bits());
    }
}

#[inline(always)]
fn rd16(b: &[u8], o: usize) -> f32 {
    let t = f16_table();
    t[u16::from_le_bytes([b[o], b[o + 1]]) as usize]
}

/// Activation vector quantized into 32-element int8 blocks.
#[derive(Default, Clone)]
pub struct QAct {
    pub d: Vec<f32>,
    pub q: Vec<i8>,
    pub s: Vec<i32>, // per-16-element sums of q (for formats with mins/offsets), 2 per block
    pub f: Vec<f32>, // original floats (for F32/F16 weights)
}

impl QAct {
    pub fn quantize(&mut self, x: &[f32]) {
        let n = x.len();
        let nb = n / 32;
        self.d.resize(nb, 0.0);
        self.q.resize(n, 0);
        self.s.resize(nb * 2, 0);
        self.f.clear();
        self.f.extend_from_slice(x);
        for b in 0..nb {
            let xs = &x[b * 32..b * 32 + 32];
            let mut amax = 0f32;
            for &v in xs {
                amax = amax.max(v.abs());
            }
            let d = amax / 127.0;
            let id = if d > 0.0 { 1.0 / d } else { 0.0 };
            self.d[b] = d;
            let mut s = [0i32; 2];
            let qs = &mut self.q[b * 32..b * 32 + 32];
            for i in 0..32 {
                let v = (xs[i] * id).round() as i32;
                qs[i] = v as i8;
                s[i / 16] += v;
            }
            self.s[2 * b] = s[0];
            self.s[2 * b + 1] = s[1];
        }
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn dot16(a: &[i8], b: &[i8]) -> i32 {
    use core::arch::wasm32::*;
    debug_assert!(a.len() >= 16 && b.len() >= 16);
    unsafe {
        let a0 = v128_load(a.as_ptr() as *const v128);
        let b0 = v128_load(b.as_ptr() as *const v128);
        let p0 = i32x4_dot_i16x8(i16x8_extend_low_i8x16(a0), i16x8_extend_low_i8x16(b0));
        let p1 = i32x4_dot_i16x8(i16x8_extend_high_i8x16(a0), i16x8_extend_high_i8x16(b0));
        let s = i32x4_add(p0, p1);
        i32x4_extract_lane::<0>(s)
            + i32x4_extract_lane::<1>(s)
            + i32x4_extract_lane::<2>(s)
            + i32x4_extract_lane::<3>(s)
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn dot32(a: &[i8], b: &[i8]) -> i32 {
    use core::arch::wasm32::*;
    debug_assert!(a.len() >= 32 && b.len() >= 32);
    unsafe {
        let a0 = v128_load(a.as_ptr() as *const v128);
        let b0 = v128_load(b.as_ptr() as *const v128);
        let a1 = v128_load(a.as_ptr().add(16) as *const v128);
        let b1 = v128_load(b.as_ptr().add(16) as *const v128);
        let p0 = i32x4_dot_i16x8(i16x8_extend_low_i8x16(a0), i16x8_extend_low_i8x16(b0));
        let p1 = i32x4_dot_i16x8(i16x8_extend_high_i8x16(a0), i16x8_extend_high_i8x16(b0));
        let p2 = i32x4_dot_i16x8(i16x8_extend_low_i8x16(a1), i16x8_extend_low_i8x16(b1));
        let p3 = i32x4_dot_i16x8(i16x8_extend_high_i8x16(a1), i16x8_extend_high_i8x16(b1));
        let s = i32x4_add(i32x4_add(p0, p1), i32x4_add(p2, p3));
        i32x4_extract_lane::<0>(s)
            + i32x4_extract_lane::<1>(s)
            + i32x4_extract_lane::<2>(s)
            + i32x4_extract_lane::<3>(s)
    }
}

#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
#[inline(always)]
fn dot16(a: &[i8], b: &[i8]) -> i32 {
    let mut s = 0i32;
    for i in 0..16 {
        s += a[i] as i32 * b[i] as i32;
    }
    s
}

#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
#[inline(always)]
fn dot32(a: &[i8], b: &[i8]) -> i32 {
    let mut s = 0i32;
    for i in 0..32 {
        s += a[i] as i32 * b[i] as i32;
    }
    s
}

#[inline(always)]
fn scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

fn q3k_scales(s: &[u8]) -> [i8; 16] {
    let mut aux = [0u32; 4];
    for i in 0..3 {
        aux[i] = u32::from_le_bytes([s[4 * i], s[4 * i + 1], s[4 * i + 2], s[4 * i + 3]]);
    }
    let (k1, k2) = (0x0303_0303u32, 0x0f0f_0f0fu32);
    let tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & k2) | (((tmp >> 4) & k1) << 4);
    aux[3] = ((aux[1] >> 4) & k2) | (((tmp >> 6) & k1) << 4);
    aux[0] = (aux[0] & k2) | ((tmp & k1) << 4);
    aux[1] = (aux[1] & k2) | (((tmp >> 2) & k1) << 4);
    let mut out = [0i8; 16];
    for i in 0..4 {
        let b = aux[i].to_le_bytes();
        for j in 0..4 {
            out[i * 4 + j] = b[j] as i8 - 32;
        }
    }
    out
}

/// Split 32 packed bytes into low nibbles -> lo[0..32] and high nibbles -> hi[0..32].
#[inline(always)]
fn nibbles32(q: &[u8], lo: &mut [i8], hi: &mut [i8]) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    unsafe {
        use core::arch::wasm32::*;
        let m = u8x16_splat(0x0F);
        for k in 0..2 {
            let v = v128_load(q.as_ptr().add(16 * k) as *const v128);
            v128_store(lo.as_mut_ptr().add(16 * k) as *mut v128, v128_and(v, m));
            v128_store(hi.as_mut_ptr().add(16 * k) as *mut v128, u8x16_shr(v, 4));
        }
        return;
    }
    #[allow(unreachable_code)]
    {
        let (q, lo, hi) = (&q[..32], &mut lo[..32], &mut hi[..32]);
        for l in 0..32 {
            lo[l] = (q[l] & 0xF) as i8;
            hi[l] = (q[l] >> 4) as i8;
        }
    }
}

/// y[l] += 16 where bit `bit` of qh[l] is set (32 lanes).
#[inline(always)]
fn add_high_bit32(qh: &[u8], bit: u32, y: &mut [i8]) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    unsafe {
        use core::arch::wasm32::*;
        let one = u8x16_splat(1);
        for k in 0..2 {
            let h = v128_load(qh.as_ptr().add(16 * k) as *const v128);
            let b = i8x16_shl(v128_and(u8x16_shr(h, bit), one), 4);
            let p = y.as_mut_ptr().add(16 * k) as *mut v128;
            v128_store(p, i8x16_add(v128_load(p), b));
        }
        return;
    }
    #[allow(unreachable_code)]
    {
        let (qh, y) = (&qh[..32], &mut y[..32]);
        for l in 0..32 {
            y[l] += (((qh[l] >> bit) & 1) << 4) as i8;
        }
    }
}

/// Add a constant to 32 lanes.
#[inline(always)]
fn add_const32(y: &mut [i8], c: i8) {
    let y = &mut y[..32];
    for v in y.iter_mut() {
        *v = v.wrapping_add(c);
    }
}

/// One weight (super)block unpacked to int8 values with per-16-element scale and min:
/// value[i] = sc[i/16] * t[i] - mn[i/16].
pub struct Unpacked {
    pub t: [i8; 256],
    pub sc: [f32; 16],
    pub mn: [f32; 16],
    pub n: usize, // 32 or 256 elements
    pub has_min: bool,
}

impl Unpacked {
    fn new() -> Unpacked {
        Unpacked { t: [0; 256], sc: [0.0; 16], mn: [0.0; 16], n: 32, has_min: false }
    }
}

/// Elements per unpack unit for a quantized type (None for float types).
fn unit(ty: u32) -> Option<(usize, usize)> {
    match ty {
        2 => Some((32, 18)),
        3 => Some((32, 20)),
        6 => Some((32, 22)),
        7 => Some((32, 24)),
        8 => Some((32, 34)),
        10 => Some((256, 84)),
        11 => Some((256, 110)),
        12 => Some((256, 144)),
        13 => Some((256, 176)),
        14 => Some((256, 210)),
        _ => None,
    }
}

/// Unpack one block of format `ty` into `u`.
pub fn unpack(ty: u32, blk: &[u8], u: &mut Unpacked) {
    let t = &mut u.t;
    match ty {
        8 => {
            let d = rd16(blk, 0);
            for i in 0..32 {
                t[i] = blk[2 + i] as i8;
            }
            u.sc[0] = d;
            u.sc[1] = d;
            u.has_min = false;
        }
        2 | 3 => {
            let qo = if ty == 2 { 2 } else { 4 };
            let q = &blk[qo..qo + 16];
            let (lo, hi) = t.split_at_mut(16);
            for l in 0..16 {
                lo[l] = (q[l] & 0xF) as i8;
                hi[l] = (q[l] >> 4) as i8;
            }
            if ty == 2 {
                add_const32(t, -8);
            }
            let d = rd16(blk, 0);
            u.sc[0] = d;
            u.sc[1] = d;
            u.has_min = ty == 3;
            if ty == 3 {
                let m = -rd16(blk, 2);
                u.mn[0] = m;
                u.mn[1] = m;
            }
        }
        6 | 7 => {
            let ho = if ty == 6 { 2 } else { 4 };
            let off = if ty == 6 { 16 } else { 0 };
            let qh = u32::from_le_bytes([blk[ho], blk[ho + 1], blk[ho + 2], blk[ho + 3]]);
            let qs = &blk[ho + 4..ho + 20];
            for j in 0..16 {
                let h0 = (((qh >> j) << 4) & 0x10) as u8;
                let h1 = ((qh >> (j + 12)) & 0x10) as u8;
                t[j] = ((qs[j] & 0xF) | h0) as i8 - off;
                t[j + 16] = ((qs[j] >> 4) | h1) as i8 - off;
            }
            let d = rd16(blk, 0);
            u.sc[0] = d;
            u.sc[1] = d;
            u.has_min = ty == 7;
            if ty == 7 {
                let m = -rd16(blk, 2);
                u.mn[0] = m;
                u.mn[1] = m;
            }
        }
        12 | 13 => {
            let d = rd16(blk, 0);
            let dmin = rd16(blk, 2);
            let sc = &blk[4..16];
            let (qh, qs) = if ty == 12 { (&blk[0..0], &blk[16..144]) } else { (&blk[16..48], &blk[48..176]) };
            for jj in 0..4 {
                let (lo, hi) = t[jj * 64..jj * 64 + 64].split_at_mut(32);
                nibbles32(&qs[jj * 32..jj * 32 + 32], lo, hi);
                if ty == 13 {
                    add_high_bit32(qh, 2 * jj as u32, lo);
                    add_high_bit32(qh, 2 * jj as u32 + 1, hi);
                }
            }
            for j in 0..8 {
                let (s, m) = scale_min_k4(j, sc);
                let (fs, fm) = (d * s as f32, dmin * m as f32);
                u.sc[2 * j] = fs;
                u.sc[2 * j + 1] = fs;
                u.mn[2 * j] = fm;
                u.mn[2 * j + 1] = fm;
            }
            u.has_min = true;
        }
        14 => {
            let d = rd16(blk, 208);
            for n in 0..2 {
                let ql = &blk[n * 64..n * 64 + 64];
                let qh = &blk[128 + n * 32..128 + n * 32 + 32];
                let y = &mut t[n * 128..n * 128 + 128];
                q6k_half(ql, qh, y);
            }
            for g in 0..16 {
                u.sc[g] = d * blk[192 + g] as i8 as f32;
            }
            u.has_min = false;
        }
        11 => {
            let hm = &blk[0..32];
            let qs = &blk[32..96];
            let scales = q3k_scales(&blk[96..108]);
            let d = rd16(blk, 108);
            let mut m = 1u8;
            let mut e = 0;
            for n in 0..2 {
                let q = &qs[n * 32..];
                for j in 0..4 {
                    let sh = 2 * j;
                    for l in 0..32 {
                        t[e + l] = ((q[l] >> sh) & 3) as i8 - if hm[l] & m != 0 { 0 } else { 4 };
                    }
                    e += 32;
                    m <<= 1;
                }
            }
            for g in 0..16 {
                u.sc[g] = d * scales[g] as f32;
            }
            u.has_min = false;
        }
        10 => {
            let scales = &blk[0..16];
            let qs = &blk[16..80];
            let d = rd16(blk, 80);
            let dmin = rd16(blk, 82);
            let mut e = 0;
            for n in 0..2 {
                let q = &qs[n * 32..];
                for j in 0..4 {
                    let sh = 2 * j;
                    for l in 0..32 {
                        t[e + l] = ((q[l] >> sh) & 3) as i8;
                    }
                    e += 32;
                }
            }
            for g in 0..16 {
                u.sc[g] = d * (scales[g] & 0xF) as f32;
                u.mn[g] = dmin * (scales[g] >> 4) as f32;
            }
            u.has_min = true;
        }
        _ => {}
    }
    u.n = if unit(ty).map_or(32, |(n, _)| n) == 256 { 256 } else { 32 };
}

/// Unpack one 128-element half of a Q6_K superblock.
#[inline(always)]
fn q6k_half(ql: &[u8], qh: &[u8], y: &mut [i8]) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    unsafe {
        use core::arch::wasm32::*;
        let (m4, m3, c32) = (u8x16_splat(0x0F), u8x16_splat(3), i8x16_splat(32));
        for k in 0..2 {
            let l0 = v128_load(ql.as_ptr().add(16 * k) as *const v128);
            let l1 = v128_load(ql.as_ptr().add(32 + 16 * k) as *const v128);
            let h = v128_load(qh.as_ptr().add(16 * k) as *const v128);
            let hb = |s: u32| i8x16_shl(v128_and(u8x16_shr(h, s), m3), 4);
            let mut st = |o: usize, v: v128| v128_store(y.as_mut_ptr().add(o + 16 * k) as *mut v128, i8x16_sub(v, c32));
            st(0, v128_or(v128_and(l0, m4), hb(0)));
            st(32, v128_or(v128_and(l1, m4), hb(2)));
            st(64, v128_or(u8x16_shr(l0, 4), hb(4)));
            st(96, v128_or(u8x16_shr(l1, 4), hb(6)));
        }
        return;
    }
    #[allow(unreachable_code)]
    {
        let (ql, qh, y) = (&ql[..64], &qh[..32], &mut y[..128]);
        for l in 0..32 {
            y[l] = ((ql[l] & 0xF) | ((qh[l] & 3) << 4)) as i8 - 32;
            y[l + 32] = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) as i8 - 32;
            y[l + 64] = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i8 - 32;
            y[l + 96] = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i8 - 32;
        }
    }
}

/// Dot of an unpacked block with activation blocks starting at activation block `ab0`.
#[inline(always)]
fn dot_unpacked(u: &Unpacked, a: &QAct, ab0: usize) -> f32 {
    let mut acc = 0f32;
    for j in 0..u.n / 32 {
        let ab = ab0 + j;
        let aq = &a.q[ab * 32..ab * 32 + 32];
        let (s0, s1) = (u.sc[2 * j], u.sc[2 * j + 1]);
        let mut v = if s0 == s1 {
            s0 * dot32(&u.t[32 * j..], aq) as f32
        } else {
            s0 * dot16(&u.t[32 * j..], aq) as f32 + s1 * dot16(&u.t[32 * j + 16..], &aq[16..]) as f32
        };
        if u.has_min {
            v -= u.mn[2 * j] * a.s[2 * ab] as f32 + u.mn[2 * j + 1] * a.s[2 * ab + 1] as f32;
        }
        acc += a.d[ab] * v;
    }
    acc
}

fn float_dot(ty: u32, w: &[u8], a: &QAct) -> f32 {
    let mut s = 0f32;
    match ty {
        0 => {
            for (i, x) in a.f.iter().enumerate() {
                let o = i * 4;
                s += f32::from_le_bytes([w[o], w[o + 1], w[o + 2], w[o + 3]]) * x;
            }
        }
        1 => {
            for (i, x) in a.f.iter().enumerate() {
                s += rd16(w, i * 2) * x;
            }
        }
        30 => {
            for (i, x) in a.f.iter().enumerate() {
                s += f32::from_bits((u16::from_le_bytes([w[i * 2], w[i * 2 + 1]]) as u32) << 16) * x;
            }
        }
        _ => {}
    }
    s
}

/// Dot product of one weight row (raw bytes, format `ty`) with a quantized activation.
pub fn vec_dot(ty: u32, w: &[u8], a: &QAct) -> f32 {
    let mut o = [0f32];
    dot_rows(ty, w, std::slice::from_ref(a), &mut o);
    o[0]
}

/// out[b] = row · acts[b] for every activation. Each weight block is unpacked once and
/// reused across the whole batch (this is what makes batched prefill fast).
pub fn dot_rows(ty: u32, row: &[u8], acts: &[QAct], out: &mut [f32]) {
    let (n, bb) = match unit(ty) {
        Some(x) => x,
        None => {
            for (b, a) in acts.iter().enumerate() {
                out[b] = float_dot(ty, row, a);
            }
            return;
        }
    };
    for o in out.iter_mut() {
        *o = 0.0;
    }
    if ty == 8 {
        // Q8_0 is already int8: dot straight from the (L1-resident) weight bytes, keeping the
        // accumulator in a register.
        let nb = row.len() / 34;
        if acts.len() > 1 {
            // batch: decode each block's scale once, reuse across activations
            for blk in 0..nb {
                let b = &row[blk * 34..blk * 34 + 34];
                let d = rd16(b, 0);
                let qw: &[i8] = unsafe { core::slice::from_raw_parts(b.as_ptr().add(2) as *const i8, 32) };
                for (k, a) in acts.iter().enumerate() {
                    out[k] += d * a.d[blk] * dot32(qw, &a.q[blk * 32..blk * 32 + 32]) as f32;
                }
            }
            return;
        }
        for (k, a) in acts.iter().enumerate() {
            let mut acc = 0f32;
            for blk in 0..nb {
                let b = &row[blk * 34..blk * 34 + 34];
                let qw: &[i8] = unsafe { core::slice::from_raw_parts(b.as_ptr().add(2) as *const i8, 32) };
                acc += rd16(b, 0) * a.d[blk] * dot32(qw, &a.q[blk * 32..blk * 32 + 32]) as f32;
            }
            out[k] = acc;
        }
        return;
    }
    let mut u = Unpacked::new();
    for blk in 0..row.len() / bb {
        unpack(ty, &row[blk * bb..blk * bb + bb], &mut u);
        let ab0 = blk * n / 32;
        for (b, a) in acts.iter().enumerate() {
            out[b] += dot_unpacked(&u, a, ab0);
        }
    }
}

/// Dequantize one row of `n` elements into `out`.
pub fn dequant_row(ty: u32, w: &[u8], out: &mut [f32]) {
    let n = out.len();
    match ty {
        0 => {
            for i in 0..n {
                out[i] = f32::from_le_bytes([w[i * 4], w[i * 4 + 1], w[i * 4 + 2], w[i * 4 + 3]]);
            }
        }
        1 => {
            for i in 0..n {
                out[i] = rd16(w, i * 2);
            }
        }
        30 => {
            for i in 0..n {
                out[i] = f32::from_bits((u16::from_le_bytes([w[i * 2], w[i * 2 + 1]]) as u32) << 16);
            }
        }
        _ => {
            dequant_blocks(ty, w, out);
        }
    }
}

fn dequant_blocks(ty: u32, w: &[u8], out: &mut [f32]) {
    let n = out.len();
    match ty {
        8 => {
            for b in 0..n / 32 {
                let blk = &w[b * 34..];
                let d = rd16(blk, 0);
                for i in 0..32 {
                    out[b * 32 + i] = d * blk[2 + i] as i8 as f32;
                }
            }
        }
        2 | 3 => {
            let bs = if ty == 2 { 18 } else { 20 };
            let qo = if ty == 2 { 2 } else { 4 };
            for b in 0..n / 32 {
                let blk = &w[b * bs..];
                let d = rd16(blk, 0);
                let m = if ty == 3 { rd16(blk, 2) } else { 0.0 };
                let off = if ty == 2 { 8.0 } else { 0.0 };
                for l in 0..16 {
                    out[b * 32 + l] = ((blk[qo + l] & 0xF) as f32 - off) * d + m;
                    out[b * 32 + l + 16] = ((blk[qo + l] >> 4) as f32 - off) * d + m;
                }
            }
        }
        6 | 7 => {
            let bs = if ty == 6 { 22 } else { 24 };
            let ho = if ty == 6 { 2 } else { 4 };
            for b in 0..n / 32 {
                let blk = &w[b * bs..];
                let d = rd16(blk, 0);
                let m = if ty == 7 { rd16(blk, 2) } else { 0.0 };
                let off = if ty == 6 { 16.0 } else { 0.0 };
                let qh = u32::from_le_bytes([blk[ho], blk[ho + 1], blk[ho + 2], blk[ho + 3]]);
                for j in 0..16 {
                    let h0 = (((qh >> j) << 4) & 0x10) as u8;
                    let h1 = ((qh >> (j + 12)) & 0x10) as u8;
                    out[b * 32 + j] = (((blk[ho + 4 + j] & 0xF) | h0) as f32 - off) * d + m;
                    out[b * 32 + j + 16] = (((blk[ho + 4 + j] >> 4) | h1) as f32 - off) * d + m;
                }
            }
        }
        12 | 13 => {
            // Q4_K / Q5_K
            let bb = if ty == 12 { 144 } else { 176 };
            for sb in 0..n / 256 {
                let blk = &w[sb * bb..sb * bb + bb];
                let d = rd16(blk, 0);
                let dmin = rd16(blk, 2);
                let sc = &blk[4..16];
                let (qh, qs) = if ty == 12 { (&blk[0..0], &blk[16..144]) } else { (&blk[16..48], &blk[48..176]) };
                let y = &mut out[sb * 256..sb * 256 + 256];
                let mut is = 0;
                let (mut u1, mut u2) = (1u8, 2u8);
                for j in (0..256).step_by(64) {
                    let q = &qs[j / 2..j / 2 + 32];
                    let (s1, m1) = scale_min_k4(is, sc);
                    let (s2, m2) = scale_min_k4(is + 1, sc);
                    let (d1, mm1) = (d * s1 as f32, dmin * m1 as f32);
                    let (d2, mm2) = (d * s2 as f32, dmin * m2 as f32);
                    for l in 0..32 {
                        let h1 = if ty == 13 && qh[l] & u1 != 0 { 16.0 } else { 0.0 };
                        let h2 = if ty == 13 && qh[l] & u2 != 0 { 16.0 } else { 0.0 };
                        y[j + l] = d1 * ((q[l] & 0xF) as f32 + h1) - mm1;
                        y[j + 32 + l] = d2 * ((q[l] >> 4) as f32 + h2) - mm2;
                    }
                    is += 2;
                    u1 <<= 2;
                    u2 <<= 2;
                }
            }
        }
        14 => {
            // Q6_K
            for sb in 0..n / 256 {
                let blk = &w[sb * 210..sb * 210 + 210];
                let d = rd16(blk, 208);
                let y = &mut out[sb * 256..sb * 256 + 256];
                for half in 0..2 {
                    let ql = &blk[half * 64..];
                    let qh = &blk[128 + half * 32..];
                    let sc = &blk[192 + half * 8..];
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = ((ql[l] & 0xF) | ((qh[l] & 3) << 4)) as i32 - 32;
                        let q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
                        let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32;
                        let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;
                        let o = half * 128;
                        y[o + l] = d * (sc[is] as i8 as f32) * q1 as f32;
                        y[o + l + 32] = d * (sc[is + 2] as i8 as f32) * q2 as f32;
                        y[o + l + 64] = d * (sc[is + 4] as i8 as f32) * q3 as f32;
                        y[o + l + 96] = d * (sc[is + 6] as i8 as f32) * q4 as f32;
                    }
                }
            }
        }
        11 => {
            // Q3_K
            for sb in 0..n / 256 {
                let blk = &w[sb * 110..sb * 110 + 110];
                let hm = &blk[0..32];
                let scales = q3k_scales(&blk[96..108]);
                let d = rd16(blk, 108);
                let y = &mut out[sb * 256..sb * 256 + 256];
                let (mut is, mut m, mut k) = (0, 1u8, 0);
                for half in 0..2 {
                    let q = &blk[32 + half * 32..];
                    for j in 0..4 {
                        let sh = 2 * j;
                        for g in 0..2 {
                            let dl = d * scales[is] as f32;
                            is += 1;
                            for l in 0..16 {
                                let idx = l + 16 * g;
                                let v = ((q[idx] >> sh) & 3) as i32 - if hm[idx] & m != 0 { 0 } else { 4 };
                                y[k] = dl * v as f32;
                                k += 1;
                            }
                        }
                        m <<= 1;
                    }
                }
            }
        }
        10 => {
            // Q2_K
            for sb in 0..n / 256 {
                let blk = &w[sb * 84..sb * 84 + 84];
                let d = rd16(blk, 80);
                let dmin = rd16(blk, 82);
                let y = &mut out[sb * 256..sb * 256 + 256];
                let (mut is, mut k) = (0, 0);
                for half in 0..2 {
                    let q = &blk[16 + half * 32..];
                    for j in 0..4 {
                        let sh = 2 * j;
                        for g in 0..2 {
                            let sc = blk[is];
                            is += 1;
                            let (dl, ml) = (d * (sc & 0xF) as f32, dmin * (sc >> 4) as f32);
                            for l in 0..16 {
                                y[k] = dl * ((q[l + 16 * g] >> sh) & 3) as f32 - ml;
                                k += 1;
                            }
                        }
                    }
                }
            }
        }
        _ => out.iter_mut().for_each(|v| *v = 0.0),
    }
}

/// f32 → f16 bits, round to nearest even, with subnormals, overflow to ±inf and NaN kept.
pub fn f32_to_f16(v: f32) -> u16 {
    let b = v.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let a = b & 0x7fff_ffff;
    if a >= 0x4780_0000 {
        // |v| >= 65536 (or inf/NaN)
        return sign | if a > 0x7f80_0000 { 0x7e00 } else { 0x7c00 };
    }
    if a < 0x3880_0000 {
        // below the smallest normal f16 (2^-14): subnormal, in units of 2^-24
        return sign | (f32::from_bits(a) * 16_777_216.0).round_ties_even() as u16;
    }
    // rebias the exponent (-112 << 23) and round the 13 dropped bits to nearest even
    sign | ((a.wrapping_add(0xc800_0fff).wrapping_add((a >> 13) & 1)) >> 13) as u16
}

/// Tiny deterministic PRNG for synthetic data.
pub struct XorShift(pub u64);
impl XorShift {
    pub fn u32(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 16) as u32
    }
    /// Uniform in [-1, 1).
    pub fn f(&mut self) -> f32 {
        (self.u32() % 100_000) as f32 / 50_000.0 - 1.0
    }
}

/// Random but well-formed row of `n` elements in format `ty` (random payload, sane scales).
pub fn synth_row(ty: u32, n: usize, rng: &mut XorShift) -> Vec<u8> {
    let (be, bb) = crate::gguf::type_block(ty).unwrap_or((1, 4));
    let mut out = Vec::with_capacity(n / be * bb);
    for _ in 0..n / be {
        let mut b: Vec<u8> = (0..bb).map(|_| rng.u32() as u8).collect();
        let mut put = |o: usize, v: f32| {
            let h = f32_to_f16(v).to_le_bytes();
            b[o] = h[0];
            b[o + 1] = h[1];
        };
        match ty {
            0 => {
                let v = rng.f().to_le_bytes();
                b.copy_from_slice(&v)
            }
            1 => {
                let v = rng.f();
                put(0, v)
            }
            30 => {
                let v = (rng.f().to_bits() >> 16) as u16;
                b[0] = v as u8;
                b[1] = (v >> 8) as u8;
            }
            2 | 6 | 8 => {
                let v = 0.01 + rng.f().abs() * 0.05;
                put(0, v)
            }
            3 | 7 => {
                let (d, m) = (0.01 + rng.f().abs() * 0.05, rng.f() * 0.1);
                put(0, d);
                put(2, m)
            }
            10 => {
                put(80, 0.02);
                put(82, 0.01)
            }
            11 => put(108, 0.01),
            12 | 13 => {
                put(0, 0.01);
                put(2, 0.005)
            }
            14 => put(208, 0.003),
            _ => {}
        }
        out.extend_from_slice(&b);
    }
    out
}

pub const ALL_TYPES: [u32; 13] = [0, 1, 2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 30];

/// Relative error of the int8 `vec_dot` kernel vs. float dequantization for format `ty`.
pub fn kernel_error(ty: u32, seed: u64) -> f32 {
    let n = 512;
    let mut rng = XorShift(seed);
    let row = synth_row(ty, n, &mut rng);
    let mut deq = vec![0f32; n];
    dequant_row(ty, &row, &mut deq);
    let x: Vec<f32> = (0..n).map(|_| rng.f()).collect();
    let mut a = QAct::default();
    a.quantize(&x);
    let reference: f32 = deq.iter().zip(&x).map(|(w, x)| w * x).sum();
    let scale: f32 = deq.iter().zip(&x).map(|(w, x)| (w * x).abs()).sum::<f32>().max(1e-6);
    (vec_dot(ty, &row, &a) - reference).abs() / scale
}

// WebGPU compute backend for TabNative.ai: runs the transformer forward pass on the GPU
// (WGSL compute shaders for Q4_K, Q6_K, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, F16, F32).

const SUPPORTED_QUANTS = new Set([0, 1, 2, 3, 6, 7, 8, 10, 11, 12, 14]);
const DYN_STRIDE = 256; // WebGPU minUniformBufferOffsetAlignment

const SHADER = /* wgsl */ `
struct Params {
  u0: u32, u1: u32, u2: u32, u3: u32,
  u4: u32, u5: u32, u6: u32, u7: u32,
  f0: f32, f1: f32, f2: f32, f3: f32,
};

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> w: array<u32>;
@group(0) @binding(2) var<storage, read> a: array<f32>;
@group(0) @binding(3) var<storage, read> b_buf: array<f32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;
@group(0) @binding(5) var<storage, read_write> kc: array<u32>;
@group(0) @binding(6) var<storage, read_write> vc: array<u32>;

var<workgroup> smem: array<f32, 64>;
var<workgroup> ws: array<f32, 1056>;
var<workgroup> xs: array<f32, 1056>;

fn rd_u8(off: u32) -> u32 {
  return (w[off >> 2u] >> ((off & 3u) * 8u)) & 0xFFu;
}
fn rd_i8(off: u32) -> f32 {
  let v = rd_u8(off);
  return f32(select(i32(v), i32(v) - 256, v >= 128u));
}
fn rd_u16(off: u32) -> u32 {
  return rd_u8(off) | (rd_u8(off + 1u) << 8u);
}
fn rd_u32(off: u32) -> u32 {
  return rd_u16(off) | (rd_u16(off + 2u) << 16u);
}
fn rd_f16(off: u32) -> f32 {
  return unpack2x16float(rd_u16(off)).x;
}
fn rd_f32(off: u32) -> f32 {
  return bitcast<f32>(rd_u32(off));
}

fn reduce_sum(tid: u32, val: f32) -> f32 {
  smem[tid] = val;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s >>= 1u) {
    if (tid < s) { smem[tid] += smem[tid + s]; }
    workgroupBarrier();
  }
  return smem[0];
}

fn reduce_max(tid: u32, val: f32) -> f32 {
  smem[tid] = val;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s >>= 1u) {
    if (tid < s) { smem[tid] = max(smem[tid], smem[tid + s]); }
    workgroupBarrier();
  }
  return smem[0];
}

// --- Embed: p.u0=ty, p.u1=dim, p.u2=row_bytes, p.u3=tok_idx, p.u4=out_off ---
@compute @workgroup_size(64)
fn k_embed(@builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  let ty = p.u0;
  let dim = p.u1;
  let r0 = p.u3 * p.u2;
  let oo = p.u4;
  if (ty == 0u) {
    for (var i = tid; i < dim; i += 64u) { out[oo + i] = rd_f32(r0 + i * 4u); }
  } else if (ty == 1u) {
    for (var i = tid; i < dim; i += 64u) { out[oo + i] = rd_f16(r0 + i * 2u); }
  } else if (ty == 8u) {
    for (var blk = tid; blk < dim / 32u; blk += 64u) {
      let bo = r0 + blk * 34u;
      let d = rd_f16(bo);
      for (var i = 0u; i < 32u; i += 1u) { out[oo + blk * 32u + i] = d * rd_i8(bo + 2u + i); }
    }
  } else if (ty == 2u || ty == 3u) {
    let bs = select(18u, 20u, ty == 3u);
    let qo = select(2u, 4u, ty == 3u);
    for (var blk = tid; blk < dim / 32u; blk += 64u) {
      let bo = r0 + blk * bs;
      let d = rd_f16(bo);
      let m = select(0.0, rd_f16(bo + 2u), ty == 3u);
      for (var l = 0u; l < 16u; l += 1u) {
        let q = rd_u8(bo + qo + l);
        let q0 = f32(q & 0xFu) - select(8.0, 0.0, ty == 3u);
        let q1 = f32(q >> 4u) - select(8.0, 0.0, ty == 3u);
        out[oo + blk * 32u + l] = d * q0 + m;
        out[oo + blk * 32u + l + 16u] = d * q1 + m;
      }
    }
  } else if (ty == 6u || ty == 7u) {
    let bs = select(22u, 24u, ty == 7u);
    let ho = select(2u, 4u, ty == 7u);
    for (var blk = tid; blk < dim / 32u; blk += 64u) {
      let bo = r0 + blk * bs;
      let d = rd_f16(bo);
      let m = select(0.0, rd_f16(bo + 2u), ty == 7u);
      let qh = rd_u32(bo + ho);
      for (var l = 0u; l < 16u; l += 1u) {
        let q = rd_u8(bo + ho + 4u + l);
        let h0 = ((qh >> l) << 4u) & 0x10u;
        let h1 = (qh >> (l + 12u)) & 0x10u;
        let q0 = f32((q & 0xFu) | h0) - select(16.0, 0.0, ty == 7u);
        let q1 = f32((q >> 4u) | h1) - select(16.0, 0.0, ty == 7u);
        out[oo + blk * 32u + l] = d * q0 + m;
        out[oo + blk * 32u + l + 16u] = d * q1 + m;
      }
    }
  } else if (ty == 10u) {
    for (var g = tid; g < dim / 16u; g += 64u) {
      let sb = g >> 4u;
      let gg = g & 15u;
      let bo = r0 + sb * 84u;
      let d = rd_f16(bo + 80u);
      let dmin = rd_f16(bo + 82u);
      let sc_b = rd_u8(bo + gg);
      let fs = d * f32(sc_b & 0xFu);
      let fm = dmin * f32(sc_b >> 4u);
      let n = gg >> 3u;
      let j = (gg >> 1u) & 3u;
      let sh = 2u * j;
      let qo = bo + 16u + n * 32u + (gg & 1u) * 16u;
      let base = oo + g * 16u;
      for (var l = 0u; l < 16u; l += 1u) {
        let q = (rd_u8(qo + l) >> sh) & 3u;
        out[base + l] = fs * f32(q) - fm;
      }
    }
  } else if (ty == 11u) {
    for (var g = tid; g < dim / 16u; g += 64u) {
      let sb = g >> 4u;
      let gg = g & 15u;
      let bo = r0 + sb * 110u;
      let d = rd_f16(bo + 108u);
      let a0 = rd_u32(bo + 96u);
      let a1 = rd_u32(bo + 100u);
      let tmp = rd_u32(bo + 104u);
      let k1 = 0x03030303u;
      let k2 = 0x0f0f0f0fu;
      var aux_w = 0u;
      let wi = gg >> 2u;
      if (wi == 0u) { aux_w = (a0 & k2) | ((tmp & k1) << 4u); }
      else if (wi == 1u) { aux_w = (a1 & k2) | (((tmp >> 2u) & k1) << 4u); }
      else if (wi == 2u) { aux_w = ((a0 >> 4u) & k2) | (((tmp >> 4u) & k1) << 4u); }
      else { aux_w = ((a1 >> 4u) & k2) | (((tmp >> 6u) & k1) << 4u); }
      let sc_b = (aux_w >> ((gg & 3u) * 8u)) & 0xFFu;
      let fs = d * f32(i32(sc_b) - 32);
      let n = gg >> 3u;
      let j = (gg >> 1u) & 3u;
      let sh = 2u * j;
      let m = 1u << (n * 4u + j);
      let l0 = (gg & 1u) * 16u;
      let qo = bo + 32u + n * 32u + l0;
      let ho = bo + l0;
      let base = oo + g * 16u;
      for (var l = 0u; l < 16u; l += 1u) {
        let q2 = (rd_u8(qo + l) >> sh) & 3u;
        let hb = rd_u8(ho + l) & m;
        let q = f32(i32(q2) - select(4, 0, hb != 0u));
        out[base + l] = fs * q;
      }
    }
  } else if (ty == 12u) {
    for (var grp = tid; grp < dim / 32u; grp += 64u) {
      let sb = grp >> 3u;
      let j = grp & 7u;
      let bo = r0 + sb * 144u;
      let d = rd_f16(bo);
      let dmin = rd_f16(bo + 2u);
      var sc_u: u32; var mn_u: u32;
      if (j < 4u) {
        sc_u = rd_u8(bo + 4u + j) & 63u;
        mn_u = rd_u8(bo + 8u + j) & 63u;
      } else {
        sc_u = (rd_u8(bo + 8u + j) & 0xFu) | ((rd_u8(bo + j) >> 6u) << 4u);
        mn_u = (rd_u8(bo + 8u + j) >> 4u) | ((rd_u8(bo + 4u + j) >> 6u) << 4u);
      }
      let fs = d * f32(sc_u);
      let fm = dmin * f32(mn_u);
      let jj = j >> 1u;
      let hi = (j & 1u) != 0u;
      let qo = bo + 16u + jj * 32u;
      let base = oo + grp * 32u;
      for (var l = 0u; l < 32u; l += 1u) {
        let q = rd_u8(qo + l);
        let nib = select(q & 0xFu, q >> 4u, hi);
        out[base + l] = fs * f32(nib) - fm;
      }
    }
  } else if (ty == 14u) {
    for (var g = tid; g < dim / 16u; g += 64u) {
      let sb = g >> 4u;
      let gg = g & 15u;
      let bo = r0 + sb * 210u;
      let d = rd_f16(bo + 208u);
      let fs = d * rd_i8(bo + 192u + gg);
      let n = gg >> 3u;
      let lg = gg & 7u;
      let qh_off = bo + 128u + n * 32u + (lg & 1u) * 16u;
      let ql_off = bo + n * 64u + (lg & 1u) * 16u + ((lg >> 1u) & 1u) * 32u;
      let q_hi = (lg >> 2u) != 0u;
      let h_sh = (lg >> 1u) * 2u;
      let base = oo + g * 16u;
      for (var l = 0u; l < 16u; l += 1u) {
        let ql = rd_u8(ql_off + l);
        let qh = rd_u8(qh_off + l);
        let lo4 = select(ql & 0xFu, ql >> 4u, q_hi);
        let hi2 = ((qh >> h_sh) & 3u) << 4u;
        out[base + l] = fs * (f32(lo4 | hi2) - 32.0);
      }
    }
  }
}

// --- RMSNorm: p.u0=dim, p.u1=in_off, p.u2=w_off, p.u3=out_off, p.u4=inplace(1), p.f0=eps ---
@compute @workgroup_size(64)
fn k_rmsnorm(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  let dim = p.u0;
  let b = wg.x;
  let io = p.u1 + b * dim;
  let oo = p.u3 + b * dim;
  let wo = p.u2;
  var ss = 0.0;
  for (var i = tid; i < dim; i += 64u) {
    let v = select(a[io + i], out[io + i], p.u4 != 0u);
    ss += v * v;
  }
  let s = inverseSqrt(reduce_sum(tid, ss) / f32(dim) + p.f0);
  let w_stride = select(dim, p.u5, p.u5 != 0u);
  for (var i = tid; i < dim; i += 64u) {
    let v = select(a[io + i], out[io + i], p.u4 != 0u);
    out[oo + i] = v * s * b_buf[wo + (i % w_stride)];
  }
}

// --- Quantized Matmul: p.u0=ty, p.u1=cols, p.u2=rows, p.u3=row_bytes, p.u4=x_off, p.u5=out_off, p.u6=bsz ---
@compute @workgroup_size(64)
fn k_matmul(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let r = wg.x + wg.y * 65535u;
  let rows = p.u2;
  if (r >= rows) { return; }
  let tid = lid.x;
  let ty = p.u0;
  let cols = p.u1;
  let bsz = p.u6;
  let b0 = wg.z * 8u;
  let b1 = min(b0 + 1u, bsz - 1u);
  let b2 = min(b0 + 2u, bsz - 1u);
  let b3 = min(b0 + 3u, bsz - 1u);
  let b4 = min(b0 + 4u, bsz - 1u);
  let b5 = min(b0 + 5u, bsz - 1u);
  let b6 = min(b0 + 6u, bsz - 1u);
  let b7 = min(b0 + 7u, bsz - 1u);
  let r0 = r * p.u3;
  let xo0 = p.u4 + b0 * cols;
  let xo1 = p.u4 + b1 * cols;
  let xo2 = p.u4 + b2 * cols;
  let xo3 = p.u4 + b3 * cols;
  let xo4 = p.u4 + b4 * cols;
  let xo5 = p.u4 + b5 * cols;
  let xo6 = p.u4 + b6 * cols;
  let xo7 = p.u4 + b7 * cols;
  var accA = vec4<f32>(0.0);
  var accB = vec4<f32>(0.0);

  if (bsz == 1u) {
    var acc = 0.0;
    if (ty == 0u) {
      for (var i = tid; i < cols; i += 64u) { acc += rd_f32(r0 + i * 4u) * a[xo0 + i]; }
    } else if (ty == 1u) {
      for (var i = tid; i < cols; i += 64u) { acc += rd_f16(r0 + i * 2u) * a[xo0 + i]; }
    } else if (ty == 8u) {
      for (var blk = tid; blk < cols / 32u; blk += 64u) {
        let bo = r0 + blk * 34u;
        let d = rd_f16(bo);
        var s = 0.0;
        let x0 = xo0 + blk * 32u;
        for (var i = 0u; i < 32u; i += 1u) { s += rd_i8(bo + 2u + i) * a[x0 + i]; }
        acc += d * s;
      }
    } else if (ty == 2u || ty == 3u) {
      let bs = select(18u, 20u, ty == 3u);
      let qo = select(2u, 4u, ty == 3u);
      for (var blk = tid; blk < cols / 32u; blk += 64u) {
        let bo = r0 + blk * bs;
        let d = rd_f16(bo);
        let m = select(0.0, rd_f16(bo + 2u), ty == 3u);
        var s = 0.0;
        var sx = 0.0;
        let x0 = xo0 + blk * 32u;
        for (var l = 0u; l < 16u; l += 1u) {
          let q = rd_u8(bo + qo + l);
          let q0 = f32(q & 0xFu) - select(8.0, 0.0, ty == 3u);
          let q1 = f32(q >> 4u) - select(8.0, 0.0, ty == 3u);
          let v0 = a[x0 + l];
          let v1 = a[x0 + l + 16u];
          s += q0 * v0 + q1 * v1;
          sx += v0 + v1;
        }
        acc += d * s + m * sx;
      }
    } else if (ty == 6u || ty == 7u) {
      let bs = select(22u, 24u, ty == 7u);
      let ho = select(2u, 4u, ty == 7u);
      for (var blk = tid; blk < cols / 32u; blk += 64u) {
        let bo = r0 + blk * bs;
        let d = rd_f16(bo);
        let m = select(0.0, rd_f16(bo + 2u), ty == 7u);
        let qh = rd_u32(bo + ho);
        var s = 0.0;
        var sx = 0.0;
        let x0 = xo0 + blk * 32u;
        for (var l = 0u; l < 16u; l += 1u) {
          let q = rd_u8(bo + ho + 4u + l);
          let h0 = ((qh >> l) << 4u) & 0x10u;
          let h1 = (qh >> (l + 12u)) & 0x10u;
          let q0 = f32((q & 0xFu) | h0) - select(16.0, 0.0, ty == 7u);
          let q1 = f32((q >> 4u) | h1) - select(16.0, 0.0, ty == 7u);
          let v0 = a[x0 + l];
          let v1 = a[x0 + l + 16u];
          s += q0 * v0 + q1 * v1;
          sx += v0 + v1;
        }
        acc += d * s + m * sx;
      }
    } else if (ty == 10u) {
      for (var g = tid; g < cols / 16u; g += 64u) {
        let sb = g >> 4u; let gg = g & 15u; let bo = r0 + sb * 84u;
        let d = rd_f16(bo + 80u); let dmin = rd_f16(bo + 82u); let sc_b = rd_u8(bo + gg);
        let fs = d * f32(sc_b & 0xFu); let fm = dmin * f32(sc_b >> 4u);
        let n = gg >> 3u; let j = (gg >> 1u) & 3u; let sh = 2u * j;
        let qo = bo + 16u + n * 32u + (gg & 1u) * 16u; let x0 = xo0 + g * 16u;
        var s = 0.0; var sx = 0.0;
        for (var l = 0u; l < 16u; l += 1u) {
          let q = (rd_u8(qo + l) >> sh) & 3u; let xv = a[x0 + l];
          s += f32(q) * xv; sx += xv;
        }
        acc += fs * s - fm * sx;
      }
    } else if (ty == 11u) {
      for (var g = tid; g < cols / 16u; g += 64u) {
        let sb = g >> 4u; let gg = g & 15u; let bo = r0 + sb * 110u;
        let d = rd_f16(bo + 108u);
        let a0 = rd_u32(bo + 96u); let a1 = rd_u32(bo + 100u); let tmp = rd_u32(bo + 104u);
        let k1 = 0x03030303u; let k2 = 0x0f0f0f0fu; var aux_w = 0u; let wi = gg >> 2u;
        if (wi == 0u) { aux_w = (a0 & k2) | ((tmp & k1) << 4u); }
        else if (wi == 1u) { aux_w = (a1 & k2) | (((tmp >> 2u) & k1) << 4u); }
        else if (wi == 2u) { aux_w = ((a0 >> 4u) & k2) | (((tmp >> 4u) & k1) << 4u); }
        else { aux_w = ((a1 >> 4u) & k2) | (((tmp >> 6u) & k1) << 4u); }
        let sc_b = (aux_w >> ((gg & 3u) * 8u)) & 0xFFu;
        let fs = d * f32(i32(sc_b) - 32);
        let n = gg >> 3u; let j = (gg >> 1u) & 3u; let sh = 2u * j;
        let m = 1u << (n * 4u + j); let l0 = (gg & 1u) * 16u;
        let qo = bo + 32u + n * 32u + l0; let ho = bo + l0; let x0 = xo0 + g * 16u;
        var s = 0.0;
        for (var l = 0u; l < 16u; l += 1u) {
          let q2 = (rd_u8(qo + l) >> sh) & 3u; let hb = rd_u8(ho + l) & m;
          s += f32(i32(q2) - select(4, 0, hb != 0u)) * a[x0 + l];
        }
        acc += fs * s;
      }
    } else if (ty == 12u) {
      for (var grp = tid; grp < cols / 32u; grp += 64u) {
        let sb = grp >> 3u; let j = grp & 7u; let bo = r0 + sb * 144u;
        let d = rd_f16(bo); let dmin = rd_f16(bo + 2u);
        var sc_u: u32; var mn_u: u32;
        if (j < 4u) { sc_u = rd_u8(bo + 4u + j) & 63u; mn_u = rd_u8(bo + 8u + j) & 63u; }
        else { sc_u = (rd_u8(bo + 8u + j) & 0xFu) | ((rd_u8(bo + j) >> 6u) << 4u); mn_u = (rd_u8(bo + 8u + j) >> 4u) | ((rd_u8(bo + 4u + j) >> 6u) << 4u); }
        let fs = d * f32(sc_u); let fm = dmin * f32(mn_u);
        let jj = j >> 1u; let sh = (j & 1u) * 4u;
        let qbase = (bo + 16u + jj * 32u) >> 2u;
        let x0 = xo0 + grp * 32u;
        var s = 0.0; var sx = 0.0;
        for (var lw = 0u; lw < 8u; lw += 1u) {
          let qw = w[qbase + lw];
          let l = lw * 4u;
          let qv = vec4<f32>(
            f32((qw >> sh) & 0xFu),
            f32((qw >> (8u + sh)) & 0xFu),
            f32((qw >> (16u + sh)) & 0xFu),
            f32((qw >> (24u + sh)) & 0xFu)
          );
          let xv = vec4<f32>(a[x0 + l], a[x0 + l + 1u], a[x0 + l + 2u], a[x0 + l + 3u]);
          s += dot(qv, xv);
          sx += xv.x + xv.y + xv.z + xv.w;
        }
        acc += fs * s - fm * sx;
      }
    } else if (ty == 14u) {
      for (var g = tid; g < cols / 16u; g += 64u) {
        let sb = g >> 4u; let gg = g & 15u; let bo = r0 + sb * 210u;
        let d = rd_f16(bo + 208u); let fs = d * rd_i8(bo + 192u + gg);
        let n = gg >> 3u; let lg = gg & 7u;
        let qh_off = bo + 128u + n * 32u + (lg & 1u) * 16u;
        let ql_off = bo + n * 64u + (lg & 1u) * 16u + ((lg >> 1u) & 1u) * 32u;
        let q_hi = (lg >> 2u) != 0u; let h_sh = (lg >> 1u) * 2u; let x0 = xo0 + g * 16u;
        var s = 0.0;
        for (var l = 0u; l < 16u; l += 1u) {
          let ql = rd_u8(ql_off + l); let qh = rd_u8(qh_off + l);
          let lo4 = select(ql & 0xFu, ql >> 4u, q_hi); let hi2 = ((qh >> h_sh) & 3u) << 4u;
          s += (f32(lo4 | hi2) - 32.0) * a[x0 + l];
        }
        acc += fs * s;
      }
    }
    let tot = reduce_sum(tid, acc);
    if (tid == 0u) { out[p.u5 + r] = tot; }
    return;
  }

  // Batched prefill (8 tokens per workgroup: reads weights once for 8 tokens)
  if (ty == 0u) {
    for (var i = tid; i < cols; i += 64u) {
      let wv = rd_f32(r0 + i * 4u);
      accA += wv * vec4<f32>(a[xo0 + i], a[xo1 + i], a[xo2 + i], a[xo3 + i]);
      accB += wv * vec4<f32>(a[xo4 + i], a[xo5 + i], a[xo6 + i], a[xo7 + i]);
    }
  } else if (ty == 1u) {
    for (var i = tid; i < cols; i += 64u) {
      let wv = rd_f16(r0 + i * 2u);
      accA += wv * vec4<f32>(a[xo0 + i], a[xo1 + i], a[xo2 + i], a[xo3 + i]);
      accB += wv * vec4<f32>(a[xo4 + i], a[xo5 + i], a[xo6 + i], a[xo7 + i]);
    }
  } else if (ty == 8u) {
    for (var blk = tid; blk < cols / 32u; blk += 64u) {
      let bo = r0 + blk * 34u; let d = rd_f16(bo);
      var sA = vec4<f32>(0.0); var sB = vec4<f32>(0.0);
      let off = blk * 32u;
      for (var i = 0u; i < 32u; i += 1u) {
        let wv = rd_i8(bo + 2u + i);
        sA += wv * vec4<f32>(a[xo0 + off + i], a[xo1 + off + i], a[xo2 + off + i], a[xo3 + off + i]);
        sB += wv * vec4<f32>(a[xo4 + off + i], a[xo5 + off + i], a[xo6 + off + i], a[xo7 + off + i]);
      }
      accA += d * sA; accB += d * sB;
    }
  } else if (ty == 2u || ty == 3u) {
    let bs = select(18u, 20u, ty == 3u); let qo = select(2u, 4u, ty == 3u);
    for (var blk = tid; blk < cols / 32u; blk += 64u) {
      let bo = r0 + blk * bs; let d = rd_f16(bo); let m = select(0.0, rd_f16(bo + 2u), ty == 3u);
      var sA = vec4<f32>(0.0); var sxA = vec4<f32>(0.0);
      var sB = vec4<f32>(0.0); var sxB = vec4<f32>(0.0);
      let off = blk * 32u;
      for (var l = 0u; l < 16u; l += 1u) {
        let q = rd_u8(bo + qo + l);
        let q0 = f32(q & 0xFu) - select(8.0, 0.0, ty == 3u);
        let q1 = f32(q >> 4u) - select(8.0, 0.0, ty == 3u);
        let v0A = vec4<f32>(a[xo0 + off + l], a[xo1 + off + l], a[xo2 + off + l], a[xo3 + off + l]);
        let v1A = vec4<f32>(a[xo0 + off + l + 16u], a[xo1 + off + l + 16u], a[xo2 + off + l + 16u], a[xo3 + off + l + 16u]);
        let v0B = vec4<f32>(a[xo4 + off + l], a[xo5 + off + l], a[xo6 + off + l], a[xo7 + off + l]);
        let v1B = vec4<f32>(a[xo4 + off + l + 16u], a[xo5 + off + l + 16u], a[xo6 + off + l + 16u], a[xo7 + off + l + 16u]);
        sA += q0 * v0A + q1 * v1A; sxA += v0A + v1A;
        sB += q0 * v0B + q1 * v1B; sxB += v0B + v1B;
      }
      accA += d * sA + m * sxA; accB += d * sB + m * sxB;
    }
  } else if (ty == 6u || ty == 7u) {
    let bs = select(22u, 24u, ty == 7u); let ho = select(2u, 4u, ty == 7u);
    for (var blk = tid; blk < cols / 32u; blk += 64u) {
      let bo = r0 + blk * bs; let d = rd_f16(bo); let m = select(0.0, rd_f16(bo + 2u), ty == 7u);
      let qh = rd_u32(bo + ho);
      var sA = vec4<f32>(0.0); var sxA = vec4<f32>(0.0);
      var sB = vec4<f32>(0.0); var sxB = vec4<f32>(0.0);
      let off = blk * 32u;
      for (var l = 0u; l < 16u; l += 1u) {
        let q = rd_u8(bo + ho + 4u + l);
        let q0 = f32((q & 0xFu) | (((qh >> l) << 4u) & 0x10u)) - select(16.0, 0.0, ty == 7u);
        let q1 = f32((q >> 4u) | ((qh >> (l + 12u)) & 0x10u)) - select(16.0, 0.0, ty == 7u);
        let v0A = vec4<f32>(a[xo0 + off + l], a[xo1 + off + l], a[xo2 + off + l], a[xo3 + off + l]);
        let v1A = vec4<f32>(a[xo0 + off + l + 16u], a[xo1 + off + l + 16u], a[xo2 + off + l + 16u], a[xo3 + off + l + 16u]);
        let v0B = vec4<f32>(a[xo4 + off + l], a[xo5 + off + l], a[xo6 + off + l], a[xo7 + off + l]);
        let v1B = vec4<f32>(a[xo4 + off + l + 16u], a[xo5 + off + l + 16u], a[xo6 + off + l + 16u], a[xo7 + off + l + 16u]);
        sA += q0 * v0A + q1 * v1A; sxA += v0A + v1A;
        sB += q0 * v0B + q1 * v1B; sxB += v0B + v1B;
      }
      accA += d * sA + m * sxA; accB += d * sB + m * sxB;
    }
  } else if (ty == 10u) {
    for (var g = tid; g < cols / 16u; g += 64u) {
      let sb = g >> 4u; let gg = g & 15u; let bo = r0 + sb * 84u;
      let d = rd_f16(bo + 80u); let dmin = rd_f16(bo + 82u); let sc_b = rd_u8(bo + gg);
      let fs = d * f32(sc_b & 0xFu); let fm = dmin * f32(sc_b >> 4u);
      let n = gg >> 3u; let j = (gg >> 1u) & 3u; let sh = 2u * j;
      let qo = bo + 16u + n * 32u + (gg & 1u) * 16u; let off = g * 16u;
      var sA = vec4<f32>(0.0); var sxA = vec4<f32>(0.0);
      var sB = vec4<f32>(0.0); var sxB = vec4<f32>(0.0);
      for (var l = 0u; l < 16u; l += 1u) {
        let q = f32((rd_u8(qo + l) >> sh) & 3u);
        let xvA = vec4<f32>(a[xo0 + off + l], a[xo1 + off + l], a[xo2 + off + l], a[xo3 + off + l]);
        let xvB = vec4<f32>(a[xo4 + off + l], a[xo5 + off + l], a[xo6 + off + l], a[xo7 + off + l]);
        sA += q * xvA; sxA += xvA;
        sB += q * xvB; sxB += xvB;
      }
      accA += fs * sA - fm * sxA; accB += fs * sB - fm * sxB;
    }
  } else if (ty == 11u) {
    for (var g = tid; g < cols / 16u; g += 64u) {
      let sb = g >> 4u; let gg = g & 15u; let bo = r0 + sb * 110u;
      let d = rd_f16(bo + 108u);
      let a0 = rd_u32(bo + 96u); let a1 = rd_u32(bo + 100u); let tmp = rd_u32(bo + 104u);
      let k1 = 0x03030303u; let k2 = 0x0f0f0f0fu; var aux_w = 0u; let wi = gg >> 2u;
      if (wi == 0u) { aux_w = (a0 & k2) | ((tmp & k1) << 4u); }
      else if (wi == 1u) { aux_w = (a1 & k2) | (((tmp >> 2u) & k1) << 4u); }
      else if (wi == 2u) { aux_w = ((a0 >> 4u) & k2) | (((tmp >> 4u) & k1) << 4u); }
      else { aux_w = ((a1 >> 4u) & k2) | (((tmp >> 6u) & k1) << 4u); }
      let sc_b = (aux_w >> ((gg & 3u) * 8u)) & 0xFFu;
      let fs = d * f32(i32(sc_b) - 32);
      let n = gg >> 3u; let j = (gg >> 1u) & 3u; let sh = 2u * j;
      let m = 1u << (n * 4u + j); let l0 = (gg & 1u) * 16u;
      let qo = bo + 32u + n * 32u + l0; let ho = bo + l0; let off = g * 16u;
      var sA = vec4<f32>(0.0); var sB = vec4<f32>(0.0);
      for (var l = 0u; l < 16u; l += 1u) {
        let q2 = (rd_u8(qo + l) >> sh) & 3u; let hb = rd_u8(ho + l) & m;
        let q = f32(i32(q2) - select(4, 0, hb != 0u));
        sA += q * vec4<f32>(a[xo0 + off + l], a[xo1 + off + l], a[xo2 + off + l], a[xo3 + off + l]);
        sB += q * vec4<f32>(a[xo4 + off + l], a[xo5 + off + l], a[xo6 + off + l], a[xo7 + off + l]);
      }
      accA += fs * sA; accB += fs * sB;
    }
  } else if (ty == 12u) {
    for (var grp = tid; grp < cols / 32u; grp += 64u) {
      let sb = grp >> 3u; let j = grp & 7u; let bo = r0 + sb * 144u;
      let d = rd_f16(bo); let dmin = rd_f16(bo + 2u);
      var sc_u: u32; var mn_u: u32;
      if (j < 4u) { sc_u = rd_u8(bo + 4u + j) & 63u; mn_u = rd_u8(bo + 8u + j) & 63u; }
      else { sc_u = (rd_u8(bo + 8u + j) & 0xFu) | ((rd_u8(bo + j) >> 6u) << 4u); mn_u = (rd_u8(bo + 8u + j) >> 4u) | ((rd_u8(bo + 4u + j) >> 6u) << 4u); }
      let fs = d * f32(sc_u); let fm = dmin * f32(mn_u);
      let jj = j >> 1u; let sh = (j & 1u) * 4u;
      let qbase = (bo + 16u + jj * 32u) >> 2u;
      let off = grp * 32u;
      var sA = vec4<f32>(0.0); var sxA = vec4<f32>(0.0);
      var sB = vec4<f32>(0.0); var sxB = vec4<f32>(0.0);
      for (var lw = 0u; lw < 8u; lw += 1u) {
        let qw = w[qbase + lw];
        let l = off + lw * 4u;
        let qv = vec4<f32>(
          f32((qw >> sh) & 0xFu),
          f32((qw >> (8u + sh)) & 0xFu),
          f32((qw >> (16u + sh)) & 0xFu),
          f32((qw >> (24u + sh)) & 0xFu)
        );
        let xv0 = vec4<f32>(a[xo0 + l], a[xo0 + l + 1u], a[xo0 + l + 2u], a[xo0 + l + 3u]);
        let xv1 = vec4<f32>(a[xo1 + l], a[xo1 + l + 1u], a[xo1 + l + 2u], a[xo1 + l + 3u]);
        let xv2 = vec4<f32>(a[xo2 + l], a[xo2 + l + 1u], a[xo2 + l + 2u], a[xo2 + l + 3u]);
        let xv3 = vec4<f32>(a[xo3 + l], a[xo3 + l + 1u], a[xo3 + l + 2u], a[xo3 + l + 3u]);
        let xv4 = vec4<f32>(a[xo4 + l], a[xo4 + l + 1u], a[xo4 + l + 2u], a[xo4 + l + 3u]);
        let xv5 = vec4<f32>(a[xo5 + l], a[xo5 + l + 1u], a[xo5 + l + 2u], a[xo5 + l + 3u]);
        let xv6 = vec4<f32>(a[xo6 + l], a[xo6 + l + 1u], a[xo6 + l + 2u], a[xo6 + l + 3u]);
        let xv7 = vec4<f32>(a[xo7 + l], a[xo7 + l + 1u], a[xo7 + l + 2u], a[xo7 + l + 3u]);
        sA += vec4<f32>(dot(qv, xv0), dot(qv, xv1), dot(qv, xv2), dot(qv, xv3));
        sB += vec4<f32>(dot(qv, xv4), dot(qv, xv5), dot(qv, xv6), dot(qv, xv7));
        sxA += vec4<f32>(xv0.x + xv0.y + xv0.z + xv0.w, xv1.x + xv1.y + xv1.z + xv1.w, xv2.x + xv2.y + xv2.z + xv2.w, xv3.x + xv3.y + xv3.z + xv3.w);
        sxB += vec4<f32>(xv4.x + xv4.y + xv4.z + xv4.w, xv5.x + xv5.y + xv5.z + xv5.w, xv6.x + xv6.y + xv6.z + xv6.w, xv7.x + xv7.y + xv7.z + xv7.w);
      }
      accA += fs * sA - fm * sxA; accB += fs * sB - fm * sxB;
    }
  } else if (ty == 14u) {
    for (var g = tid; g < cols / 16u; g += 64u) {
      let sb = g >> 4u; let gg = g & 15u; let bo = r0 + sb * 210u;
      let d = rd_f16(bo + 208u); let fs = d * rd_i8(bo + 192u + gg);
      let n = gg >> 3u; let lg = gg & 7u;
      let qh_off = bo + 128u + n * 32u + (lg & 1u) * 16u;
      let ql_off = bo + n * 64u + (lg & 1u) * 16u + ((lg >> 1u) & 1u) * 32u;
      let q_hi = (lg >> 2u) != 0u; let h_sh = (lg >> 1u) * 2u; let off = g * 16u;
      var sA = vec4<f32>(0.0); var sB = vec4<f32>(0.0);
      for (var l = 0u; l < 16u; l += 1u) {
        let ql = rd_u8(ql_off + l); let qh = rd_u8(qh_off + l);
        let lo4 = select(ql & 0xFu, ql >> 4u, q_hi); let hi2 = ((qh >> h_sh) & 3u) << 4u;
        let q = f32(lo4 | hi2) - 32.0;
        sA += q * vec4<f32>(a[xo0 + off + l], a[xo1 + off + l], a[xo2 + off + l], a[xo3 + off + l]);
        sB += q * vec4<f32>(a[xo4 + off + l], a[xo5 + off + l], a[xo6 + off + l], a[xo7 + off + l]);
      }
      accA += fs * sA; accB += fs * sB;
    }
  }

  let t0 = reduce_sum(tid, accA.x);
  let t1 = reduce_sum(tid, accA.y);
  let t2 = reduce_sum(tid, accA.z);
  let t3 = reduce_sum(tid, accA.w);
  let t4 = reduce_sum(tid, accB.x);
  let t5 = reduce_sum(tid, accB.y);
  let t6 = reduce_sum(tid, accB.z);
  let t7 = reduce_sum(tid, accB.w);
  if (tid == 0u) {
    out[p.u5 + b0 * rows + r] = t0;
    if (b0 + 1u < bsz) { out[p.u5 + (b0 + 1u) * rows + r] = t1; }
    if (b0 + 2u < bsz) { out[p.u5 + (b0 + 2u) * rows + r] = t2; }
    if (b0 + 3u < bsz) { out[p.u5 + (b0 + 3u) * rows + r] = t3; }
    if (b0 + 4u < bsz) { out[p.u5 + (b0 + 4u) * rows + r] = t4; }
    if (b0 + 5u < bsz) { out[p.u5 + (b0 + 5u) * rows + r] = t5; }
    if (b0 + 6u < bsz) { out[p.u5 + (b0 + 6u) * rows + r] = t6; }
    if (b0 + 7u < bsz) { out[p.u5 + (b0 + 7u) * rows + r] = t7; }
  }
}

// --- Tiled 32x32x32 GEMM for batched prefill (bsz >= 8): p.u0=ty, p.u1=cols, p.u2=rows, p.u3=row_bytes, p.u4=x_off, p.u5=out_off, p.u6=bsz ---
@compute @workgroup_size(64)
fn k_matmul_tile(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  let ty = p.u0;
  let cols = p.u1;
  let rows = p.u2;
  let bsz = p.u6;
  let r0_tile = wg.x * 32u;
  let b0_tile = wg.z * 32u;

  let lr = tid >> 1u;
  let half = tid & 1u;
  let row = r0_tile + lr;
  let tok = b0_tile + lr;
  let tr = (tid >> 3u) * 4u;
  let tc = (tid & 7u) * 4u;

  var c0 = vec4<f32>(0.0);
  var c1 = vec4<f32>(0.0);
  var c2 = vec4<f32>(0.0);
  var c3 = vec4<f32>(0.0);

  let n_k = (cols + 31u) / 32u;
  for (var k_blk = 0u; k_blk < n_k; k_blk += 1u) {
    let k0 = k_blk * 32u;
    let w_base = lr * 33u + half * 16u;
    if (row < rows) {
      let r0 = row * p.u3;
      if (ty == 12u) {
        let sb = k_blk >> 3u; let j = k_blk & 7u; let bo = r0 + sb * 144u;
        let wbo = bo >> 2u;
        let dm = unpack2x16float(w[wbo]);
        var sc_u: u32; var mn_u: u32;
        let s0 = w[wbo + 1u]; let s1 = w[wbo + 2u]; let s2 = w[wbo + 3u];
        if (j < 4u) {
          let shb = j * 8u;
          sc_u = (s0 >> shb) & 63u;
          mn_u = (s1 >> shb) & 63u;
        } else {
          let shb = (j - 4u) * 8u;
          let b8 = (s2 >> shb) & 0xFFu;
          sc_u = (b8 & 0xFu) | (((s0 >> (shb + 6u)) & 3u) << 4u);
          mn_u = (b8 >> 4u) | (((s1 >> (shb + 6u)) & 3u) << 4u);
        }
        let fs = dm.x * f32(sc_u); let fm = dm.y * f32(mn_u);
        let jj = j >> 1u; let sh = (j & 1u) * 4u;
        let qbase = wbo + 4u + jj * 8u + half * 4u;
        for (var lw = 0u; lw < 4u; lw += 1u) {
          let qw = w[qbase + lw];
          let l = lw * 4u;
          ws[w_base + l]      = fs * f32((qw >> sh) & 0xFu) - fm;
          ws[w_base + l + 1u] = fs * f32((qw >> (8u + sh)) & 0xFu) - fm;
          ws[w_base + l + 2u] = fs * f32((qw >> (16u + sh)) & 0xFu) - fm;
          ws[w_base + l + 3u] = fs * f32((qw >> (24u + sh)) & 0xFu) - fm;
        }
      } else if (ty == 8u) {
        let bo = r0 + k_blk * 34u; let d = rd_f16(bo);
        let q_off = bo + 2u + half * 16u;
        for (var l = 0u; l < 16u; l += 1u) {
          ws[w_base + l] = d * rd_i8(q_off + l);
        }
      } else if (ty == 14u) {
        let g = k_blk * 2u + half;
        let sb = g >> 4u; let gg = g & 15u; let bo = r0 + sb * 210u;
        let d = rd_f16(bo + 208u); let fs = d * rd_i8(bo + 192u + gg);
        let n = gg >> 3u; let lg = gg & 7u;
        let qh_off = bo + 128u + n * 32u + (lg & 1u) * 16u;
        let ql_off = bo + n * 64u + (lg & 1u) * 16u + ((lg >> 1u) & 1u) * 32u;
        let q_hi = (lg >> 2u) != 0u; let h_sh = (lg >> 1u) * 2u;
        for (var l = 0u; l < 16u; l += 1u) {
          let ql = rd_u8(ql_off + l); let qh = rd_u8(qh_off + l);
          let lo4 = select(ql & 0xFu, ql >> 4u, q_hi); let hi2 = ((qh >> h_sh) & 3u) << 4u;
          ws[w_base + l] = fs * (f32(lo4 | hi2) - 32.0);
        }
      } else if (ty == 1u) {
        for (var l = 0u; l < 16u; l += 1u) {
          let cc = k0 + half * 16u + l;
          ws[w_base + l] = select(0.0, rd_f16(r0 + cc * 2u), cc < cols);
        }
      } else {
        for (var l = 0u; l < 16u; l += 1u) {
          let cc = k0 + half * 16u + l;
          ws[w_base + l] = select(0.0, rd_f32(r0 + cc * 4u), cc < cols);
        }
      }
    } else {
      for (var l = 0u; l < 16u; l += 1u) { ws[w_base + l] = 0.0; }
    }

    if (tok < bsz) {
      let x_src = p.u4 + tok * cols + k0 + half * 16u;
      for (var l = 0u; l < 16u; l += 1u) {
        let cc = k0 + half * 16u + l;
        xs[w_base + l] = select(0.0, a[x_src + l], cc < cols);
      }
    } else {
      for (var l = 0u; l < 16u; l += 1u) { xs[w_base + l] = 0.0; }
    }

    workgroupBarrier();

    for (var kk = 0u; kk < 32u; kk += 1u) {
      let bv = vec4<f32>(
        xs[tc * 33u + kk],
        xs[(tc + 1u) * 33u + kk],
        xs[(tc + 2u) * 33u + kk],
        xs[(tc + 3u) * 33u + kk]
      );
      c0 += ws[tr * 33u + kk] * bv;
      c1 += ws[(tr + 1u) * 33u + kk] * bv;
      c2 += ws[(tr + 2u) * 33u + kk] * bv;
      c3 += ws[(tr + 3u) * 33u + kk] * bv;
    }

    workgroupBarrier();
  }

  for (var j = 0u; j < 4u; j += 1u) {
    let bt = b0_tile + tc + j;
    if (bt < bsz) {
      let dst = p.u5 + bt * rows + r0_tile + tr;
      if (r0_tile + tr < rows) { out[dst] = c0[j]; }
      if (r0_tile + tr + 1u < rows) { out[dst + 1u] = c1[j]; }
      if (r0_tile + tr + 2u < rows) { out[dst + 2u] = c2[j]; }
      if (r0_tile + tr + 3u < rows) { out[dst + 3u] = c3[j]; }
    }
  }
}

// --- Fast single-token decode matmul (8 rows per workgroup, 8 threads per row):
// p.u0=ty, p.u1=cols, p.u2=rows, p.u3=row_bytes, p.u4=x_off, p.u5=out_off ---
@compute @workgroup_size(64)
fn k_matmul_vec(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  let r_local = tid >> 3u;
  let t_local = tid & 7u;
  let r = (wg.x + wg.y * 65535u) * 8u + r_local;
  let rows = p.u2;
  let ty = p.u0;
  let cols = p.u1;
  let xo = p.u4;
  var acc = 0.0;

  if (r < rows) {
    let r0 = r * p.u3;
    if (ty == 12u) {
      let n_grp = cols / 32u;
      for (var grp = t_local; grp < n_grp; grp += 8u) {
        let sb = grp >> 3u; let j = grp & 7u; let bo = r0 + sb * 144u;
        let wbo = bo >> 2u;
        let dm = unpack2x16float(w[wbo]);
        var sc_u: u32; var mn_u: u32;
        let s0 = w[wbo + 1u]; let s1 = w[wbo + 2u];
        if (j < 4u) {
          let shb = j * 8u;
          sc_u = (s0 >> shb) & 63u;
          mn_u = (s1 >> shb) & 63u;
        } else {
          let s2 = w[wbo + 3u];
          let shb = (j - 4u) * 8u;
          let b8 = (s2 >> shb) & 0xFFu;
          sc_u = (b8 & 0xFu) | (((s0 >> (shb + 6u)) & 3u) << 4u);
          mn_u = (b8 >> 4u) | (((s1 >> (shb + 6u)) & 3u) << 4u);
        }
        let fs = dm.x * f32(sc_u); let fm = dm.y * f32(mn_u);
        let jj = j >> 1u; let sh = (j & 1u) * 4u;
        let qbase = wbo + 4u + jj * 8u;
        let x0 = xo + grp * 32u;
        var s = 0.0; var sx = 0.0;
        for (var lw = 0u; lw < 8u; lw += 1u) {
          let qw = w[qbase + lw];
          let l = lw * 4u;
          let qv = vec4<f32>(
            f32((qw >> sh) & 0xFu),
            f32((qw >> (8u + sh)) & 0xFu),
            f32((qw >> (16u + sh)) & 0xFu),
            f32((qw >> (24u + sh)) & 0xFu)
          );
          let xv = vec4<f32>(a[x0 + l], a[x0 + l + 1u], a[x0 + l + 2u], a[x0 + l + 3u]);
          s += dot(qv, xv);
          sx += xv.x + xv.y + xv.z + xv.w;
        }
        acc += fs * s - fm * sx;
      }
    } else if (ty == 8u) {
      let n_blk = cols / 32u;
      for (var blk = t_local; blk < n_blk; blk += 8u) {
        let bo = r0 + blk * 34u;
        let d = rd_f16(bo);
        var s = 0.0;
        let x0 = xo + blk * 32u;
        for (var i = 0u; i < 32u; i += 1u) { s += rd_i8(bo + 2u + i) * a[x0 + i]; }
        acc += d * s;
      }
    } else if (ty == 14u) {
      let n_g = cols / 16u;
      for (var g = t_local; g < n_g; g += 8u) {
        let sb = g >> 4u; let gg = g & 15u; let bo = r0 + sb * 210u;
        let d = rd_f16(bo + 208u); let fs = d * rd_i8(bo + 192u + gg);
        let n = gg >> 3u; let lg = gg & 7u;
        let qh_off = bo + 128u + n * 32u + (lg & 1u) * 16u;
        let ql_off = bo + n * 64u + (lg & 1u) * 16u + ((lg >> 1u) & 1u) * 32u;
        let q_hi = (lg >> 2u) != 0u; let h_sh = (lg >> 1u) * 2u; let x0 = xo + g * 16u;
        var s = 0.0;
        for (var l = 0u; l < 16u; l += 1u) {
          let ql = rd_u8(ql_off + l); let qh = rd_u8(qh_off + l);
          let lo4 = select(ql & 0xFu, ql >> 4u, q_hi); let hi2 = ((qh >> h_sh) & 3u) << 4u;
          s += (f32(lo4 | hi2) - 32.0) * a[x0 + l];
        }
        acc += fs * s;
      }
    } else if (ty == 1u) {
      for (var i = t_local; i < cols; i += 8u) { acc += rd_f16(r0 + i * 2u) * a[xo + i]; }
    } else {
      for (var i = t_local; i < cols; i += 8u) { acc += rd_f32(r0 + i * 4u) * a[xo + i]; }
    }
  }

  smem[tid] = acc;
  workgroupBarrier();
  if (t_local < 4u) { smem[tid] += smem[tid + 4u]; }
  workgroupBarrier();
  if (t_local < 2u) { smem[tid] += smem[tid + 2u]; }
  workgroupBarrier();
  if (t_local == 0u && r < rows) {
    out[p.u5 + r] = smem[tid] + smem[tid + 1u];
  }
}

// --- Add bias: p.u0=dim, p.u1=bias_off, p.u2=out_off, p.u3=total ---
@compute @workgroup_size(64)
fn k_add_bias(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= p.u3) { return; }
  out[p.u2 + idx] += b_buf[p.u1 + (idx % p.u0)];
}

// --- RoPE: p.u0=dim_total, p.u1=hd, p.u2=neox, p.u3=p0, p.u4=rope_off, p.u5=out_off, p.u6=bsz ---
@compute @workgroup_size(64)
fn k_rope(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  let half_total = p.u6 * (p.u0 / 2u);
  if (idx >= half_total) { return; }
  let half = p.u1 / 2u;
  let b = idx / (p.u0 / 2u);
  let rem = idx % (p.u0 / 2u);
  let h = rem / half;
  let i = rem % half;
  let pos = p.u3 + b;
  let th = f32(pos) * b_buf[p.u4 + i];
  let s = sin(th);
  let c = cos(th);
  let base = p.u5 + b * p.u0 + h * p.u1;
  let ia = select(base + 2u * i, base + i, p.u2 != 0u);
  let ib = select(base + 2u * i + 1u, base + i + half, p.u2 != 0u);
  let x0 = out[ia];
  let x1 = out[ib];
  out[ia] = x0 * c - x1 * s;
  out[ib] = x0 * s + x1 * c;
}

// --- Store K/V into symmetric int8-packed cache (1 f32 scale + hd/4 u32s per head):
// p.u0=n_kv_heads, p.u1=hd, p.u2=lbase_u32, p.u3=p0, p.u4=head_stride_u32, p.u5=kv_stride_u32 ---
@compute @workgroup_size(64)
fn k_kv_store(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  let kvh = wg.x;
  let b = wg.y;
  let hd = p.u1;
  let src_base = (b * p.u0 + kvh) * hd;
  let dst = p.u2 + (p.u3 + b) * p.u5 + kvh * p.u4;

  var km = 0.0;
  var vm = 0.0;
  for (var i = tid; i < hd; i += 64u) {
    km = max(km, abs(a[src_base + i]));
    vm = max(vm, abs(b_buf[src_base + i]));
  }
  let k_absmax = reduce_max(tid, km);
  let v_absmax = reduce_max(tid, vm);
  if (tid == 0u) {
    kc[dst] = bitcast<u32>(k_absmax);
    vc[dst] = bitcast<u32>(v_absmax);
  }
  let k_inv = select(1.0 / k_absmax, 0.0, k_absmax == 0.0);
  let v_inv = select(1.0 / v_absmax, 0.0, v_absmax == 0.0);
  let q_words = hd >> 2u;
  for (var j = tid; j < q_words; j += 64u) {
    let o = src_base + 4u * j;
    kc[dst + 1u + j] = pack4x8snorm(vec4<f32>(a[o], a[o + 1u], a[o + 2u], a[o + 3u]) * k_inv);
    vc[dst + 1u + j] = pack4x8snorm(vec4<f32>(b_buf[o], b_buf[o + 1u], b_buf[o + 2u], b_buf[o + 3u]) * v_inv);
  }
}

// --- Attention: p.u0=nh, p.u1=group, p.u2=hd, p.u3=kv_stride_u32, p.u4=p0, p.u5=lbase_u32, p.u6=ctx, p.u7=scores_off, p.f0=scale ---
// a = q (offset 0), out = att_out (0..bsz*q_dim) + scores (scores_off..)
@compute @workgroup_size(64)
fn k_attn(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  let h = wg.x;
  let b = wg.y;
  let nh = p.u0;
  let hd = p.u2;
  let kvh = h / p.u1;
  let n = p.u4 + b + 1u;
  let q_base = (b * nh + h) * hd;
  let head_stride = 1u + (hd >> 2u);
  let q_words = hd >> 2u;
  let sc_base = p.u7 + (b * nh + h) * p.u6;

  var mx = -1e30;
  for (var t = tid; t < n; t += 64u) {
    let k_base = p.u5 + t * p.u3 + kvh * head_stride;
    let k_scale = bitcast<f32>(kc[k_base]);
    var s = 0.0;
    for (var j = 0u; j < q_words; j += 1u) {
      let kv4 = unpack4x8snorm(kc[k_base + 1u + j]);
      let q4 = vec4<f32>(a[q_base + 4u * j], a[q_base + 4u * j + 1u], a[q_base + 4u * j + 2u], a[q_base + 4u * j + 3u]);
      s += dot(q4, kv4);
    }
    s *= k_scale * p.f0;
    out[sc_base + t] = s;
    mx = max(mx, s);
  }
  mx = reduce_max(tid, mx);

  var sum = 0.0;
  for (var t = tid; t < n; t += 64u) {
    let e = exp(out[sc_base + t] - mx);
    out[sc_base + t] = e;
    sum += e;
  }
  let inv = 1.0 / reduce_sum(tid, sum);

  for (var i = tid; i < hd; i += 64u) {
    var acc = 0.0;
    let j = i >> 2u;
    let lane = i & 3u;
    for (var t = 0u; t < n; t += 1u) {
      let v_base = p.u5 + t * p.u3 + kvh * head_stride;
      let v_scale = bitcast<f32>(vc[v_base]);
      let v4 = unpack4x8snorm(vc[v_base + 1u + j]);
      acc += (out[sc_base + t] * inv) * (v4[lane] * v_scale);
    }
    out[(b * nh + h) * hd + i] = acc;
  }
}

// --- SwiGLU: out = silu(out) * a, p.u0=n ---
@compute @workgroup_size(64)
fn k_swiglu(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= p.u0) { return; }
  let g = out[i];
  out[i] = (g / (1.0 + exp(-g))) * a[i];
}

// --- Residual Add: out += a, p.u0=n ---
@compute @workgroup_size(64)
fn k_add(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= p.u0) { return; }
  out[i] += a[i];
}
`;

function rowBytes(ty, cols) {
  const tbl = { 0: [1, 4], 1: [1, 2], 2: [32, 18], 3: [32, 20], 6: [32, 22], 7: [32, 24], 8: [32, 34], 10: [256, 84], 11: [256, 110], 12: [256, 144], 14: [256, 210] };
  const [be, bb] = tbl[ty];
  return (cols / be) * bb;
}

export class GpuRunner {
  static async openDevice(weights) {
    if (!navigator.gpu) throw new Error('navigator.gpu unavailable');
    const bad = weights.find((w) => !SUPPORTED_QUANTS.has(w.ty));
    if (bad) throw new Error(`quant type ${bad.ty} not supported on WebGPU`);
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) throw new Error('no WebGPU adapter');
    const maxWeight = Math.max(...weights.map((w) => w.len));
    if (maxWeight > adapter.limits.maxStorageBufferBindingSize || maxWeight > adapter.limits.maxBufferSize) {
      throw new Error(`tensor ${maxWeight >> 20} MB exceeds adapter limit`);
    }
    return adapter.requestDevice({
      requiredLimits: {
        maxBufferSize: Math.min(adapter.limits.maxBufferSize, Math.max(256 << 20, maxWeight + (16 << 20))),
        maxStorageBufferBindingSize: Math.min(adapter.limits.maxStorageBufferBindingSize, Math.max(128 << 20, maxWeight + 4096)),
      },
    });
  }

  static async create(manifest, memBytes) {
    const weights = [manifest.embd, manifest.output];
    for (const l of manifest.layers) weights.push(l.wq, l.wk, l.wv, l.wo, l.w_gate, l.w_up, l.w_down);
    const device = await GpuRunner.openDevice(weights);
    return new GpuRunner(device, manifest, memBytes);
  }

  /** Stream weights directly from Blob into GPUBuffers in parallel (no WASM weight copy). */
  static async createDirect(manifest, memBytes, weightSpecs, blob, onProgress) {
    const device = await GpuRunner.openDevice(weightSpecs);
    const runner = new GpuRunner(device, manifest, memBytes, true);
    const byName = new Map();
    let loaded = 0;
    let last = 0;
    const queue = [...weightSpecs];
    const worker = async () => {
      while (queue.length) {
        const w = queue.shift();
        const padded = (w.len + 3) & ~3;
        const buf = runner.#buf(padded, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
        const ab = await blob.slice(w.offset, w.offset + w.len).arrayBuffer();
        if (w.len === padded) {
          device.queue.writeBuffer(buf, 0, ab);
        } else {
          const tmp = new Uint8Array(padded);
          tmp.set(new Uint8Array(ab));
          device.queue.writeBuffer(buf, 0, tmp);
        }
        byName.set(w.name, { ...w, buf, rb: rowBytes(w.ty, w.cols) });
        loaded += w.len;
        if (loaded - last > 32 << 20) {
          last = loaded;
          onProgress?.(loaded, blob.size);
        }
      }
    };
    await Promise.all(Array.from({ length: 6 }, worker));
    onProgress?.(blob.size, blob.size);
    runner.embd = byName.get('token_embd.weight');
    runner.output = byName.get('output.weight') || runner.embd;
    runner.layers = runner.layers.map((l, i) => ({
      ...l,
      wq: byName.get(`blk.${i}.attn_q.weight`),
      wk: byName.get(`blk.${i}.attn_k.weight`),
      wv: byName.get(`blk.${i}.attn_v.weight`),
      wo: byName.get(`blk.${i}.attn_output.weight`),
      w_gate: byName.get(`blk.${i}.ffn_gate.weight`),
      w_up: byName.get(`blk.${i}.ffn_up.weight`),
      w_down: byName.get(`blk.${i}.ffn_down.weight`),
    }));
    return runner;
  }

  constructor(device, manifest, memBytes, direct = false) {
    this.device = device;
    this.m = manifest;
    this.cfg = manifest.cfg;
    this.bufs = [];
    device.lost.then((info) => {
      this.lostReason = info.message || info.reason || 'WebGPU device lost';
    });

    const mod = device.createShaderModule({ code: SHADER });
    this.bgl = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform', hasDynamicOffset: true } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 6, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
      ],
    });
    const layout = device.createPipelineLayout({ bindGroupLayouts: [this.bgl] });
    const pipe = (entry) => device.createComputePipeline({ layout, compute: { module: mod, entryPoint: entry } });
    this.p = {
      embed: pipe('k_embed'),
      rmsnorm: pipe('k_rmsnorm'),
      matmul: pipe('k_matmul'),
      matmulTile: pipe('k_matmul_tile'),
      matmulVec: pipe('k_matmul_vec'),
      addBias: pipe('k_add_bias'),
      rope: pipe('k_rope'),
      kvStore: pipe('k_kv_store'),
      attn: pipe('k_attn'),
      swiglu: pipe('k_swiglu'),
      add: pipe('k_add'),
    };

    const upWeight = (w) => {
      const padded = (w.len + 3) & ~3;
      const buf = this.#buf(padded, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
      const src = new Uint8Array(padded);
      src.set(memBytes.subarray(w.ptr, w.ptr + w.len));
      device.queue.writeBuffer(buf, 0, src);
      return { ...w, buf, rb: rowBytes(w.ty, w.cols) };
    };
    if (!direct) {
      this.embd = upWeight(manifest.embd);
      this.output = manifest.output.ptr === manifest.embd.ptr ? this.embd : upWeight(manifest.output);
    }

    const fvecs = [];
    let fOff = 0;
    const regF = (v) => {
      if (!v) return -1;
      const o = fOff;
      fvecs.push({ ptr: v.ptr, len: v.len, off: o });
      fOff += v.len;
      return o;
    };
    this.outNormOff = regF(manifest.out_norm);
    this.ropeInvOff = regF(manifest.rope_inv);
    this.layers = manifest.layers.map((l) => ({
      attnNorm: regF(l.attn_norm),
      ffnNorm: regF(l.ffn_norm),
      bq: regF(l.bq),
      bk: regF(l.bk),
      bv: regF(l.bv),
      qNorm: regF(l.q_norm),
      kNorm: regF(l.k_norm),
      ...(direct ? {} : {
        wq: upWeight(l.wq),
        wk: upWeight(l.wk),
        wv: upWeight(l.wv),
        wo: upWeight(l.wo),
        w_gate: upWeight(l.w_gate),
        w_up: upWeight(l.w_up),
        w_down: upWeight(l.w_down),
      }),
    }));

    this.fbuf = this.#buf(Math.max(4, fOff * 4), GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
    const fAll = new Float32Array(Math.max(1, fOff));
    const memF = new Float32Array(memBytes.buffer);
    for (const fv of fvecs) fAll.set(memF.subarray(fv.ptr >> 2, (fv.ptr >> 2) + fv.len), fv.off);
    device.queue.writeBuffer(this.fbuf, 0, fAll);

    const c = this.cfg;
    const headStride = 1 + (c.head_dim >> 2);
    const kvStride = c.n_kv_heads * headStride;
    const kvBytes = Math.max(4, c.n_layers * c.ctx * kvStride * 4);
    this.kc = this.#buf(kvBytes, GPUBufferUsage.STORAGE);
    this.vc = this.#buf(kvBytes, GPUBufferUsage.STORAGE);
    this.logitsBuf = this.#buf(c.vocab * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
    this.readback = this.#buf(c.vocab * 4, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);

    this.maxSlots = Math.max(1024, c.n_layers * 28 + 64);
    this.dynBuf = this.#buf(this.maxSlots * DYN_STRIDE, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
    this.dynU32 = new Uint32Array((this.maxSlots * DYN_STRIDE) / 4);
    this.dynF32 = new Float32Array(this.dynU32.buffer);
    this.dummyU32 = this.#buf(16, GPUBufferUsage.STORAGE);
    this.dummyF32 = this.#buf(16, GPUBufferUsage.STORAGE);

    this.maxBsz = 0;
    this.#ensureBatch(32);
    this.bgCache = new Map();
  }

  #buf(size, usage) {
    const b = this.device.createBuffer({ size, usage });
    b._id = this.bufs.length;
    this.bufs.push(b);
    return b;
  }

  #ensureBatch(bsz) {
    if (bsz <= this.maxBsz) return;
    this.maxBsz = bsz;
    const c = this.cfg;
    const needSlots = c.n_layers * 20 + bsz + 64;
    if (needSlots > this.maxSlots) {
      this.maxSlots = needSlots;
      this.dynBuf = this.#buf(this.maxSlots * DYN_STRIDE, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
      this.dynU32 = new Uint32Array((this.maxSlots * DYN_STRIDE) / 4);
      this.dynF32 = new Float32Array(this.dynU32.buffer);
    }
    const qDim = c.n_heads * c.head_dim;
    const kvDim = c.n_kv_heads * c.head_dim;
    const S = GPUBufferUsage.STORAGE;
    this.x = this.#buf(bsz * c.dim * 4, S);
    this.xb = this.#buf(bsz * Math.max(c.dim, c.ffn_dim) * 4, S);
    this.q = this.#buf(bsz * qDim * 4, S);
    this.kk = this.#buf(bsz * kvDim * 4, S);
    this.vv = this.#buf(bsz * kvDim * 4, S);
    this.att = this.#buf((bsz * qDim + bsz * c.n_heads * c.ctx) * 4, S);
    this.proj = this.#buf(bsz * c.dim * 4, S);
    this.gate = this.#buf(bsz * c.ffn_dim * 4, S);
    this.up = this.#buf(bsz * c.ffn_dim * 4, S);
    this.bgCache?.clear();
  }

  #bg(w, a, b, out) {
    const key = `${w._id}:${a._id}:${b._id}:${out._id}`;
    let bg = this.bgCache.get(key);
    if (!bg) {
      bg = this.device.createBindGroup({
        layout: this.bgl,
        entries: [
          { binding: 0, resource: { buffer: this.dynBuf, size: DYN_STRIDE } },
          { binding: 1, resource: { buffer: w } },
          { binding: 2, resource: { buffer: a } },
          { binding: 3, resource: { buffer: b } },
          { binding: 4, resource: { buffer: out } },
          { binding: 5, resource: { buffer: this.kc } },
          { binding: 6, resource: { buffer: this.vc } },
        ],
      });
      this.bgCache.set(key, bg);
    }
    return bg;
  }

  async forward(toks, p0, wantLogits) {
    const c = this.cfg;
    const bsz = toks.length;
    this.#ensureBatch(bsz);
    const qDim = c.n_heads * c.head_dim;
    const kvDim = c.n_kv_heads * c.head_dim;
    const headStride = 1 + (c.head_dim >> 2);
    const kvStride = c.n_kv_heads * headStride;
    const group = c.n_heads / c.n_kv_heads;
    const scale = 1.0 / Math.sqrt(c.head_dim);

    let slot = 0;
    const push = (u0 = 0, u1 = 0, u2 = 0, u3 = 0, u4 = 0, u5 = 0, u6 = 0, u7 = 0, f0 = 0) => {
      const o = (slot * DYN_STRIDE) / 4;
      this.dynU32[o] = u0; this.dynU32[o + 1] = u1; this.dynU32[o + 2] = u2; this.dynU32[o + 3] = u3;
      this.dynU32[o + 4] = u4; this.dynU32[o + 5] = u5; this.dynU32[o + 6] = u6; this.dynU32[o + 7] = u7;
      this.dynF32[o + 8] = f0;
      return slot++ * DYN_STRIDE;
    };

    const enc = this.device.createCommandEncoder();
    const pass = enc.beginComputePass();
    const run = (pipe, w, a, b, out, off, gx, gy = 1, gz = 1) => {
      pass.setPipeline(pipe);
      pass.setBindGroup(0, this.#bg(w, a, b, out), [off]);
      pass.dispatchWorkgroups(gx, gy, gz);
    };
    const matmul = (w, a, out, xOff = 0, outOff = 0) => {
      if (bsz === 1 && (w.ty === 0 || w.ty === 1 || w.ty === 8 || w.ty === 12 || w.ty === 14)) {
        const wgRows = Math.ceil(w.rows / 8);
        const gx = Math.min(wgRows, 65535);
        const gy = Math.ceil(wgRows / 65535);
        run(this.p.matmulVec, w.buf, a, this.dummyF32, out, push(w.ty, w.cols, w.rows, w.rb, xOff, outOff, 1), gx, gy, 1);
        return;
      }
      if (bsz >= 8 && (w.ty === 0 || w.ty === 1 || w.ty === 8 || w.ty === 12 || w.ty === 14)) {
        const gx = Math.ceil(w.rows / 32);
        const gz = Math.ceil(bsz / 32);
        run(this.p.matmulTile, w.buf, a, this.dummyF32, out, push(w.ty, w.cols, w.rows, w.rb, xOff, outOff, bsz), gx, 1, gz);
        return;
      }
      const gx = Math.min(w.rows, 65535);
      const gy = Math.ceil(w.rows / 65535);
      const gz = bsz === 1 ? 1 : Math.ceil(bsz / 8);
      run(this.p.matmul, w.buf, a, this.dummyF32, out, push(w.ty, w.cols, w.rows, w.rb, xOff, outOff, bsz), gx, gy, gz);
    };

    for (let b = 0; b < bsz; b++) {
      const t = Math.min(toks[b], c.vocab - 1);
      run(this.p.embed, this.embd.buf, this.dummyF32, this.dummyF32, this.x, push(this.embd.ty, c.dim, this.embd.rb, t, b * c.dim), 1);
    }

    for (let li = 0; li < c.n_layers; li++) {
      const l = this.layers[li];
      run(this.p.rmsnorm, this.dummyU32, this.x, this.fbuf, this.xb, push(c.dim, 0, l.attnNorm, 0, 0, c.dim, 0, 0, c.eps), bsz);
      matmul(l.wq, this.xb, this.q);
      matmul(l.wk, this.xb, this.kk);
      matmul(l.wv, this.xb, this.vv);
      if (l.bq >= 0) run(this.p.addBias, this.dummyU32, this.dummyF32, this.fbuf, this.q, push(qDim, l.bq, 0, bsz * qDim), Math.ceil((bsz * qDim) / 64));
      if (l.bk >= 0) run(this.p.addBias, this.dummyU32, this.dummyF32, this.fbuf, this.kk, push(kvDim, l.bk, 0, bsz * kvDim), Math.ceil((bsz * kvDim) / 64));
      if (l.bv >= 0) run(this.p.addBias, this.dummyU32, this.dummyF32, this.fbuf, this.vv, push(kvDim, l.bv, 0, bsz * kvDim), Math.ceil((bsz * kvDim) / 64));
      if (l.qNorm >= 0) run(this.p.rmsnorm, this.dummyU32, this.dummyF32, this.fbuf, this.q, push(c.head_dim, 0, l.qNorm, 0, 1, c.head_dim, 0, 0, c.eps), bsz * c.n_heads);
      if (l.kNorm >= 0) run(this.p.rmsnorm, this.dummyU32, this.dummyF32, this.fbuf, this.kk, push(c.head_dim, 0, l.kNorm, 0, 1, c.head_dim, 0, 0, c.eps), bsz * c.n_kv_heads);

      run(this.p.rope, this.dummyU32, this.dummyF32, this.fbuf, this.q, push(qDim, c.head_dim, c.neox ? 1 : 0, p0, this.ropeInvOff, 0, bsz), Math.ceil((bsz * qDim / 2) / 64));
      run(this.p.rope, this.dummyU32, this.dummyF32, this.fbuf, this.kk, push(kvDim, c.head_dim, c.neox ? 1 : 0, p0, this.ropeInvOff, 0, bsz), Math.ceil((bsz * kvDim / 2) / 64));

      const lbase = li * c.ctx * kvStride;
      run(this.p.kvStore, this.dummyU32, this.kk, this.vv, this.dummyF32, push(c.n_kv_heads, c.head_dim, lbase, p0, headStride, kvStride), c.n_kv_heads, bsz);
      run(this.p.attn, this.dummyU32, this.q, this.dummyF32, this.att, push(c.n_heads, group, c.head_dim, kvStride, p0, lbase, c.ctx, bsz * qDim, scale), c.n_heads, bsz);

      matmul(l.wo, this.att, this.proj);
      run(this.p.add, this.dummyU32, this.proj, this.dummyF32, this.x, push(bsz * c.dim), Math.ceil((bsz * c.dim) / 64));

      run(this.p.rmsnorm, this.dummyU32, this.x, this.fbuf, this.xb, push(c.dim, 0, l.ffnNorm, 0, 0, c.dim, 0, 0, c.eps), bsz);
      matmul(l.w_gate, this.xb, this.gate);
      matmul(l.w_up, this.xb, this.up);
      run(this.p.swiglu, this.dummyU32, this.up, this.dummyF32, this.gate, push(bsz * c.ffn_dim), Math.ceil((bsz * c.ffn_dim) / 64));
      matmul(l.w_down, this.gate, this.proj);
      run(this.p.add, this.dummyU32, this.proj, this.dummyF32, this.x, push(bsz * c.dim), Math.ceil((bsz * c.dim) / 64));
    }

    if (wantLogits) {
      run(this.p.rmsnorm, this.dummyU32, this.x, this.fbuf, this.xb, push(c.dim, (bsz - 1) * c.dim, this.outNormOff, 0, 0, c.dim, 0, 0, c.eps), 1);
      const o = this.output;
      if (o.ty === 0 || o.ty === 1 || o.ty === 8 || o.ty === 12 || o.ty === 14) {
        const wgRows = Math.ceil(o.rows / 8);
        run(this.p.matmulVec, o.buf, this.xb, this.dummyF32, this.logitsBuf, push(o.ty, o.cols, o.rows, o.rb, 0, 0, 1), Math.min(wgRows, 65535), Math.ceil(wgRows / 65535), 1);
      } else {
        run(this.p.matmul, o.buf, this.xb, this.dummyF32, this.logitsBuf, push(o.ty, o.cols, o.rows, o.rb, 0, 0, 1), Math.min(o.rows, 65535), Math.ceil(o.rows / 65535), 1);
      }
    }
    pass.end();

    if (wantLogits) enc.copyBufferToBuffer(this.logitsBuf, 0, this.readback, 0, c.vocab * 4);
    this.device.queue.writeBuffer(this.dynBuf, 0, this.dynU32, 0, (slot * DYN_STRIDE) / 4);
    this.device.queue.submit([enc.finish()]);

    if (!wantLogits) {
      if (this.lostReason) throw new Error(this.lostReason);
      await this.device.queue.onSubmittedWorkDone();
      return null;
    }
    if (this.lostReason) throw new Error(this.lostReason);
    await this.readback.mapAsync(GPUMapMode.READ);
    const logits = new Float32Array(this.readback.getMappedRange()).slice();
    this.readback.unmap();
    return logits;
  }

  destroy() {
    for (const b of this.bufs) b.destroy();
    this.bufs.length = 0;
    this.device.destroy();
  }
}

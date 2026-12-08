//! Minimal GGUF (v2/v3) parser. Borrows tensor data from the model byte buffer.

use std::collections::HashMap;

#[derive(Debug, Clone)]
pub enum Meta {
    U(u64),
    I(i64),
    F(f64),
    Bool(bool),
    Str(String),
    Arr(Vec<Meta>),
}

impl Meta {
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Meta::U(v) => Some(*v),
            Meta::I(v) if *v >= 0 => Some(*v as u64),
            Meta::F(v) => Some(*v as u64),
            Meta::Bool(b) => Some(*b as u64),
            _ => None,
        }
    }
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Meta::U(v) => Some(*v as f64),
            Meta::I(v) => Some(*v as f64),
            Meta::F(v) => Some(*v),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Meta::Str(s) => Some(s),
            _ => None,
        }
    }
    pub fn as_arr(&self) -> Option<&[Meta]> {
        match self {
            Meta::Arr(a) => Some(a),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub dims: Vec<u64>,
    pub ty: u32,
    pub offset: u64, // absolute offset in file
    pub nbytes: usize,
}

pub struct Gguf {
    pub meta: HashMap<String, Meta>,
    pub tensors: HashMap<String, TensorInfo>,
}

struct Rd<'a> {
    b: &'a [u8],
    p: usize,
}

impl<'a> Rd<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.p + n > self.b.len() {
            return Err("unexpected end of GGUF header (file truncated?)".into());
        }
        let s = &self.b[self.p..self.p + n];
        self.p += n;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> Result<u16, String> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn string(&mut self) -> Result<String, String> {
        let n = self.u64()? as usize;
        let s = self.take(n)?;
        Ok(String::from_utf8_lossy(s).into_owned())
    }
    fn value(&mut self, ty: u32) -> Result<Meta, String> {
        Ok(match ty {
            0 => Meta::U(self.u8()? as u64),
            1 => Meta::I(self.u8()? as i8 as i64),
            2 => Meta::U(self.u16()? as u64),
            3 => Meta::I(self.u16()? as i16 as i64),
            4 => Meta::U(self.u32()? as u64),
            5 => Meta::I(self.u32()? as i32 as i64),
            6 => Meta::F(f32::from_bits(self.u32()?) as f64),
            7 => Meta::Bool(self.u8()? != 0),
            8 => Meta::Str(self.string()?),
            9 => {
                let ety = self.u32()?;
                let n = self.u64()? as usize;
                let mut v = Vec::with_capacity(n.min(1 << 20));
                for _ in 0..n {
                    v.push(self.value(ety)?);
                }
                Meta::Arr(v)
            }
            10 => Meta::U(self.u64()?),
            11 => Meta::I(self.u64()? as i64),
            12 => Meta::F(f64::from_bits(self.u64()?)),
            _ => return Err(format!("unknown GGUF metadata type {ty}")),
        })
    }
}

/// (block elements, block bytes) for a ggml type.
pub fn type_block(ty: u32) -> Option<(usize, usize)> {
    Some(match ty {
        0 => (1, 4),      // F32
        1 => (1, 2),      // F16
        2 => (32, 18),    // Q4_0
        3 => (32, 20),    // Q4_1
        6 => (32, 22),    // Q5_0
        7 => (32, 24),    // Q5_1
        8 => (32, 34),    // Q8_0
        10 => (256, 84),  // Q2_K
        11 => (256, 110), // Q3_K
        12 => (256, 144), // Q4_K
        13 => (256, 176), // Q5_K
        14 => (256, 210), // Q6_K
        30 => (1, 2),     // BF16
        _ => return None,
    })
}

pub fn type_name(ty: u32) -> &'static str {
    match ty {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        6 => "Q5_0",
        7 => "Q5_1",
        8 => "Q8_0",
        10 => "Q2_K",
        11 => "Q3_K",
        12 => "Q4_K",
        13 => "Q5_K",
        14 => "Q6_K",
        30 => "BF16",
        _ => "unsupported",
    }
}

impl Gguf {
    /// Parse header. `bytes` may be just a prefix of the file when only metadata is needed;
    /// tensor bounds are checked against `file_len`.
    pub fn parse(bytes: &[u8], file_len: u64) -> Result<Gguf, String> {
        let mut r = Rd { b: bytes, p: 0 };
        if r.take(4)? != b"GGUF" {
            return Err("not a GGUF file (bad magic)".into());
        }
        let ver = r.u32()?;
        if ver < 2 {
            return Err(format!("GGUF version {ver} not supported"));
        }
        let n_t = r.u64()? as usize;
        let n_kv = r.u64()? as usize;
        let mut meta = HashMap::new();
        for _ in 0..n_kv {
            let k = r.string()?;
            let ty = r.u32()?;
            let v = r.value(ty)?;
            meta.insert(k, v);
        }
        let mut infos = Vec::with_capacity(n_t);
        for _ in 0..n_t {
            let name = r.string()?;
            let nd = r.u32()? as usize;
            let mut dims = Vec::with_capacity(nd);
            for _ in 0..nd {
                dims.push(r.u64()?);
            }
            let ty = r.u32()?;
            let off = r.u64()?;
            infos.push((name, dims, ty, off));
        }
        let align = meta
            .get("general.alignment")
            .and_then(|m| m.as_u64())
            .unwrap_or(32) as usize;
        let data_start = ((r.p + align - 1) / align * align) as u64;
        let mut tensors = HashMap::new();
        for (name, dims, ty, off) in infos {
            let n: u64 = dims.iter().product();
            let nbytes = match type_block(ty) {
                Some((be, bb)) => (n as usize / be) * bb,
                None => 0,
            };
            let offset = data_start + off;
            if type_block(ty).is_some() && offset + (nbytes as u64) > file_len {
                return Err(format!("tensor {name} out of bounds (file truncated?)"));
            }
            tensors.insert(name, TensorInfo { dims, ty, offset, nbytes });
        }
        Ok(Gguf { meta, tensors })
    }

    pub fn get_u(&self, k: &str) -> Option<u64> {
        self.meta.get(k).and_then(|m| m.as_u64())
    }
    pub fn get_f(&self, k: &str) -> Option<f64> {
        self.meta.get(k).and_then(|m| m.as_f64())
    }
    pub fn get_s(&self, k: &str) -> Option<&str> {
        self.meta.get(k).and_then(|m| m.as_str())
    }
}

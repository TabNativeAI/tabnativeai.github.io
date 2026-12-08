//! PDF text extraction (no dependencies).
//!
//! Objects are found by scanning for `N G obj` (robust to broken or missing xref tables) plus
//! compressed object streams. Pages are walked from the catalog, content streams are decoded
//! (Flate/ASCIIHex/ASCII85) and interpreted for text operators, and glyph codes are mapped to
//! Unicode via ToUnicode CMaps or the font's simple encoding.

use crate::inflate::zlib_decompress;
use std::collections::{BTreeMap, HashMap};

const MAX_STREAM: usize = 64 << 20;

#[derive(Clone, Debug, PartialEq)]
pub enum Obj {
    Null,
    Bool(bool),
    Num(f64),
    Name(String),
    Str(Vec<u8>),
    Arr(Vec<Obj>),
    Dict(Dict),
    Ref(u32),
    Stream(Dict, Vec<u8>),
    Op(String), // keyword / content-stream operator
}
pub type Dict = BTreeMap<String, Obj>;

impl Obj {
    fn num(&self) -> Option<f64> {
        if let Obj::Num(n) = self { Some(*n) } else { None }
    }
    fn name(&self) -> Option<&str> {
        if let Obj::Name(n) = self { Some(n) } else { None }
    }
}

// ------------------------------------------------------------------------------------------
// Lexer / parser
// ------------------------------------------------------------------------------------------

fn is_ws(c: u8) -> bool {
    matches!(c, b' ' | b'\t' | b'\r' | b'\n' | b'\x0c' | 0)
}
fn is_delim(c: u8) -> bool {
    matches!(c, b'(' | b')' | b'<' | b'>' | b'[' | b']' | b'{' | b'}' | b'/' | b'%')
}

pub struct Lexer<'a> {
    pub d: &'a [u8],
    pub p: usize,
}

enum Tok {
    Obj(Obj),
    ArrOpen,
    ArrClose,
    DictOpen,
    DictClose,
}

impl<'a> Lexer<'a> {
    pub fn new(d: &'a [u8], p: usize) -> Self {
        Lexer { d, p }
    }
    fn skip_ws(&mut self) {
        while self.p < self.d.len() {
            let c = self.d[self.p];
            if is_ws(c) {
                self.p += 1;
            } else if c == b'%' {
                while self.p < self.d.len() && self.d[self.p] != b'\n' && self.d[self.p] != b'\r' {
                    self.p += 1;
                }
            } else {
                break;
            }
        }
    }
    fn word(&mut self) -> &'a [u8] {
        let s = self.p;
        while self.p < self.d.len() && !is_ws(self.d[self.p]) && !is_delim(self.d[self.p]) {
            self.p += 1;
        }
        &self.d[s..self.p]
    }
    fn tok(&mut self) -> Option<Tok> {
        self.skip_ws();
        let c = *self.d.get(self.p)?;
        Some(match c {
            b'[' => {
                self.p += 1;
                Tok::ArrOpen
            }
            b']' => {
                self.p += 1;
                Tok::ArrClose
            }
            b'<' if self.d.get(self.p + 1) == Some(&b'<') => {
                self.p += 2;
                Tok::DictOpen
            }
            b'>' if self.d.get(self.p + 1) == Some(&b'>') => {
                self.p += 2;
                Tok::DictClose
            }
            b'<' => {
                self.p += 1;
                let mut hex = Vec::new();
                while self.p < self.d.len() && self.d[self.p] != b'>' {
                    hex.push(self.d[self.p]);
                    self.p += 1;
                }
                self.p += 1;
                Tok::Obj(Obj::Str(unhex(&hex)))
            }
            b'(' => Tok::Obj(Obj::Str(self.literal())),
            b'/' => {
                self.p += 1;
                let w = self.word();
                Tok::Obj(Obj::Name(name_unescape(w)))
            }
            b')' | b'>' | b'{' | b'}' => {
                self.p += 1;
                Tok::Obj(Obj::Op((c as char).to_string()))
            }
            _ => {
                let w = self.word();
                if w.is_empty() {
                    self.p += 1;
                    return Some(Tok::Obj(Obj::Null));
                }
                let s = std::str::from_utf8(w).unwrap_or("");
                match s {
                    "true" => Tok::Obj(Obj::Bool(true)),
                    "false" => Tok::Obj(Obj::Bool(false)),
                    "null" => Tok::Obj(Obj::Null),
                    _ if s.starts_with(|c: char| c.is_ascii_digit() || c == '-' || c == '+' || c == '.') => match s.parse::<f64>() {
                        Ok(n) => Tok::Obj(Obj::Num(n)),
                        Err(_) => Tok::Obj(Obj::Num(0.0)), // malformed number (e.g. "--5"): treat as 0 like most readers
                    },
                    _ => Tok::Obj(Obj::Op(s.to_string())),
                }
            }
        })
    }
    fn literal(&mut self) -> Vec<u8> {
        self.p += 1; // (
        let mut out = Vec::new();
        let mut depth = 1;
        while self.p < self.d.len() {
            let c = self.d[self.p];
            self.p += 1;
            match c {
                b'\\' => {
                    let Some(&e) = self.d.get(self.p) else { break };
                    self.p += 1;
                    match e {
                        b'n' => out.push(b'\n'),
                        b'r' => out.push(b'\r'),
                        b't' => out.push(b'\t'),
                        b'b' => out.push(8),
                        b'f' => out.push(12),
                        b'\r' => {
                            if self.d.get(self.p) == Some(&b'\n') {
                                self.p += 1;
                            }
                        }
                        b'\n' => {}
                        b'0'..=b'7' => {
                            let mut v = (e - b'0') as u32;
                            for _ in 0..2 {
                                match self.d.get(self.p) {
                                    Some(&d @ b'0'..=b'7') => {
                                        v = v * 8 + (d - b'0') as u32;
                                        self.p += 1;
                                    }
                                    _ => break,
                                }
                            }
                            out.push(v as u8);
                        }
                        _ => out.push(e),
                    }
                }
                b'(' => {
                    depth += 1;
                    out.push(c);
                }
                b')' => {
                    depth -= 1;
                    if depth == 0 {
                        break;
                    }
                    out.push(c);
                }
                _ => out.push(c),
            }
        }
        out
    }

    /// Parse one object; `N G R` becomes a reference. Returns None at end of input.
    pub fn obj(&mut self) -> Option<Obj> {
        let t = self.tok()?;
        Some(match t {
            Tok::Obj(Obj::Num(n)) => {
                // lookahead for "G R"
                let save = self.p;
                if n >= 0.0 && n.fract() == 0.0 {
                    if let Some(Tok::Obj(Obj::Num(g))) = self.tok() {
                        if g.fract() == 0.0 {
                            if let Some(Tok::Obj(Obj::Op(r))) = self.tok() {
                                if r == "R" {
                                    return Some(Obj::Ref(n as u32));
                                }
                            }
                        }
                    }
                }
                self.p = save;
                Obj::Num(n)
            }
            Tok::Obj(o) => o,
            Tok::ArrOpen => {
                let mut v = Vec::new();
                loop {
                    self.skip_ws();
                    match self.d.get(self.p) {
                        None => break,
                        Some(b']') => {
                            self.p += 1;
                            break;
                        }
                        _ => match self.obj() {
                            Some(o) => v.push(o),
                            None => break,
                        },
                    }
                }
                Obj::Arr(v)
            }
            Tok::DictOpen => {
                let mut d = Dict::new();
                loop {
                    self.skip_ws();
                    if self.d.get(self.p..self.p + 2) == Some(b">>") {
                        self.p += 2;
                        break;
                    }
                    match self.obj() {
                        Some(Obj::Name(k)) => {
                            let v = self.obj().unwrap_or(Obj::Null);
                            d.insert(k, v);
                        }
                        Some(_) => continue,
                        None => break,
                    }
                }
                Obj::Dict(d)
            }
            Tok::ArrClose | Tok::DictClose => Obj::Null,
        })
    }
}

fn unhex(h: &[u8]) -> Vec<u8> {
    let digs: Vec<u8> = h
        .iter()
        .filter_map(|&c| (c as char).to_digit(16).map(|d| d as u8))
        .collect();
    digs.chunks(2).map(|p| (p[0] << 4) | p.get(1).copied().unwrap_or(0)).collect()
}

fn name_unescape(w: &[u8]) -> String {
    let mut out = Vec::new();
    let mut i = 0;
    while i < w.len() {
        if w[i] == b'#' && i + 2 < w.len() {
            let h = unhex(&w[i + 1..i + 3]);
            out.extend(h);
            i += 3;
        } else {
            out.push(w[i]);
            i += 1;
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

// ------------------------------------------------------------------------------------------
// Document
// ------------------------------------------------------------------------------------------

pub struct Doc {
    objs: HashMap<u32, Obj>,
}

fn find(h: &[u8], n: &[u8], from: usize) -> Option<usize> {
    if n.is_empty() || from >= h.len() {
        return None;
    }
    h[from..].windows(n.len()).position(|w| w == n).map(|p| p + from)
}

impl Doc {
    pub fn parse(d: &[u8]) -> Result<Doc, String> {
        if find(d, b"%PDF", 0).map_or(true, |p| p > 1024) {
            return Err("not a PDF file".into());
        }
        let mut objs: HashMap<u32, Obj> = HashMap::new();
        let mut lengths: Vec<(u32, usize, usize)> = Vec::new(); // obj, data start, provisional end
        let mut i = 0;
        while let Some(k) = find(d, b"obj", i) {
            i = k + 3;
            // must be "<num> <gen> obj" with a delimiter after
            if d.get(k + 3).map_or(false, |&c| !is_ws(c) && !is_delim(c)) {
                continue;
            }
            let Some((num, _)) = header_before(d, k) else { continue };
            let mut lx = Lexer::new(d, k + 3);
            let Some(o) = lx.obj() else { continue };
            lx.skip_ws();
            let o = if d[lx.p..].starts_with(b"stream") {
                let mut s = lx.p + 6;
                if d.get(s) == Some(&b'\r') {
                    s += 1;
                }
                if d.get(s) == Some(&b'\n') {
                    s += 1;
                }
                let dict = if let Obj::Dict(dd) = o { dd } else { Dict::new() };
                let direct = dict.get("Length").and_then(|l| l.num()).map(|n| n as usize);
                let end = match direct {
                    Some(n) if s + n <= d.len() && find(d, b"endstream", s + n).map_or(false, |e| e - (s + n) < 4) => s + n,
                    _ => {
                        let e = find(d, b"endstream", s).unwrap_or(d.len());
                        if direct.is_none() {
                            lengths.push((num, s, e));
                        }
                        trim_eol(d, s, e)
                    }
                };
                i = end;
                Obj::Stream(dict, d[s..end].to_vec())
            } else {
                o
            };
            objs.insert(num, o);
        }
        // streams whose /Length was an indirect reference: apply it now if it fits
        for (num, s, e) in lengths {
            if let Some(Obj::Stream(dict, data)) = objs.get(&num) {
                let len = match dict.get("Length") {
                    Some(Obj::Ref(r)) => objs.get(r).and_then(|o| o.num()).map(|n| n as usize),
                    _ => None,
                };
                if let Some(n) = len {
                    if s + n <= e && n <= data.len() {
                        let v = data[..n].to_vec();
                        let dict = dict.clone();
                        objs.insert(num, Obj::Stream(dict, v));
                    }
                }
            }
        }
        let mut doc = Doc { objs };
        doc.expand_object_streams();
        if find(d, b"/Encrypt", 0).is_some() {
            return Err("encrypted PDFs are not supported".into());
        }
        Ok(doc)
    }

    fn expand_object_streams(&mut self) {
        let streams: Vec<(Dict, Vec<u8>)> = self
            .objs
            .values()
            .filter_map(|o| match o {
                Obj::Stream(d, data) if d.get("Type").and_then(|t| t.name()) == Some("ObjStm") => Some((d.clone(), data.clone())),
                _ => None,
            })
            .collect();
        for (d, raw) in streams {
            let Ok(data) = decode_stream(&d, &raw) else { continue };
            let n = d.get("N").and_then(|v| v.num()).unwrap_or(0.0) as usize;
            let first = d.get("First").and_then(|v| v.num()).unwrap_or(0.0) as usize;
            let mut lx = Lexer::new(&data, 0);
            let mut hdr = Vec::new();
            for _ in 0..n {
                match (lx.obj(), lx.obj()) {
                    (Some(Obj::Num(a)), Some(Obj::Num(b))) => hdr.push((a as u32, b as usize)),
                    _ => break,
                }
            }
            for (num, off) in hdr {
                if first + off >= data.len() {
                    continue;
                }
                let mut l = Lexer::new(&data, first + off);
                if let Some(o) = l.obj() {
                    self.objs.entry(num).or_insert(o);
                }
            }
        }
    }

    pub fn get<'b>(&'b self, o: &'b Obj) -> &'b Obj {
        let mut cur = o;
        for _ in 0..16 {
            match cur {
                Obj::Ref(r) => cur = self.objs.get(r).unwrap_or(&Obj::Null),
                _ => return cur,
            }
        }
        &Obj::Null
    }
    fn dict<'b>(&'b self, o: Option<&'b Obj>) -> Option<&'b Dict> {
        match self.get(o?) {
            Obj::Dict(d) | Obj::Stream(d, _) => Some(d),
            _ => None,
        }
    }

    /// Pages in order, each with its (inherited) resources dictionary.
    fn pages(&self) -> Vec<(&Dict, Option<&Dict>)> {
        let mut out = Vec::new();
        let catalog = self.objs.values().find_map(|o| match o {
            Obj::Dict(d) if d.get("Type").and_then(|t| t.name()) == Some("Catalog") => Some(d),
            _ => None,
        });
        if let Some(root) = catalog.and_then(|c| self.dict(c.get("Pages"))) {
            self.walk(root, None, &mut out, 0);
        }
        if out.is_empty() {
            // no usable page tree: every page object in object-number order
            let mut nums: Vec<&u32> = self.objs.keys().collect();
            nums.sort();
            for n in nums {
                if let Obj::Dict(d) = &self.objs[n] {
                    if d.get("Type").and_then(|t| t.name()) == Some("Page") {
                        out.push((d, self.dict(d.get("Resources"))));
                    }
                }
            }
        }
        out
    }
    fn walk<'b>(&'b self, node: &'b Dict, res: Option<&'b Dict>, out: &mut Vec<(&'b Dict, Option<&'b Dict>)>, depth: usize) {
        if depth > 32 {
            return;
        }
        let res = self.dict(node.get("Resources")).or(res);
        match node.get("Type").and_then(|t| t.name()) {
            Some("Page") => out.push((node, res)),
            _ => {
                if let Obj::Arr(kids) = self.get(node.get("Kids").unwrap_or(&Obj::Null)) {
                    for k in kids {
                        if let Some(kd) = self.dict(Some(k)) {
                            self.walk(kd, res, out, depth + 1);
                        }
                    }
                }
            }
        }
    }

    fn stream_data(&self, o: &Obj) -> Vec<u8> {
        match self.get(o) {
            Obj::Stream(d, raw) => decode_stream(d, raw).unwrap_or_default(),
            Obj::Arr(parts) => {
                let mut v = Vec::new();
                for p in parts {
                    v.extend(self.stream_data(p));
                    v.push(b'\n');
                }
                v
            }
            _ => Vec::new(),
        }
    }

    fn font(&self, f: &Dict) -> Font {
        let sub = f.get("Subtype").and_then(|s| s.name()).unwrap_or("");
        let cmap = match self.get(f.get("ToUnicode").unwrap_or(&Obj::Null)) {
            o @ Obj::Stream(..) => Some(CMap::parse(&self.stream_data(o))),
            _ => None,
        };
        let mut enc: [Option<char>; 256] = [None; 256];
        for (i, e) in enc.iter_mut().enumerate() {
            *e = win_ansi(i as u8);
        }
        match self.get(f.get("Encoding").unwrap_or(&Obj::Null)) {
            Obj::Dict(ed) => {
                if let Some(Obj::Arr(diffs)) = ed.get("Differences").map(|d| self.get(d)) {
                    let mut code = 0usize;
                    for d in diffs {
                        match d {
                            Obj::Num(n) => code = *n as usize,
                            Obj::Name(g) => {
                                if code < 256 {
                                    enc[code] = glyph_char(g);
                                }
                                code += 1;
                            }
                            _ => {}
                        }
                    }
                }
            }
            _ => {}
        }
        let two_byte = sub == "Type0";
        Font { cmap, enc, two_byte }
    }
}

fn header_before(d: &[u8], k: usize) -> Option<(u32, u32)> {
    // walk back over "<ws><gen><ws><num><ws>"
    let mut p = k;
    let back_ws = |p: &mut usize| {
        let s = *p;
        while *p > 0 && is_ws(d[*p - 1]) {
            *p -= 1;
        }
        *p < s
    };
    let back_num = |p: &mut usize| -> Option<u32> {
        let e = *p;
        while *p > 0 && d[*p - 1].is_ascii_digit() {
            *p -= 1;
        }
        if *p == e || e - *p > 10 {
            return None;
        }
        std::str::from_utf8(&d[*p..e]).ok()?.parse().ok()
    };
    if !back_ws(&mut p) {
        return None;
    }
    let gen = back_num(&mut p)?;
    if !back_ws(&mut p) {
        return None;
    }
    let num = back_num(&mut p)?;
    if p > 0 && !is_ws(d[p - 1]) && !is_delim(d[p - 1]) {
        return None;
    }
    Some((num, gen))
}

fn trim_eol(d: &[u8], s: usize, mut e: usize) -> usize {
    if e > s && d[e - 1] == b'\n' {
        e -= 1;
    }
    if e > s && d[e - 1] == b'\r' {
        e -= 1;
    }
    e
}

/// Apply a stream's /Filter chain. Unsupported filters (images: DCT, JPX…) return an error.
pub fn decode_stream(d: &Dict, raw: &[u8]) -> Result<Vec<u8>, String> {
    let filters: Vec<String> = match d.get("Filter") {
        Some(Obj::Name(n)) => vec![n.clone()],
        Some(Obj::Arr(a)) => a.iter().filter_map(|f| f.name().map(String::from)).collect(),
        _ => vec![],
    };
    let mut data = raw.to_vec();
    for f in filters {
        data = match f.as_str() {
            "FlateDecode" | "Fl" => zlib_decompress(&data, MAX_STREAM)?,
            "ASCIIHexDecode" | "AHx" => unhex(&data[..data.iter().position(|&c| c == b'>').unwrap_or(data.len())]),
            "ASCII85Decode" | "A85" => ascii85(&data)?,
            other => return Err(format!("unsupported filter {other}")),
        };
    }
    Ok(data)
}

fn ascii85(d: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    let (mut acc, mut n) = (0u64, 0);
    let body = if d.starts_with(b"<~") { &d[2..] } else { d };
    for &c in body {
        match c {
            b'~' => break,
            b'z' if n == 0 => out.extend([0u8; 4]),
            b'!'..=b'u' => {
                acc = acc * 85 + (c - b'!') as u64;
                n += 1;
                if n == 5 {
                    out.extend((acc as u32).to_be_bytes());
                    acc = 0;
                    n = 0;
                }
            }
            c if is_ws(c) => {}
            _ => return Err("bad ASCII85 data".into()),
        }
    }
    if n > 1 {
        for _ in n..5 {
            acc = acc * 85 + 84;
        }
        out.extend(&(acc as u32).to_be_bytes()[..n - 1]);
    }
    Ok(out)
}

// ------------------------------------------------------------------------------------------
// Fonts / encodings
// ------------------------------------------------------------------------------------------

#[derive(Default)]
pub struct CMap {
    map: HashMap<(u8, u32), String>, // (code length, code) -> text
    ranges: Vec<(u8, u32, u32)>,      // codespace: length, lo, hi
}

fn be(b: &[u8]) -> u32 {
    b.iter().fold(0u32, |a, &x| (a << 8) | x as u32)
}

fn utf16be(b: &[u8]) -> String {
    let units: Vec<u16> = b.chunks(2).map(|c| ((c[0] as u16) << 8) | c.get(1).copied().unwrap_or(0) as u16).collect();
    String::from_utf16_lossy(&units)
}

impl CMap {
    pub fn parse(d: &[u8]) -> CMap {
        let mut m = CMap::default();
        let mut lx = Lexer::new(d, 0);
        let mut stack: Vec<Obj> = Vec::new();
        while let Some(o) = lx.obj() {
            match o {
                Obj::Op(op) => {
                    match op.as_str() {
                        "endcodespacerange" => {
                            for p in stack.chunks(2) {
                                if let [Obj::Str(lo), Obj::Str(hi)] = p {
                                    m.ranges.push((lo.len() as u8, be(lo), be(hi)));
                                }
                            }
                        }
                        "endbfchar" => {
                            for p in stack.chunks(2) {
                                if let [Obj::Str(src), Obj::Str(dst)] = p {
                                    m.map.insert((src.len() as u8, be(src)), utf16be(dst));
                                }
                            }
                        }
                        "endbfrange" => {
                            for p in stack.chunks(3) {
                                if let [Obj::Str(lo), Obj::Str(hi), dst] = p {
                                    let (l, a, b) = (lo.len() as u8, be(lo), be(hi));
                                    if b < a || b - a > 65535 {
                                        continue;
                                    }
                                    for (i, c) in (a..=b).enumerate() {
                                        let s = match dst {
                                            Obj::Str(base) if !base.is_empty() => {
                                                let mut v = base.clone();
                                                let last = v.len() - 1;
                                                let x = v[last] as u32 + i as u32;
                                                v[last] = x as u8;
                                                if x > 255 && last > 0 {
                                                    v[last - 1] = v[last - 1].wrapping_add((x >> 8) as u8);
                                                }
                                                utf16be(&v)
                                            }
                                            Obj::Arr(list) => match list.get(i) {
                                                Some(Obj::Str(s)) => utf16be(s),
                                                _ => continue,
                                            },
                                            _ => continue,
                                        };
                                        m.map.insert((l, c), s);
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                    stack.clear();
                }
                o => stack.push(o),
            }
        }
        m
    }

    /// Text for a code of `n` bytes, if mapped.
    pub fn lookup(&self, n: u8, code: u32) -> Option<&str> {
        self.map.get(&(n, code)).map(|s| s.as_str())
    }

    fn code_len(&self, b: &[u8], two_byte: bool) -> usize {
        for len in 1..=4u8 {
            if b.len() < len as usize {
                break;
            }
            let c = be(&b[..len as usize]);
            if self.ranges.iter().any(|&(l, lo, hi)| l == len && c >= lo && c <= hi) {
                return len as usize;
            }
        }
        if two_byte { 2 } else { 1 }
    }
}

pub struct Font {
    cmap: Option<CMap>,
    enc: [Option<char>; 256],
    two_byte: bool,
}

impl Font {
    fn decode(&self, s: &[u8], out: &mut String) {
        if let Some(cm) = &self.cmap {
            let mut i = 0;
            while i < s.len() {
                let n = cm.code_len(&s[i..], self.two_byte).min(s.len() - i);
                if let Some(t) = cm.map.get(&(n as u8, be(&s[i..i + n]))) {
                    out.push_str(t);
                } else if n == 1 {
                    if let Some(c) = self.enc[s[i] as usize] {
                        out.push(c);
                    }
                }
                i += n;
            }
        } else if self.two_byte {
            // CID font without ToUnicode: codes are glyph ids, not recoverable as text
        } else {
            out.extend(s.iter().filter_map(|&b| self.enc[b as usize]));
        }
    }
}

fn win_ansi(b: u8) -> Option<char> {
    Some(match b {
        0x09 | 0x0a | 0x0d => b as char,
        0x20..=0x7e => b as char,
        0x80 => '€',
        0x85 => '…',
        0x91 => '‘',
        0x92 => '’',
        0x93 => '“',
        0x94 => '”',
        0x95 => '•',
        0x96 => '–',
        0x97 => '—',
        0x99 => '™',
        0xa0..=0xff => char::from_u32(b as u32)?,
        _ => return None,
    })
}

/// Unicode for common Adobe glyph names (enough for Differences arrays in typical PDFs).
fn glyph_char(g: &str) -> Option<char> {
    if let Some(h) = g.strip_prefix("uni").or_else(|| g.strip_prefix('u')) {
        if h.len() >= 4 {
            if let Ok(v) = u32::from_str_radix(&h[..4], 16) {
                return char::from_u32(v);
            }
        }
    }
    if g.len() == 1 {
        return g.chars().next();
    }
    Some(match g {
        "space" => ' ',
        "exclam" => '!',
        "quotedbl" => '"',
        "numbersign" => '#',
        "dollar" => '$',
        "percent" => '%',
        "ampersand" => '&',
        "quotesingle" | "quoteright" => '’',
        "quoteleft" => '‘',
        "parenleft" => '(',
        "parenright" => ')',
        "asterisk" => '*',
        "plus" => '+',
        "comma" => ',',
        "hyphen" | "minus" => '-',
        "period" => '.',
        "slash" => '/',
        "zero" => '0',
        "one" => '1',
        "two" => '2',
        "three" => '3',
        "four" => '4',
        "five" => '5',
        "six" => '6',
        "seven" => '7',
        "eight" => '8',
        "nine" => '9',
        "colon" => ':',
        "semicolon" => ';',
        "less" => '<',
        "equal" => '=',
        "greater" => '>',
        "question" => '?',
        "at" => '@',
        "bracketleft" => '[',
        "backslash" => '\\',
        "bracketright" => ']',
        "underscore" => '_',
        "braceleft" => '{',
        "bar" => '|',
        "braceright" => '}',
        "quotedblleft" => '“',
        "quotedblright" => '”',
        "endash" => '–',
        "emdash" => '—',
        "bullet" => '•',
        "ellipsis" => '…',
        "fi" => 'ﬁ',
        "fl" => 'ﬂ',
        "degree" => '°',
        "copyright" => '©',
        "registered" => '®',
        "Euro" => '€',
        _ => return None,
    })
}

// ------------------------------------------------------------------------------------------
// Content streams
// ------------------------------------------------------------------------------------------

struct Ctx<'a> {
    doc: &'a Doc,
    out: String,
    fonts: HashMap<String, Font>,
}

impl<'a> Ctx<'a> {
    fn newline(&mut self) {
        let t = self.out.trim_end_matches(' ').len();
        self.out.truncate(t);
        if !self.out.is_empty() && !self.out.ends_with('\n') {
            self.out.push('\n');
        }
    }
    fn space(&mut self) {
        if !self.out.is_empty() && !self.out.ends_with([' ', '\n']) {
            self.out.push(' ');
        }
    }

    fn run(&mut self, data: &[u8], res: Option<&'a Dict>, depth: usize) {
        if depth > 8 {
            return;
        }
        let fonts_dict = res.and_then(|r| self.doc.dict(r.get("Font")));
        let xobjs = res.and_then(|r| self.doc.dict(r.get("XObject")));
        let mut cur: Option<String> = None;
        let mut ops: Vec<Obj> = Vec::new();
        let mut line_y: Option<f64> = None;
        let mut lx = Lexer::new(data, 0);
        while let Some(o) = lx.obj() {
            let Obj::Op(op) = o else {
                ops.push(o);
                continue;
            };
            match op.as_str() {
                "BI" => {
                    // inline image: skip binary data up to "EI"
                    while lx.p + 2 < data.len() {
                        if is_ws(data[lx.p]) && &data[lx.p + 1..lx.p + 3] == b"EI" && data.get(lx.p + 3).map_or(true, |&c| is_ws(c)) {
                            lx.p += 3;
                            break;
                        }
                        lx.p += 1;
                    }
                }
                "Tf" => {
                    if let Some(Obj::Name(n)) = ops.first() {
                        let key = format!("{depth}:{n}");
                        if !self.fonts.contains_key(&key) {
                            let f = fonts_dict.and_then(|fd| self.doc.dict(fd.get(n.as_str()))).map(|fd| self.doc.font(fd));
                            self.fonts.insert(key.clone(), f.unwrap_or(Font { cmap: None, enc: std::array::from_fn(|i| win_ansi(i as u8)), two_byte: false }));
                        }
                        cur = Some(key);
                    }
                }
                "Tj" | "'" | "\"" => {
                    if op != "Tj" {
                        self.newline();
                    }
                    if let Some(Obj::Str(s)) = ops.last() {
                        self.show(cur.as_deref(), s);
                    }
                }
                "TJ" => {
                    if let Some(Obj::Arr(items)) = ops.last() {
                        for it in items {
                            match it {
                                Obj::Str(s) => self.show(cur.as_deref(), s),
                                Obj::Num(n) if *n < -200.0 => self.space(),
                                _ => {}
                            }
                        }
                    }
                }
                "Td" | "TD" => {
                    let ty = ops.get(1).and_then(|o| o.num()).unwrap_or(0.0);
                    let tx = ops.first().and_then(|o| o.num()).unwrap_or(0.0);
                    if ty.abs() > 0.1 {
                        self.newline();
                    } else if tx.abs() > 0.1 {
                        self.space();
                    }
                }
                "T*" => self.newline(),
                "Tm" => {
                    let y = ops.get(5).and_then(|o| o.num());
                    if let (Some(y), Some(prev)) = (y, line_y) {
                        if (y - prev).abs() > 0.5 {
                            self.newline();
                        } else {
                            self.space();
                        }
                    }
                    line_y = y.or(line_y);
                }
                "ET" => self.space(),
                "Do" => {
                    if let (Some(Obj::Name(n)), Some(xd)) = (ops.first(), xobjs) {
                        if let Obj::Stream(sd, _) = self.doc.get(xd.get(n.as_str()).unwrap_or(&Obj::Null)) {
                            if sd.get("Subtype").and_then(|s| s.name()) == Some("Form") {
                                let x = xd.get(n.as_str()).unwrap();
                                let sub_res = self.doc.dict(sd.get("Resources")).or(res);
                                let body = self.doc.stream_data(x);
                                self.newline();
                                self.run(&body, sub_res, depth + 1);
                            }
                        }
                    }
                }
                _ => {}
            }
            ops.clear();
        }
    }

    fn show(&mut self, font: Option<&str>, s: &[u8]) {
        match font.and_then(|f| self.fonts.get(f)) {
            Some(f) => f.decode(s, &mut self.out),
            None => self.out.extend(s.iter().filter_map(|&b| win_ansi(b))),
        }
    }
}

/// Extracted text of every page, separated by `[Page N]` markers.
pub fn extract_text(d: &[u8]) -> Result<(String, usize), String> {
    let doc = Doc::parse(d)?;
    let pages = doc.pages();
    if pages.is_empty() {
        return Err("no pages found".into());
    }
    let mut all = String::new();
    for (i, (page, res)) in pages.iter().enumerate() {
        let mut cx = Ctx { doc: &doc, out: String::new(), fonts: HashMap::new() };
        let data = page.get("Contents").map(|c| doc.stream_data(c)).unwrap_or_default();
        cx.run(&data, *res, 0);
        let text = tidy(&cx.out);
        all.push_str(&format!("[Page {}]\n{}\n\n", i + 1, text));
    }
    Ok((all.trim_end().to_string(), pages.len()))
}

fn tidy(s: &str) -> String {
    let mut out = String::new();
    let mut blank = 0;
    for line in s.lines() {
        let l = line.split_whitespace().collect::<Vec<_>>().join(" ");
        if l.is_empty() {
            blank += 1;
            if blank > 1 {
                continue;
            }
        } else {
            blank = 0;
        }
        out.push_str(&l);
        out.push('\n');
    }
    out.trim().to_string()
}

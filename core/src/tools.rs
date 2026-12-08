//! Tools implemented natively in Rust (run inside WASM, no JS involved).

use crate::json::J;

/// Execute a native tool. Returns None if `name` is not a native tool.
pub fn run_native(name: &str, args: &J) -> Option<Result<String, String>> {
    match name {
        "calculator" => {
            let expr = args.gs("expression").or_else(|| args.gs("expr")).unwrap_or("");
            Some(calc(expr).map(|v| fmt_num(v)))
        }
        "html_to_text" => {
            let html = args.gs("html").unwrap_or("");
            Some(Ok(html_to_text(html)))
        }
        _ => None,
    }
}

fn fmt_num(v: f64) -> String {
    if v.fract() == 0.0 && v.abs() < 1e15 {
        format!("{}", v as i64)
    } else {
        let s = format!("{:.10}", v);
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    }
}

// ---------------- calculator ----------------

pub fn calc(src: &str) -> Result<f64, String> {
    // accept natural phrasing like "17.5% of 2340" or "3 x 4"
    let norm = src.to_lowercase().replace(" of ", "*").replace(" x ", "*").replace(" times ", "*");
    let toks: Vec<char> = norm.chars().filter(|c| !c.is_whitespace()).collect();
    let mut p = Calc { s: toks, i: 0 };
    let v = p.expr()?;
    if p.i != p.s.len() {
        return Err(format!("unexpected '{}' in expression", p.s[p.i]));
    }
    if !v.is_finite() {
        return Err("result is not a finite number".into());
    }
    Ok(v)
}

struct Calc {
    s: Vec<char>,
    i: usize,
}

impl Calc {
    fn peek(&self) -> Option<char> {
        self.s.get(self.i).copied()
    }
    fn expr(&mut self) -> Result<f64, String> {
        let mut v = self.term()?;
        while let Some(c) = self.peek() {
            match c {
                '+' => {
                    self.i += 1;
                    v += self.term()?
                }
                '-' => {
                    self.i += 1;
                    v -= self.term()?
                }
                _ => break,
            }
        }
        Ok(v)
    }
    fn term(&mut self) -> Result<f64, String> {
        let mut v = self.power()?;
        while let Some(c) = self.peek() {
            match c {
                '*' | '×' => {
                    self.i += 1;
                    v *= self.power()?
                }
                '/' | '÷' => {
                    self.i += 1;
                    v /= self.power()?
                }
                '%' => {
                    self.i += 1;
                    v %= self.power()?
                }
                _ => break,
            }
        }
        Ok(v)
    }
    fn power(&mut self) -> Result<f64, String> {
        let b = self.unary()?;
        if self.peek() == Some('^') || (self.peek() == Some('*') && self.s.get(self.i + 1) == Some(&'*')) {
            self.i += if self.peek() == Some('^') { 1 } else { 2 };
            let e = self.power()?;
            return Ok(b.powf(e));
        }
        Ok(b)
    }
    fn unary(&mut self) -> Result<f64, String> {
        match self.peek() {
            Some('-') => {
                self.i += 1;
                Ok(-self.unary()?)
            }
            Some('+') => {
                self.i += 1;
                self.unary()
            }
            _ => self.atom(),
        }
    }
    fn atom(&mut self) -> Result<f64, String> {
        match self.peek() {
            Some('(') => {
                self.i += 1;
                let v = self.expr()?;
                if self.peek() != Some(')') {
                    return Err("missing ')'".into());
                }
                self.i += 1;
                Ok(v)
            }
            Some(c) if c.is_ascii_digit() || c == '.' => {
                let st = self.i;
                while let Some(c) = self.peek() {
                    if c.is_ascii_digit() || c == '.' || c == '_' {
                        self.i += 1;
                    } else if (c == 'e' || c == 'E')
                        && self.s.get(self.i + 1).map_or(false, |n| n.is_ascii_digit() || *n == '-' || *n == '+')
                    {
                        self.i += 2;
                    } else {
                        break;
                    }
                }
                let t: String = self.s[st..self.i].iter().filter(|c| **c != '_').collect();
                let mut v: f64 = t.parse().map_err(|_| format!("bad number '{t}'"))?;
                if self.peek() == Some('%') && !self.s.get(self.i + 1).map_or(false, |c| c.is_ascii_digit() || *c == '(') {
                    // percent literal like 15%
                    self.i += 1;
                    v /= 100.0;
                }
                Ok(v)
            }
            Some(c) if c.is_alphabetic() => {
                let st = self.i;
                while self.peek().map_or(false, |c| c.is_alphanumeric()) {
                    self.i += 1;
                }
                let name: String = self.s[st..self.i].iter().collect::<String>().to_lowercase();
                match name.as_str() {
                    "pi" => return Ok(std::f64::consts::PI),
                    "e" => return Ok(std::f64::consts::E),
                    _ => {}
                }
                if self.peek() != Some('(') {
                    return Err(format!("unknown identifier '{name}'"));
                }
                self.i += 1;
                let mut args = vec![self.expr()?];
                while self.peek() == Some(',') {
                    self.i += 1;
                    args.push(self.expr()?);
                }
                if self.peek() != Some(')') {
                    return Err("missing ')'".into());
                }
                self.i += 1;
                let a = args[0];
                Ok(match (name.as_str(), args.len()) {
                    ("sqrt", 1) => a.sqrt(),
                    ("abs", 1) => a.abs(),
                    ("sin", 1) => a.sin(),
                    ("cos", 1) => a.cos(),
                    ("tan", 1) => a.tan(),
                    ("asin", 1) => a.asin(),
                    ("acos", 1) => a.acos(),
                    ("atan", 1) => a.atan(),
                    ("ln", 1) => a.ln(),
                    ("log", 1) | ("log10", 1) => a.log10(),
                    ("log2", 1) => a.log2(),
                    ("exp", 1) => a.exp(),
                    ("floor", 1) => a.floor(),
                    ("ceil", 1) => a.ceil(),
                    ("round", 1) => a.round(),
                    ("pow", 2) => a.powf(args[1]),
                    ("min", _) => args.iter().cloned().fold(f64::INFINITY, f64::min),
                    ("max", _) => args.iter().cloned().fold(f64::NEG_INFINITY, f64::max),
                    _ => return Err(format!("unknown function '{name}' with {} args", args.len())),
                })
            }
            Some(c) => Err(format!("unexpected '{c}'")),
            None => Err("unexpected end of expression".into()),
        }
    }
}

// ---------------- HTML → text ----------------

pub fn html_to_text(html: &str) -> String {
    let lower = html.to_ascii_lowercase();
    let b = html.as_bytes();
    let mut out = String::with_capacity(html.len() / 4);
    let mut title = String::new();
    let mut i = 0;
    let n = b.len();
    while i < n {
        if b[i] == b'<' {
            // comment
            if lower[i..].starts_with("<!--") {
                i = lower[i..].find("-->").map(|p| i + p + 3).unwrap_or(n);
                continue;
            }
            let end = match lower[i..].find('>') {
                Some(p) => i + p,
                None => break,
            };
            let tag = &lower[i + 1..end];
            let name: String = tag
                .trim_start_matches('/')
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric())
                .collect();
            let closing = tag.starts_with('/');
            if !closing && matches!(name.as_str(), "script" | "style" | "noscript" | "svg" | "template" | "head" | "title") {
                let close = format!("</{name}");
                let cend = lower[end..].find(&close).map(|p| end + p).unwrap_or(n);
                if name == "title" && title.is_empty() {
                    title = decode_entities(&html[end + 1..cend.max(end + 1)]).trim().to_string();
                }
                if name == "head" {
                    // keep scanning inside head for title only
                    if let Some(tp) = lower[end..cend].find("<title") {
                        let ts = end + tp;
                        if let Some(te) = lower[ts..].find('>') {
                            let te = ts + te + 1;
                            if let Some(tc) = lower[te..].find("</title") {
                                title = decode_entities(&html[te..te + tc]).trim().to_string();
                            }
                        }
                    }
                }
                i = lower[cend..].find('>').map(|p| cend + p + 1).unwrap_or(n);
                continue;
            }
            match name.as_str() {
                "br" | "p" | "div" | "li" | "tr" | "h1" | "h2" | "h3" | "h4" | "h5" | "h6" | "section" | "article"
                | "header" | "footer" | "ul" | "ol" | "table" | "pre" | "blockquote" | "hr" | "nav" | "main" => {
                    out.push('\n');
                    if name == "li" && !closing {
                        out.push_str("- ");
                    }
                }
                "td" | "th" if !closing => out.push_str(" | "),
                _ => {}
            }
            i = end + 1;
        } else {
            let next = lower[i..].find('<').map(|p| i + p).unwrap_or(n);
            out.push_str(&decode_entities(&html[i..next]));
            i = next;
        }
    }
    // collapse whitespace
    let mut res = String::with_capacity(out.len());
    if !title.is_empty() {
        res.push_str("Title: ");
        res.push_str(&title);
        res.push_str("\n\n");
    }
    let mut blank = 0;
    for line in out.lines() {
        let l: Vec<&str> = line.split_whitespace().collect();
        if l.is_empty() {
            blank += 1;
            if blank == 1 && !res.is_empty() {
                res.push('\n');
            }
            continue;
        }
        blank = 0;
        res.push_str(&l.join(" "));
        res.push('\n');
    }
    res.trim().to_string()
}

pub fn decode_entities(s: &str) -> String {
    if !s.contains('&') {
        return s.to_string();
    }
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(p) = rest.find('&') {
        out.push_str(&rest[..p]);
        rest = &rest[p..];
        let semi = rest[..rest.len().min(12)].find(';');
        if let Some(e) = semi {
            let ent = &rest[1..e];
            let rep: Option<String> = match ent {
                "amp" => Some("&".into()),
                "lt" => Some("<".into()),
                "gt" => Some(">".into()),
                "quot" => Some("\"".into()),
                "apos" => Some("'".into()),
                "nbsp" => Some(" ".into()),
                "mdash" => Some("—".into()),
                "ndash" => Some("–".into()),
                "hellip" => Some("…".into()),
                "copy" => Some("©".into()),
                _ if ent.starts_with("#x") || ent.starts_with("#X") => {
                    u32::from_str_radix(&ent[2..], 16).ok().and_then(char::from_u32).map(|c| c.to_string())
                }
                _ if ent.starts_with('#') => ent[1..].parse::<u32>().ok().and_then(char::from_u32).map(|c| c.to_string()),
                _ => None,
            };
            if let Some(r) = rep {
                out.push_str(&r);
                rest = &rest[e + 1..];
                continue;
            }
        }
        out.push('&');
        rest = &rest[1..];
    }
    out.push_str(rest);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn calc_works() {
        assert_eq!(calc("2+3*4").unwrap(), 14.0);
        assert_eq!(calc("(2+3)*4").unwrap(), 20.0);
        assert_eq!(calc("2^10").unwrap(), 1024.0);
        assert_eq!(calc("-3+sqrt(16)").unwrap(), 1.0);
        assert!((calc("15% * 200").unwrap() - 30.0).abs() < 1e-9);
        assert_eq!(calc("max(1,5,3)").unwrap(), 5.0);
    }
    #[test]
    fn html_works() {
        let t = html_to_text("<html><head><title>Hi &amp; bye</title><style>x{}</style></head><body><p>Hello <b>world</b></p><script>bad()</script><ul><li>a</li><li>b</li></ul></body></html>");
        assert!(t.starts_with("Title: Hi & bye"));
        assert!(t.contains("Hello world"));
        assert!(!t.contains("bad()"));
        assert!(t.contains("- a"));
    }
}

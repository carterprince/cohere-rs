//! Token decode: HF decoder Sequence[Replace("▁", " "), ByteFallback, Fuse, Strip(" ", 1, 0)]
//! with skip_special_tokens, then Python str.strip().

pub struct Detok {
    tokens: Vec<String>,
    special: Vec<bool>,
}

const TYPE_UNKNOWN: i64 = 2;
const TYPE_CONTROL: i64 = 3;

impl Detok {
    pub fn new(tokens: Vec<String>, types: Vec<i64>) -> Self {
        let special = types.iter().map(|&t| t == TYPE_CONTROL || t == TYPE_UNKNOWN).collect();
        Self { tokens, special }
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            let id = id as usize;
            if id >= self.tokens.len() || self.special[id] {
                continue;
            }
            let piece = &self.tokens[id];
            match byte_piece(piece) {
                Some(b) => bytes.push(b),
                None => bytes.extend_from_slice(piece.replace('\u{2581}', " ").as_bytes()),
            }
        }
        let s = String::from_utf8_lossy(&bytes);
        let s = s.strip_prefix(' ').unwrap_or(&s);
        s.trim().to_string()
    }
}

fn byte_piece(p: &str) -> Option<u8> {
    let hex = p.strip_prefix("<0x")?.strip_suffix('>')?;
    if hex.len() != 2 {
        return None;
    }
    u8::from_str_radix(hex, 16).ok()
}

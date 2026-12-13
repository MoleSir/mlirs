use crate::{
    Ref,
    ir::{AttrData, Attribute, Context},
};
use std::any::Any;
use std::fmt;

// ====================================================================================== //
//               AffineExpr
// ====================================================================================== //

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AffineExpr {
    Dim(u32),
    Symbol(u32),
    Constant(i64),
    Add(Box<AffineExpr>, Box<AffineExpr>),
    Sub(Box<AffineExpr>, Box<AffineExpr>),
    Mul(Box<AffineExpr>, Box<AffineExpr>),
    FloorDiv(Box<AffineExpr>, Box<AffineExpr>),
    CeilDiv(Box<AffineExpr>, Box<AffineExpr>),
    Mod(Box<AffineExpr>, Box<AffineExpr>),
}

impl AffineExpr {
    pub fn dim(d: u32) -> Self {
        Self::Dim(d)
    }

    pub fn symbol(s: u32) -> Self {
        Self::Symbol(s)
    }

    pub fn constant(value: i64) -> Self {
        Self::Constant(value)
    }

    pub fn floordiv(self, rhs: Self) -> Self {
        Self::FloorDiv(Box::new(self), Box::new(rhs))
    }

    pub fn ceildiv(self, rhs: Self) -> Self {
        Self::CeilDiv(Box::new(self), Box::new(rhs))
    }

    pub fn modulo(self, rhs: Self) -> Self {
        Self::Mod(Box::new(self), Box::new(rhs))
    }
}

impl AffineExpr {
    fn precedence(&self) -> u8 {
        match self {
            Self::Add(..) | Self::Sub(..) => 1,
            Self::Mul(..) | Self::FloorDiv(..) | Self::CeilDiv(..) | Self::Mod(..) => 2,
            Self::Dim(_) | Self::Symbol(_) | Self::Constant(_) => 3,
        }
    }

    fn fmt_with_precedence(&self, formatter: &mut fmt::Formatter<'_>, parent: u8) -> fmt::Result {
        let current = self.precedence();
        let parenthesize = current < parent;

        if parenthesize {
            formatter.write_str("(")?;
        }

        match self {
            Self::Dim(index) => write!(formatter, "d{index}")?,
            Self::Symbol(index) => write!(formatter, "s{index}")?,
            Self::Constant(value) => write!(formatter, "{value}")?,
            Self::Add(lhs, rhs) => {
                lhs.fmt_with_precedence(formatter, current)?;
                formatter.write_str(" + ")?;
                rhs.fmt_with_precedence(formatter, current + 1)?;
            }
            Self::Sub(lhs, rhs) => {
                lhs.fmt_with_precedence(formatter, current)?;
                formatter.write_str(" - ")?;
                rhs.fmt_with_precedence(formatter, current + 1)?;
            }
            Self::Mul(lhs, rhs) => {
                lhs.fmt_with_precedence(formatter, current)?;
                formatter.write_str(" * ")?;
                rhs.fmt_with_precedence(formatter, current + 1)?;
            }
            Self::FloorDiv(lhs, rhs) => {
                lhs.fmt_with_precedence(formatter, current)?;
                formatter.write_str(" floordiv ")?;
                rhs.fmt_with_precedence(formatter, current + 1)?;
            }
            Self::CeilDiv(lhs, rhs) => {
                lhs.fmt_with_precedence(formatter, current)?;
                formatter.write_str(" ceildiv ")?;
                rhs.fmt_with_precedence(formatter, current + 1)?;
            }
            Self::Mod(lhs, rhs) => {
                lhs.fmt_with_precedence(formatter, current)?;
                formatter.write_str(" mod ")?;
                rhs.fmt_with_precedence(formatter, current + 1)?;
            }
        }

        if parenthesize {
            formatter.write_str(")")?;
        }

        Ok(())
    }
}

impl std::ops::Add for AffineExpr {
    type Output = Self;

    fn add(self, rhs: Self) -> Self {
        Self::Add(Box::new(self), Box::new(rhs))
    }
}

impl std::ops::Sub for AffineExpr {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self {
        Self::Sub(Box::new(self), Box::new(rhs))
    }
}

impl std::ops::Mul for AffineExpr {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self {
        Self::Mul(Box::new(self), Box::new(rhs))
    }
}

impl fmt::Display for AffineExpr {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.fmt_with_precedence(formatter, 0)
    }
}

// ====================================================================================== //
//               AffineMap
// ====================================================================================== //

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AffineMap {
    pub dims: u32,
    pub symbols: u32,
    pub results: Vec<AffineExpr>,
}

impl AffineMap {
    pub fn new(dims: u32, symbols: u32, results: Vec<AffineExpr>) -> Self {
        Self { dims, symbols, results }
    }

    pub fn identity(dims: u32) -> Self {
        Self { dims, symbols: 0, results: (0..dims).map(AffineExpr::Dim).collect() }
    }

    /// Build an affine map from its loop dimension count and result expressions.
    pub fn from_results(dims: u32, results: Vec<AffineExpr>) -> Self {
        Self { dims, symbols: 0, results }
    }

    /// Map loop dimensions `i` to `perm[i]`, e.g. `[1, 0]` for a transpose.
    pub fn permutation(perm: &[usize]) -> Self {
        let dims = perm.len() as u32;
        Self { dims, symbols: 0, results: perm.iter().map(|&d| AffineExpr::Dim(d as u32)).collect() }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        let raw = raw.trim();
        let inner = raw.strip_prefix("affine_map<")?.strip_suffix('>')?;
        let (lhs, rhs) = inner.split_once("->")?;

        let (dims, rest) = take_group(lhs.trim(), '(', ')')?;
        let rest = rest.trim();
        let symbols = if rest.is_empty() {
            ""
        } else {
            let (symbols, tail) = take_group(rest, '[', ']')?;
            if !tail.trim().is_empty() {
                return None;
            }
            symbols
        };

        let dims = parse_index_list(dims, 'd')?;
        let symbols = parse_index_list(symbols, 's')?;
        let dim_count = dims.len() as u32;
        let symbol_count = symbols.len() as u32;

        let (results, rest) = take_group(rhs.trim(), '(', ')')?;
        if !rest.trim().is_empty() {
            return None;
        }

        let results = if results.trim().is_empty() {
            Vec::new()
        } else {
            split_top_level(results, ',')
                .into_iter()
                .map(|expr| parse_expr(expr.trim(), dim_count, symbol_count))
                .collect::<Option<Vec<_>>>()?
        };

        Some(Self { dims: dim_count, symbols: symbol_count, results })
    }
}

impl fmt::Display for AffineMap {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("affine_map<(")?;
        for index in 0..self.dims {
            if index != 0 {
                formatter.write_str(", ")?;
            }
            write!(formatter, "d{index}")?;
        }
        formatter.write_str(")")?;

        if self.symbols != 0 {
            formatter.write_str("[")?;
            for index in 0..self.symbols {
                if index != 0 {
                    formatter.write_str(", ")?;
                }
                write!(formatter, "s{index}")?;
            }
            formatter.write_str("]")?;
        }

        formatter.write_str(" -> (")?;
        for (index, result) in self.results.iter().enumerate() {
            if index != 0 {
                formatter.write_str(", ")?;
            }
            write!(formatter, "{result}")?;
        }
        formatter.write_str(")>")
    }
}

// ====================================================================================== //
//               AffineMapAttr
// ====================================================================================== //

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AffineMapAttr {
    pub map: AffineMap,
}

impl AffineMapAttr {
    pub fn new(map: AffineMap) -> Self {
        Self { map }
    }
}

impl AttrData for AffineMapAttr {
    fn display(&self) -> String {
        self.map.to_string()
    }

    fn eq(&self, other: &dyn AttrData) -> bool {
        (other as &dyn Any).downcast_ref::<Self>().is_some_and(|other| self.map == other.map)
    }
}

impl Context {
    pub fn attr_affine_map(&mut self, map: AffineMap) -> Ref<Attribute> {
        let builtin = self.builtin();
        self.intern_attr(builtin, AffineMapAttr::new(map))
    }
}

// ====================================================================================== //
//               Parser
// ====================================================================================== //

fn take_group<'a>(input: &'a str, open: char, close: char) -> Option<(&'a str, &'a str)> {
    let input = input.trim_start();
    let rest = input.strip_prefix(open)?;
    let mut depth = 1usize;

    for (index, c) in rest.char_indices() {
        if c == open {
            depth += 1;
        } else if c == close {
            depth -= 1;
            if depth == 0 {
                let after = &rest[index + c.len_utf8()..];
                return Some((&rest[..index], after));
            }
        }
    }

    None
}

fn split_top_level(input: &str, separator: char) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut depth = 0usize;
    let mut start = 0usize;
    let mut previous = None;

    for (index, c) in input.char_indices() {
        match c {
            '(' | '[' | '<' | '{' => depth += 1,
            '>' if previous == Some('-') => {}
            ')' | ']' | '>' | '}' => depth = depth.saturating_sub(1),
            _ if c == separator && depth == 0 => {
                parts.push(&input[start..index]);
                start = index + c.len_utf8();
            }
            _ => {}
        }
        previous = Some(c);
    }

    parts.push(&input[start..]);
    parts
}

fn parse_index_list(input: &str, prefix: char) -> Option<Vec<u32>> {
    let input = input.trim();
    if input.is_empty() {
        return Some(Vec::new());
    }

    let mut indices = Vec::new();
    for (position, part) in split_top_level(input, ',').into_iter().enumerate() {
        let part = part.trim();
        let index = part.strip_prefix(prefix)?.parse::<u32>().ok()?;
        if index != position as u32 {
            return None;
        }
        indices.push(index);
    }

    Some(indices)
}

fn parse_expr(input: &str, dims: u32, symbols: u32) -> Option<AffineExpr> {
    let mut parser = ExprParser { input, pos: 0, dims, symbols };
    let expr = parser.parse_add()?;
    parser.skip_whitespace();
    if parser.pos == input.len() { Some(expr) } else { None }
}

struct ExprParser<'a> {
    input: &'a str,
    pos: usize,
    dims: u32,
    symbols: u32,
}

impl ExprParser<'_> {
    fn skip_whitespace(&mut self) {
        while let Some(c) = self.peek() {
            if c.is_whitespace() {
                self.pos += c.len_utf8();
            } else {
                break;
            }
        }
    }

    fn peek(&self) -> Option<char> {
        self.input[self.pos..].chars().next()
    }

    fn eat(&mut self, expected: char) -> bool {
        self.skip_whitespace();
        if self.peek() == Some(expected) {
            self.pos += expected.len_utf8();
            true
        } else {
            false
        }
    }

    fn starts_keyword(&mut self, keyword: &str) -> bool {
        self.skip_whitespace();
        if !self.input[self.pos..].starts_with(keyword) {
            return false;
        }

        match self.input[self.pos + keyword.len()..].chars().next() {
            Some(c) => !c.is_ascii_alphanumeric() && c != '_',
            None => true,
        }
    }

    fn eat_keyword(&mut self, keyword: &str) -> bool {
        if self.starts_keyword(keyword) {
            self.pos += keyword.len();
            true
        } else {
            false
        }
    }

    fn parse_integer(&mut self) -> Option<i64> {
        let start = self.pos;
        while let Some(c) = self.peek() {
            if c.is_ascii_digit() {
                self.pos += c.len_utf8();
            } else {
                break;
            }
        }

        if start == self.pos { None } else { self.input[start..self.pos].parse().ok() }
    }

    fn parse_atom(&mut self) -> Option<AffineExpr> {
        self.skip_whitespace();

        if self.eat('-') {
            let atom = self.parse_atom()?;
            return Some(match atom {
                AffineExpr::Constant(value) => AffineExpr::Constant(-value),
                other => AffineExpr::Sub(Box::new(AffineExpr::Constant(0)), Box::new(other)),
            });
        }

        if self.eat('(') {
            let expr = self.parse_add()?;
            if !self.eat(')') {
                return None;
            }
            return Some(expr);
        }

        let c = self.peek()?;
        if c.is_ascii_digit() {
            return self.parse_integer().map(AffineExpr::Constant);
        }

        if c == 'd' {
            self.pos += 1;
            let index = self.parse_integer()?;
            if index < 0 || index >= self.dims as i64 {
                return None;
            }
            return Some(AffineExpr::Dim(index as u32));
        }

        if c == 's' {
            self.pos += 1;
            let index = self.parse_integer()?;
            if index < 0 || index >= self.symbols as i64 {
                return None;
            }
            return Some(AffineExpr::Symbol(index as u32));
        }

        None
    }

    fn parse_mul(&mut self) -> Option<AffineExpr> {
        let mut lhs = self.parse_atom()?;

        loop {
            let op = if self.eat('*') {
                Some(0u8)
            } else if self.eat_keyword("floordiv") {
                Some(1)
            } else if self.eat_keyword("ceildiv") {
                Some(2)
            } else if self.eat_keyword("mod") {
                Some(3)
            } else {
                None
            };

            match op {
                Some(0) => {
                    let rhs = self.parse_atom()?;
                    lhs = AffineExpr::Mul(Box::new(lhs), Box::new(rhs));
                }
                Some(1) => {
                    let rhs = self.parse_atom()?;
                    lhs = AffineExpr::FloorDiv(Box::new(lhs), Box::new(rhs));
                }
                Some(2) => {
                    let rhs = self.parse_atom()?;
                    lhs = AffineExpr::CeilDiv(Box::new(lhs), Box::new(rhs));
                }
                Some(3) => {
                    let rhs = self.parse_atom()?;
                    lhs = AffineExpr::Mod(Box::new(lhs), Box::new(rhs));
                }
                _ => break,
            }
        }

        Some(lhs)
    }

    fn parse_add(&mut self) -> Option<AffineExpr> {
        let mut lhs = self.parse_mul()?;

        loop {
            if self.eat('+') {
                let rhs = self.parse_mul()?;
                lhs = AffineExpr::Add(Box::new(lhs), Box::new(rhs));
            } else if self.eat('-') {
                let rhs = self.parse_mul()?;
                lhs = AffineExpr::Sub(Box::new(lhs), Box::new(rhs));
            } else {
                break;
            }
        }

        Some(lhs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::Context;

    #[test]
    fn parses_and_displays_affine_maps() {
        let cases = [
            "affine_map<(d0, d1) -> (d0, d1)>",
            "affine_map<(d0, d1)[s0] -> (d0 + s0, d1 * 2)>",
            "affine_map<(d0)[s0] -> (d0 floordiv s0, d0 mod 4)>",
            "affine_map<() -> ()>",
        ];

        for raw in cases {
            let map = AffineMap::parse(raw).expect(raw);
            assert_eq!(map.to_string(), raw);
        }
    }

    #[test]
    fn preserves_precedence() {
        let map = AffineMap::parse("affine_map<(d0, d1) -> ((d0 + d1) * 2)>").expect("parse");
        assert_eq!(map.to_string(), "affine_map<(d0, d1) -> ((d0 + d1) * 2)>");

        let map = AffineMap::parse("affine_map<(d0, d1) -> (d0 + d1 * 2)>").expect("parse");
        assert_eq!(map.to_string(), "affine_map<(d0, d1) -> (d0 + d1 * 2)>");
    }

    #[test]
    fn identity_and_interning() {
        let mut context = Context::new();
        let map = AffineMap::identity(2);
        assert_eq!(map.to_string(), "affine_map<(d0, d1) -> (d0, d1)>");

        let first = context.attr_affine_map(map.clone());
        let second = context.attr_affine_map(map);
        assert!(first == second);
        assert!(first.read().data_ref::<AffineMapAttr>().is_some());
    }
}

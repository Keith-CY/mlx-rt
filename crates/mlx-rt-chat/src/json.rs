//! Answers held to JSON: a request's `response_format`, as the OpenAI interface has it, turned
//! into what the next token may be.
//!
//! A [`Grammar`] is made from a JSON Schema ([`Grammar::from_schema`]) or is any JSON object
//! ([`Grammar::object`]). It reads an answer byte by byte ([`Grammar::step`]) from
//! [`Grammar::start`], and [`Vocabulary::allowed`] tells, for the answer so far, which tokens can
//! come next: those all of whose bytes the grammar takes. A token never leads where no token can
//! follow, so an answer that is let run to its end ([`Grammar::complete`]) is JSON the schema
//! accepts.
//!
//! Of JSON Schema: `type` (one or a list), `enum`, `const`, `properties`, `required`,
//! `additionalProperties`, `items`, `minItems`, `maxItems`, `minLength`, `maxLength`, `minimum`,
//! `maximum`, `exclusiveMinimum` and `exclusiveMaximum` of an `integer`, `anyOf` and `oneOf` of
//! alternatives that start with different characters, and `$ref` into `$defs` or `definitions`.
//! An object's properties may come in any order, each once. Keywords that only describe (`title`,
//! `description`, `default`, `format` ...) are passed over: a `format` holds a string to nothing.
//! One that restricts and is not in the list above (`pattern`, `multipleOf`, `allOf`, the bounds
//! of a `number` that need not be whole ...) is refused, not ignored. White space is allowed
//! where JSON allows it, up to 48 characters in a row, objects and arrays nest 15 deep, and a
//! number has up to 40 digits.
//!
//! A string's length is counted as JSON Schema counts it, in characters (Unicode code points)
//! and not in bytes: an escape is the character it writes, and the two `\u` escapes of a
//! surrogate pair are one. Lengths are held up to 4 294 967 295: a `maxLength` above that is no
//! bound, a `minLength` above it is refused. A string's bytes are UTF-8 and nothing else, with a
//! length held or without.
//!
//! The bounds of an `integer` are whole numbers within what 64 bits with a sign hold; a bound
//! that is not whole counts as the nearest whole number inside it (`"minimum": 0.5` as 1), and
//! one past 64 bits is refused. A bounded integer is not written `-0`. Whatever digits were
//! taken, some whole number within the bounds can still be written from them: a digit that
//! leads past them is not taken.
//!
//! Beside `enum` or `const` these keywords hold the values listed: a listed value outside them is
//! left out, and a schema that leaves none is refused. Beside `$ref`, `anyOf` or `oneOf` they
//! are refused: they belong in the schema referred to, or in each alternative. Without a `type`
//! the lengths hold a value that is a string; bounds need the `type` to say `integer`.
//!
//! A string whose length is held, and a bounded integer, are in another [`State`] after every
//! token, where a string of any length stays in one: whoever keeps a mask per state keeps one
//! more for each token inside them.
//!
//! A grammar that is not this one goes to the batcher the same way, as a logits hook: see
//! `docs/structured-output.md` and `examples/grammar` in the repository.
use std::collections::HashMap;

use serde_json::Value;

use crate::text::Failure;

const NONE: u32 = u32::MAX;
/// The frames of a [`State`]: a value inside 15 objects or arrays
const DEPTH: usize = 16;
const MAX_SPACE: u8 = 48;
const MAX_DIGITS: u16 = 40;
/// The most properties an object's schema may name: their presence is a bit each
const MAX_PROPERTIES: usize = 64;
/// In an object's frame: the key just read is none of the schema's
const ADDITIONAL: u16 = 0x1ff;

/// A trie of byte strings, each with a number; for an object's keys, also which keys are under
/// each node.
#[derive(Default)]
struct Trie {
    edges: Vec<Vec<(u8, u32)>>,
    end: Vec<u32>,
    below: Vec<u64>,
}

impl Trie {
    fn new() -> Trie {
        Trie { edges: vec![Vec::new()], end: vec![NONE], below: vec![0] }
    }

    fn child(&self, node: u32, byte: u8) -> Option<u32> {
        self.edges[node as usize].iter().find(|edge| edge.0 == byte).map(|edge| edge.1)
    }

    fn insert(&mut self, bytes: &[u8], number: u32, bit: u64) {
        let mut node = 0u32;
        self.below[0] |= bit;
        for &byte in bytes {
            node = match self.child(node, byte) {
                Some(next) => next,
                None => {
                    let next = self.end.len() as u32;
                    self.edges[node as usize].push((byte, next));
                    self.edges.push(Vec::new());
                    self.end.push(NONE);
                    self.below.push(0);
                    next
                }
            };
            self.below[node as usize] |= bit;
        }
        self.end[node as usize] = number;
    }
}

/// What a value may be: alternatives told apart by their first character.
#[derive(Clone, Default)]
struct Kinds {
    /// Values written out: those of an `enum`, `true`, `false`, `null`
    literals: Vec<Vec<u8>>,
    /// The trie of `literals`, once the grammar is finished
    trie: Option<u32>,
    string: bool,
    /// A number; `true` for whole numbers only
    number: Option<bool>,
    object: Option<u32>,
    array: Option<u32>,
    /// The string's place among the grammar's `lengths`, if its length is held
    length: Option<u32>,
    /// The whole number's place among the grammar's `ranges`, if it is held
    range: Option<u32>,
}

/// The whole numbers a value may be: `min..=max`, either side open.
#[derive(Clone, Copy)]
struct Range {
    min: Option<i64>,
    max: Option<i64>,
}

impl Range {
    /// What a number of this sign may be without the sign: the least, and the most if there is
    /// one. `None` if no number of this sign is within. A negative one is not zero.
    fn magnitudes(&self, negative: bool) -> Option<(u64, Option<u64>)> {
        let (least, most) = match negative {
            true => (
                self.max.filter(|max| *max < 0).map_or(1, i64::unsigned_abs),
                match self.min {
                    Some(min) if min < 0 => Some(min.unsigned_abs()),
                    Some(_) => return None,
                    None => None,
                },
            ),
            false => (
                self.min.filter(|min| *min > 0).map_or(0, i64::unsigned_abs),
                match self.max {
                    Some(max) if max >= 0 => Some(max.unsigned_abs()),
                    Some(_) => return None,
                    None => None,
                },
            ),
        };
        most.is_none_or(|most| least <= most).then_some((least, most))
    }
}

/// Whether some whole number written from `value` on (its first `digits` digits, no more than
/// [`MAX_DIGITS`] in all) is at least `least` and at most `most`. A `value` past what 64 bits
/// hold is `u64::MAX`: past every bound.
fn reaches(value: u64, digits: u16, least: u64, most: Option<u64>) -> bool {
    // a zero is the whole number: no digit follows it
    if value == 0 {
        return least == 0;
    }
    // the numbers of this many digits written from `value`: `low..=high`
    let (mut low, mut high, mut digits) = (value as u128, value as u128, digits);
    loop {
        if most.is_some_and(|most| low > most as u128) {
            return false;
        }
        if high >= least as u128 {
            return true;
        }
        if digits >= MAX_DIGITS {
            return false;
        }
        low *= 10;
        high = high * 10 + 9;
        digits += 1;
    }
}

fn within(value: u64, least: u64, most: Option<u64>) -> bool {
    value >= least && most.is_none_or(|most| value <= most)
}

/// A bound on numbers as a schema writes it.
#[derive(Clone, Copy)]
enum Bound {
    Whole(i128),
    Real(f64),
}

/// A schema's `minLength` and `maxLength`, and its bounds on numbers: the least and the most, each
/// with whether the bound itself is left out.
#[derive(Default)]
struct Limits {
    length: Option<(u32, u32)>,
    least: Vec<(Bound, bool)>,
    most: Vec<(Bound, bool)>,
}

impl Limits {
    const KEYS: [&'static str; 6] =
        ["minLength", "maxLength", "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"];

    fn read(schema: &serde_json::Map<String, Value>) -> Result<Limits, Failure> {
        let count = |key: &str| -> Result<Option<u64>, Failure> {
            match schema.get(key) {
                None => Ok(None),
                Some(value) => value.as_u64().map(Some).ok_or_else(|| format!("`{key}` is a whole number").into()),
            }
        };
        let (min, max) = (count("minLength")?.unwrap_or(0), count("maxLength")?);
        let Ok(min) = u32::try_from(min) else {
            return Err(format!("a `minLength` above {} is not supported", u32::MAX).into());
        };
        let max = max.map_or(u32::MAX, |max| u32::try_from(max).unwrap_or(u32::MAX));
        if min > max {
            return Err("`minLength` is more than `maxLength`".into());
        }
        let bound = |key: &str| -> Result<Option<Bound>, Failure> {
            let Some(value) = schema.get(key) else { return Ok(None) };
            let number = value.as_number().ok_or_else(|| format!("`{key}` is a number"))?;
            Ok(Some(match (number.as_i64(), number.as_u64(), number.as_f64()) {
                (Some(whole), _, _) => Bound::Whole(whole as i128),
                (_, Some(whole), _) => Bound::Whole(whole as i128),
                (_, _, Some(real)) if real.is_finite() => Bound::Real(real),
                _ => return Err(format!("`{key}` is a number").into()),
            }))
        };
        let mut limits = Limits { length: (min > 0 || max < u32::MAX).then_some((min, max)), ..Limits::default() };
        limits.least.extend(bound("minimum")?.map(|bound| (bound, false)));
        limits.least.extend(bound("exclusiveMinimum")?.map(|bound| (bound, true)));
        limits.most.extend(bound("maximum")?.map(|bound| (bound, false)));
        limits.most.extend(bound("exclusiveMaximum")?.map(|bound| (bound, true)));
        Ok(limits)
    }

    fn bounded(&self) -> bool {
        !self.least.is_empty() || !self.most.is_empty()
    }

    /// The keyword of these the schema has, if it has one.
    fn named(schema: &serde_json::Map<String, Value>) -> Option<&'static str> {
        Limits::KEYS.into_iter().find(|key| schema.contains_key(*key))
    }

    /// The whole numbers within the bounds.
    fn range(&self) -> Result<Range, Failure> {
        // the nearest whole number inside a bound; `up` for a least one
        let inside = |bound: Bound, out: bool, up: bool| -> Result<i128, Failure> {
            let step = if up { 1 } else { -1 };
            match bound {
                Bound::Whole(whole) => Ok(whole + if out { step } else { 0 }),
                Bound::Real(real) if real.abs() < 9.3e18 => {
                    let whole = (if up { real.ceil() } else { real.floor() }) as i128;
                    Ok(whole + if out && whole as f64 == real { step } else { 0 })
                }
                Bound::Real(_) => Err("bounds past what 64 bits hold are not supported".into()),
            }
        };
        let (mut min, mut max) = (None::<i128>, None::<i128>);
        for &(bound, out) in &self.least {
            let whole = inside(bound, out, true)?;
            min = Some(min.map_or(whole, |min| min.max(whole)));
        }
        for &(bound, out) in &self.most {
            let whole = inside(bound, out, false)?;
            max = Some(max.map_or(whole, |max| max.min(whole)));
        }
        if let (Some(min), Some(max)) = (min, max) {
            if min > max {
                return Err("no whole number is within the bounds".into());
            }
        }
        let held = |bound: Option<i128>| -> Result<Option<i64>, Failure> {
            bound
                .map(|bound| i64::try_from(bound).map_err(|_| "bounds past what 64 bits hold are not supported".into()))
                .transpose()
        };
        Ok(Range { min: held(min)?, max: held(max)? })
    }

    /// Whether a value written out (of an `enum`, a `const`) is within them. Numbers are compared
    /// as whole numbers where both are, as 64-bit floating point otherwise.
    fn admit(&self, value: &Value) -> bool {
        match value {
            Value::String(text) => self.length.is_none_or(|(min, max)| {
                let count = text.chars().count() as u64;
                count >= min as u64 && count <= max as u64
            }),
            Value::Number(number) => {
                let whole = number.as_i64().map(i128::from).or(number.as_u64().map(i128::from));
                let real = number.as_f64().unwrap_or(f64::NAN);
                let compare = |bound: Bound| match (whole, bound) {
                    (Some(whole), Bound::Whole(bound)) => whole.partial_cmp(&bound),
                    (_, Bound::Whole(bound)) => real.partial_cmp(&(bound as f64)),
                    (_, Bound::Real(bound)) => real.partial_cmp(&bound),
                };
                use std::cmp::Ordering::{Equal, Greater, Less};
                self.least.iter().all(|&(bound, out)| match compare(bound) {
                    Some(Greater) => true,
                    Some(Equal) => !out,
                    _ => false,
                }) && self.most.iter().all(|&(bound, out)| match compare(bound) {
                    Some(Less) => true,
                    Some(Equal) => !out,
                    _ => false,
                })
            }
            _ => true,
        }
    }
}

struct Object {
    /// Each property's key as JSON writes it, after its opening quote and with its closing one
    keys: u32,
    values: Vec<u32>,
    required: u64,
    /// What a value of a key that is no property may be; `None` if there may be no such key
    additional: Option<u32>,
}

struct Items {
    items: u32,
    min: u64,
    max: u64,
}

/// What an answer may be. See the [module](self).
pub struct Grammar {
    kinds: Vec<Kinds>,
    objects: Vec<Object>,
    arrays: Vec<Items>,
    tries: Vec<Trie>,
    /// The fewest and the most characters of the strings whose length is held
    lengths: Vec<(u32, u32)>,
    ranges: Vec<Range>,
    root: u32,
    /// While a schema is read: the values that are one of several others (`anyOf`, `$ref`), by
    /// their places among `kinds`; put together once all are read ([`Grammar::finish`])
    unions: HashMap<u32, Vec<u32>>,
}

const VALUE: u8 = 1;
const LITERAL: u8 = 2;
const STRING: u8 = 3;
const NUMBER: u8 = 4;
const OBJECT: u8 = 5;
const ARRAY: u8 = 6;

// an object's or an array's frame: after its opening bracket, after a value, after a comma, and
// for an object after a key and after the colon
const OPEN: u16 = 0;
const AFTER_VALUE: u16 = 1;
const AFTER_COMMA: u16 = 2;
const AFTER_KEY: u16 = 3;
const IN_VALUE: u16 = 4;

/// One level of what is being read.
///
/// - `VALUE`: a value is to start; `node` is its [`Kinds`].
/// - `LITERAL`: `node` is the node of trie `mask`.
/// - `STRING`: `a` has the bytes the character being read still needs (bits 0 to 2: 1 to 3, or
///   4 to 7 where the second byte is held to less by the first) and where an
///   escape is (bits 3 to 5: 1 after the backslash, 2 to 5 with that many hexadecimal digits
///   less one to come). `flag` 1 for an object's key: `node` is then the node of the keys' trie
///   `mask`, or `NONE` once the key is none of the schema's. A value whose length is held has in
///   `mask` its place among the grammar's `lengths` and one (the upper half) and the characters
///   it has (the lower half), and in `a` what [`in_held`] keeps above bit 5.
/// - `NUMBER`: `a` has the phase (bits 0 to 3) and the digits so far; `flag` bit 0 for whole
///   numbers. One that is held has in `node` its place among the grammar's `ranges` and one, in
///   `mask` what its digits are so far (`u64::MAX` past 64 bits), and bit 1 of `flag` for a
///   minus sign.
/// - `OBJECT`: `node` is the [`Object`], `mask` the properties read, `a` the phase (bits 0 to 2)
///   and the property whose key was read.
/// - `ARRAY`: `node` is the [`Items`], `mask` the items read, `a` the phase.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Default, Debug)]
struct Frame {
    mask: u64,
    node: u32,
    a: u16,
    kind: u8,
    flag: u8,
}

/// Where an answer is: what [`Grammar::step`] reads the next byte from. Small and copied freely;
/// two answers that can go on the same way have equal states.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct State {
    frames: [Frame; DEPTH],
    depth: u8,
    /// White space characters in a row
    space: u8,
    done: bool,
}

/// What a byte does to a [`State`].
// the state is returned by value: it is read at once, and a box would cost an allocation a byte
#[allow(clippy::large_enum_variant)]
pub enum Step {
    /// Taken, and the state is as it was (a character inside a string)
    Same,
    To(State),
    /// The answer cannot go on with this byte
    No,
}

fn is_space(byte: u8) -> bool {
    matches!(byte, b' ' | b'\n' | b'\r' | b'\t')
}

/// A string's `a` after `byte`, or `None` for a byte a string cannot have there. The closing
/// quote and the backslash that opens an escape are the caller's.
fn in_string(a: u16, byte: u8) -> Option<u16> {
    let (need, escape) = (a & 7, (a >> 3) & 7);
    if escape == 1 {
        return match byte {
            b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => Some(0),
            b'u' => Some(5 << 3),
            _ => None,
        };
    }
    if escape >= 2 {
        return byte.is_ascii_hexdigit().then_some(if escape == 2 { 0 } else { (escape - 1) << 3 });
    }
    // UTF-8 and nothing else: no character written longer than it is, no half of a surrogate
    // pair, none past U+10FFFF. What reads the answer would make of those something else
    match need {
        0 => match byte {
            b'\\' => Some(1 << 3),
            0x20..=0x7f => Some(0),
            0xc2..=0xdf => Some(1),
            0xe0 => Some(AFTER_E0),
            0xed => Some(AFTER_ED),
            0xe1..=0xef => Some(2),
            0xf0 => Some(AFTER_F0),
            0xf1..=0xf3 => Some(3),
            0xf4 => Some(AFTER_F4),
            _ => None,
        },
        AFTER_E0 => (0xa0..=0xbf).contains(&byte).then_some(1),
        AFTER_ED => (0x80..=0x9f).contains(&byte).then_some(1),
        AFTER_F0 => (0x90..=0xbf).contains(&byte).then_some(2),
        AFTER_F4 => (0x80..=0x8f).contains(&byte).then_some(2),
        _ => (0x80..=0xbf).contains(&byte).then_some(need - 1),
    }
}

// what a character still needs, where its second byte is not any of `0x80..=0xbf`: after the
// first byte named
const AFTER_E0: u16 = 4;
const AFTER_ED: u16 = 5;
const AFTER_F0: u16 = 6;
const AFTER_F4: u16 = 7;

// in the `a` of a string whose length is held, above what `in_string` keeps: a `\u` escape began
// with `d`; it is the second half of a surrogate pair (`dc00` to `dfff`), or the first (`d800`
// to `dbff`); the character before was such a first half; only a second half may come, since
// the string has all its characters
const BEGAN_D: u16 = 1 << 6;
const SECOND: u16 = 1 << 7;
const FIRST: u16 = 1 << 8;
const AFTER_FIRST: u16 = 1 << 9;
const SECOND_ONLY: u16 = 1 << 10;

/// [`in_string`] for a string of at most `max` characters that has `count`: its `a` and its
/// count after `byte`. A character counts once its last byte is read, and the second `\u` escape
/// of a surrogate pair does not: the pair is one character.
fn in_held(a: u16, byte: u8, count: u32, max: u32) -> Option<(u16, u32)> {
    let within = a & 63;
    let (need, escape) = (within & 7, within >> 3);
    let after_first = a & AFTER_FIRST;
    if within == 0 {
        if byte == b'\\' {
            return match (count < max, after_first != 0) {
                (true, _) => Some(((1 << 3) | after_first, count)),
                // full, but for the half that completes its last character
                (false, true) => Some(((1 << 3) | after_first | SECOND_ONLY, count)),
                (false, false) => None,
            };
        }
        if count >= max {
            return None;
        }
        let next = in_string(0, byte)?;
        return Some((next, count + u32::from(next == 0)));
    }
    if need > 0 {
        let next = in_string(within, byte)?;
        return Some((next, count + u32::from(next == 0)));
    }
    let second_only = a & SECOND_ONLY != 0;
    let hex = byte.is_ascii_hexdigit();
    match escape {
        1 if byte == b'u' => Some(((5 << 3) | (a & (AFTER_FIRST | SECOND_ONLY)), count)),
        1 => {
            in_string(within, byte).filter(|_| !second_only)?;
            Some((0, count + 1))
        }
        // the four digits
        5 => {
            let d = matches!(byte, b'd' | b'D');
            (hex && (d || !second_only))
                .then_some(((4 << 3) | (a & (AFTER_FIRST | SECOND_ONLY)) | if d { BEGAN_D } else { 0 }, count))
        }
        4 => {
            let d = a & BEGAN_D != 0;
            let second = d && matches!(byte, b'c'..=b'f' | b'C'..=b'F');
            let first = d && matches!(byte, b'8' | b'9' | b'a' | b'b' | b'A' | b'B');
            let half = match (second, first) {
                (true, _) => SECOND,
                (_, true) => FIRST,
                _ => 0,
            };
            (hex && (second || !second_only)).then_some(((3 << 3) | after_first | half, count))
        }
        3 => hex.then_some(((2 << 3) | (a & (AFTER_FIRST | SECOND | FIRST)), count)),
        _ if !hex => None,
        _ if a & SECOND != 0 && after_first != 0 => Some((0, count)),
        _ => Some((if a & FIRST != 0 { AFTER_FIRST } else { 0 }, count + 1)),
    }
}

/// A number's phase after `byte`: 0 after the sign, 1 after a leading zero, 2 in the whole part,
/// 3 after the point, 4 in the fraction, 5 after the `e`, 6 after its sign, 7 in the exponent.
fn in_number(phase: u16, byte: u8, whole: bool) -> Option<u16> {
    let digit = byte.is_ascii_digit();
    match (phase, byte) {
        (0, b'0') => Some(1),
        (0, _) if digit => Some(2),
        (2, _) if digit => Some(2),
        (1 | 2, b'.') if !whole => Some(3),
        (3 | 4, _) if digit => Some(4),
        (1 | 2 | 4, b'e' | b'E') if !whole => Some(5),
        (5, b'+' | b'-') => Some(6),
        (5..=7, _) if digit => Some(7),
        _ => None,
    }
}

fn number_may_end(phase: u16) -> bool {
    matches!(phase, 1 | 2 | 4 | 7)
}

impl Grammar {
    fn empty() -> Grammar {
        Grammar {
            kinds: Vec::new(),
            objects: Vec::new(),
            arrays: Vec::new(),
            tries: Vec::new(),
            lengths: Vec::new(),
            ranges: Vec::new(),
            root: 0,
            unions: HashMap::new(),
        }
    }

    /// Any JSON object: `{"type": "json_object"}` of the OpenAI interface.
    pub fn object() -> Grammar {
        let mut grammar = Grammar::empty();
        let any = grammar.any();
        let object = grammar.kinds[any as usize].object;
        grammar.root = grammar.push(Kinds { object, ..Kinds::default() });
        grammar.tries();
        grammar
    }

    /// The values a JSON Schema accepts, within what the [module](self) says of it; an error
    /// that names what is not supported.
    pub fn from_schema(schema: &Value) -> Result<Grammar, Failure> {
        let mut grammar = Grammar::empty();
        let mut refs = HashMap::new();
        grammar.root = grammar.compile(schema, schema, &mut refs)?;
        let unions: Vec<u32> = grammar.unions.keys().copied().collect();
        let mut state = HashMap::new();
        for at in unions {
            grammar.unite(at, &mut state)?;
        }
        grammar.unions.clear();
        grammar.tries();
        Ok(grammar)
    }

    fn push(&mut self, kinds: Kinds) -> u32 {
        self.kinds.push(kinds);
        self.kinds.len() as u32 - 1
    }

    /// Any JSON value.
    fn any(&mut self) -> u32 {
        let at = self.push(Kinds::default());
        let keys = self.tries.len() as u32;
        self.tries.push(Trie::new());
        self.objects.push(Object { keys, values: Vec::new(), required: 0, additional: Some(at) });
        self.arrays.push(Items { items: at, min: 0, max: u64::MAX });
        self.kinds[at as usize] = Kinds {
            literals: vec![b"true".to_vec(), b"false".to_vec(), b"null".to_vec()],
            trie: None,
            string: true,
            number: Some(false),
            object: Some(self.objects.len() as u32 - 1),
            array: Some(self.arrays.len() as u32 - 1),
            length: None,
            range: None,
        };
        at
    }

    /// Puts the value at `at` together from the values it is one of, those that are such values
    /// themselves first. `state` has `false` for one being put together and `true` for one done.
    fn unite(&mut self, at: u32, state: &mut HashMap<u32, bool>) -> Result<(), Failure> {
        match state.get(&at) {
            Some(true) => return Ok(()),
            Some(false) => return Err("a `$ref` that leads back to itself with nothing read between".into()),
            None => {}
        }
        let Some(members) = self.unions.get(&at).cloned() else { return Ok(()) };
        state.insert(at, false);
        let mut all = Kinds::default();
        for member in members {
            self.unite(member, state)?;
            let one = self.kinds[member as usize].clone();
            let clash = (all.string && one.string)
                || (all.number.is_some() && one.number.is_some())
                || (all.object.is_some() && one.object.is_some())
                || (all.array.is_some() && one.array.is_some());
            all.string |= one.string;
            all.number = all.number.or(one.number);
            all.object = all.object.or(one.object);
            all.array = all.array.or(one.array);
            all.length = all.length.or(one.length);
            all.range = all.range.or(one.range);
            all.literals.extend(one.literals);
            if clash || !told_apart(&all) {
                return Err("`anyOf` of alternatives that can start with the same character is not supported".into());
            }
        }
        all.literals.sort();
        all.literals.dedup();
        self.kinds[at as usize] = all;
        state.insert(at, true);
        Ok(())
    }

    /// The literals' tries.
    fn tries(&mut self) {
        for at in 0..self.kinds.len() {
            if !self.kinds[at].literals.is_empty() {
                let mut trie = Trie::new();
                for (number, literal) in self.kinds[at].literals.iter().enumerate() {
                    trie.insert(literal, number as u32, 0);
                }
                self.kinds[at].trie = Some(self.tries.len() as u32);
                self.tries.push(trie);
            }
        }
    }

    fn compile(&mut self, schema: &Value, root: &Value, refs: &mut HashMap<String, u32>) -> Result<u32, Failure> {
        const REFUSED: &[&str] = &[
            "pattern",
            "multipleOf",
            "allOf",
            "not",
            "if",
            "then",
            "else",
            "patternProperties",
            "propertyNames",
            "prefixItems",
            "contains",
            "minContains",
            "maxContains",
            "uniqueItems",
            "minProperties",
            "maxProperties",
            "dependentRequired",
            "dependentSchemas",
            "unevaluatedProperties",
            "unevaluatedItems",
            "$dynamicRef",
        ];
        let schema = match schema {
            Value::Bool(true) => return Ok(self.any()),
            Value::Object(schema) => schema,
            _ => return Err("a schema is an object, or `true`".into()),
        };
        if let Some(keyword) = REFUSED.iter().find(|keyword| schema.contains_key(**keyword)) {
            return Err(format!("`{keyword}` in a schema is not supported").into());
        }
        let limits = Limits::read(schema)?;
        if let Some(beside) = ["$ref", "anyOf", "oneOf"].into_iter().find(|key| schema.contains_key(*key)) {
            if let Some(keyword) = Limits::named(schema) {
                return Err(format!("`{keyword}` beside `{beside}` is not supported").into());
            }
        }
        if let Some(target) = schema.get("$ref") {
            let target = target.as_str().ok_or("`$ref` is a string")?;
            if let Some(&known) = refs.get(target) {
                return Ok(known);
            }
            let found = target
                .strip_prefix('#')
                .filter(|path| path.starts_with("/$defs/") || path.starts_with("/definitions/") || path.is_empty())
                .and_then(|path| root.pointer(path))
                .ok_or_else(|| {
                    format!("`$ref` {target:?}: only `#`, `#/$defs/...` and `#/definitions/...` that exist")
                })?;
            // the place is known before the schema is read: it may name itself
            let at = self.push(Kinds::default());
            refs.insert(target.to_string(), at);
            let made = self.compile(found, root, refs)?;
            self.unions.insert(at, vec![made]);
            return Ok(at);
        }
        let literal = |value: &Value| serde_json::to_vec(value).map_err(Failure::from);
        if let Some(value) = schema.get("const") {
            if !limits.admit(value) {
                return Err("the `const` is outside the lengths or bounds beside it".into());
            }
            return Ok(self.push(Kinds { literals: vec![literal(value)?], ..Kinds::default() }));
        }
        if let Some(values) = schema.get("enum") {
            let values = values.as_array().filter(|values| !values.is_empty()).ok_or("`enum` is a list of values")?;
            let literals =
                values.iter().filter(|value| limits.admit(value)).map(literal).collect::<Result<Vec<_>, _>>()?;
            if literals.is_empty() {
                return Err("every value of the `enum` is outside the lengths or bounds beside it".into());
            }
            return Ok(self.push(Kinds { literals, ..Kinds::default() }));
        }
        if let Some(alternatives) = schema.get("anyOf").or(schema.get("oneOf")) {
            let alternatives =
                alternatives.as_array().filter(|list| !list.is_empty()).ok_or("`anyOf` is a list of schemas")?;
            let mut members = Vec::new();
            for alternative in alternatives {
                members.push(self.compile(alternative, root, refs)?);
            }
            let at = self.push(Kinds::default());
            self.unions.insert(at, members);
            return Ok(at);
        }
        let mut types: Vec<&str> = match schema.get("type") {
            None => Vec::new(),
            Some(Value::String(one)) => vec![one.as_str()],
            Some(Value::Array(list)) if list.iter().all(Value::is_string) => {
                list.iter().filter_map(Value::as_str).collect()
            }
            Some(_) => return Err("`type` is a name or a list of names".into()),
        };
        if types.is_empty() {
            let of_object = ["properties", "required", "additionalProperties"].iter().any(|k| schema.contains_key(*k));
            let of_array = ["items", "minItems", "maxItems"].iter().any(|k| schema.contains_key(*k));
            if limits.bounded() {
                return Err("bounds on numbers need a `type`, and are supported for \"integer\"".into());
            }
            match (of_object, of_array) {
                (false, false) => {
                    // any value, and if it is a string its length held: not those inside it
                    let any = self.any();
                    let length = self.length(&limits);
                    return Ok(match length {
                        Some(_) => self.push(Kinds { length, ..self.kinds[any as usize].clone() }),
                        None => any,
                    });
                }
                _ if limits.length.is_some() => {
                    return Err(
                        "`minLength` and `maxLength` beside an object's or an array's keywords need a `type`".into()
                    )
                }
                (true, false) => types.push("object"),
                (false, true) => types.push("array"),
                (true, true) => {
                    return Err("a schema of both an object's and an array's keywords needs a `type`".into())
                }
            }
        }
        let mut kinds = Kinds::default();
        for name in types {
            match name {
                "string" => kinds.string = true,
                "number" => kinds.number = Some(false),
                "integer" => kinds.number = kinds.number.or(Some(true)),
                "boolean" => kinds.literals.extend([b"true".to_vec(), b"false".to_vec()]),
                "null" => kinds.literals.push(b"null".to_vec()),
                "object" => {
                    let mut keys = Trie::new();
                    let (mut values, mut names) = (Vec::new(), Vec::<String>::new());
                    let empty = serde_json::Map::new();
                    let properties = match schema.get("properties") {
                        None => &empty,
                        Some(Value::Object(properties)) => properties,
                        Some(_) => return Err("`properties` is an object".into()),
                    };
                    let required: Vec<&str> = match schema.get("required") {
                        None => Vec::new(),
                        Some(Value::Array(list)) if list.iter().all(Value::is_string) => {
                            list.iter().filter_map(Value::as_str).collect()
                        }
                        Some(_) => return Err("`required` is a list of names".into()),
                    };
                    // first the required properties in the order `required` has them, then the others
                    for name in required.iter().copied().chain(properties.keys().map(String::as_str)) {
                        if names.iter().any(|known| known == name) {
                            continue;
                        }
                        if names.len() == MAX_PROPERTIES {
                            return Err(
                                format!("an object of more than {MAX_PROPERTIES} properties is not supported").into()
                            );
                        }
                        let value = match properties.get(name) {
                            Some(schema) => self.compile(schema, root, refs)?,
                            None => self.any(),
                        };
                        let written = serde_json::to_vec(name)?;
                        keys.insert(&written[1..], names.len() as u32, 1 << names.len());
                        values.push(value);
                        names.push(name.to_string());
                    }
                    let additional = match schema.get("additionalProperties") {
                        Some(Value::Bool(false)) => None,
                        None | Some(Value::Bool(true)) => Some(self.any()),
                        Some(schema) => Some(self.compile(schema, root, refs)?),
                    };
                    // the required ones are the first of `names`, each once
                    let mut distinct = required.clone();
                    distinct.sort_unstable();
                    distinct.dedup();
                    let required = match distinct.len() {
                        MAX_PROPERTIES => u64::MAX,
                        count => (1u64 << count) - 1,
                    };
                    self.tries.push(keys);
                    self.objects.push(Object { keys: self.tries.len() as u32 - 1, values, required, additional });
                    kinds.object = Some(self.objects.len() as u32 - 1);
                }
                "array" => {
                    let items = match schema.get("items") {
                        None => self.any(),
                        Some(items) => self.compile(items, root, refs)?,
                    };
                    let count = |key: &str, otherwise: u64| -> Result<u64, Failure> {
                        match schema.get(key) {
                            None => Ok(otherwise),
                            Some(value) => value.as_u64().ok_or_else(|| format!("`{key}` is a whole number").into()),
                        }
                    };
                    let (min, max) = (count("minItems", 0)?, count("maxItems", u64::MAX)?);
                    if min > max {
                        return Err("`minItems` is more than `maxItems`".into());
                    }
                    self.arrays.push(Items { items, min, max });
                    kinds.array = Some(self.arrays.len() as u32 - 1);
                }
                other => return Err(format!("the type {other:?} is not one of JSON Schema's").into()),
            }
        }
        // of a type that is no string the lengths say nothing, and the bounds of one that is no number
        if kinds.string {
            kinds.length = self.length(&limits);
        }
        if limits.bounded() {
            match kinds.number {
                Some(true) => {
                    self.ranges.push(limits.range()?);
                    kinds.range = Some(self.ranges.len() as u32 - 1);
                }
                Some(false) => {
                    return Err(
                        "`minimum` and `maximum` of a `number` are not supported: of an `integer` they are".into()
                    )
                }
                None => {}
            }
        }
        Ok(self.push(kinds))
    }

    /// The place among `lengths` of the lengths `limits` has, if it has any.
    fn length(&mut self, limits: &Limits) -> Option<u32> {
        let length = limits.length?;
        self.lengths.push(length);
        Some(self.lengths.len() as u32 - 1)
    }

    /// The fewest and the most characters of the string a frame reads, and how many it has, if
    /// its length is held.
    fn held(&self, frame: &Frame) -> Option<(u32, u32, u32)> {
        if frame.kind != STRING || frame.flag != 0 || frame.mask == 0 {
            return None;
        }
        let (min, max) = self.lengths[(frame.mask >> 32) as usize - 1];
        Some((min, max, frame.mask as u32))
    }

    /// What a number's frame may be without its sign ([`Range::magnitudes`]), if it is held.
    fn bounds(&self, frame: &Frame) -> Option<(u64, Option<u64>)> {
        match frame.node {
            0 => None,
            range => self.ranges[range as usize - 1].magnitudes(frame.flag & 2 != 0),
        }
    }

    /// Whether the number a frame reads can end where it is.
    fn number_ends(&self, frame: &Frame) -> bool {
        number_may_end(frame.a & 15)
            && (frame.node == 0 || self.bounds(frame).is_some_and(|(least, most)| within(frame.mask, least, most)))
    }

    /// Before the first byte of an answer.
    pub fn start(&self) -> State {
        let mut state = State { frames: [Frame::default(); DEPTH], depth: 1, space: 0, done: false };
        state.frames[0] = Frame { kind: VALUE, node: self.root, ..Frame::default() };
        state
    }

    /// Whether the answer can end where `state` is.
    pub fn complete(&self, state: &State) -> bool {
        let mut state = *state;
        loop {
            if state.depth == 0 {
                return state.done;
            }
            let top = state.frames[state.depth as usize - 1];
            let ends = match top.kind {
                LITERAL => self.tries[top.mask as usize].end[top.node as usize] != NONE,
                NUMBER => self.number_ends(&top),
                _ => false,
            };
            if !ends {
                return false;
            }
            self.pop(&mut state);
        }
    }

    /// Whether the answer at `state` is inside text of its own: a string that is no key or value
    /// the schema writes out, or a number. Anywhere else what comes next is one of a few things
    /// the grammar knows: so it is in a string that has all the characters it may have, and in
    /// a whole number no digit can follow.
    pub fn open(&self, state: &State) -> bool {
        if state.depth == 0 {
            return false;
        }
        let top = &state.frames[state.depth as usize - 1];
        match top.kind {
            STRING => match self.held(top) {
                Some((_, max, count)) => count < max || top.a != 0,
                None => top.flag == 0 || top.node == NONE,
            },
            NUMBER => match self.bounds(top) {
                Some((least, most)) => {
                    let (phase, digits) = (top.a & 15, top.a >> 4);
                    phase != 1
                        && digits < MAX_DIGITS
                        && (0..10).any(|digit| {
                            (digit > 0 || phase == 2)
                                && reaches(top.mask.saturating_mul(10).saturating_add(digit), digits + 1, least, most)
                        })
                }
                None => true,
            },
            _ => false,
        }
    }

    /// `state` after `byte`.
    pub fn step(&self, state: &State, byte: u8) -> Step {
        if state.depth > 0 {
            let top = &state.frames[state.depth as usize - 1];
            let plain = (0x20..0x80).contains(&byte) && byte != b'"' && byte != b'\\';
            // a string whose length is held is one character further
            if top.kind == STRING && top.a == 0 && top.node == NONE && plain && (top.flag == 1 || top.mask == 0) {
                return Step::Same;
            }
        }
        let mut next = *state;
        match self.advance(&mut next, byte) {
            true => Step::To(next),
            false => Step::No,
        }
    }

    /// `state` after `bytes`, or `None` if the answer cannot go on with them.
    pub fn feed(&self, state: &State, bytes: &[u8]) -> Option<State> {
        let mut state = *state;
        for &byte in bytes {
            match self.step(&state, byte) {
                Step::Same => {}
                Step::To(next) => state = next,
                Step::No => return None,
            }
        }
        Some(state)
    }

    /// Takes the top frame away: a value has ended, and what holds it is told.
    fn pop(&self, state: &mut State) {
        state.depth -= 1;
        state.frames[state.depth as usize] = Frame::default();
        if state.depth == 0 {
            state.done = true;
            return;
        }
        let holder = &mut state.frames[state.depth as usize - 1];
        match holder.kind {
            OBJECT => {
                let property = holder.a >> 3;
                if property != ADDITIONAL {
                    holder.mask |= 1 << property;
                }
                holder.a = AFTER_VALUE;
            }
            _ => {
                holder.mask += 1;
                holder.a = AFTER_VALUE;
            }
        }
    }

    fn push_frame(&self, state: &mut State, frame: Frame) -> bool {
        if state.depth as usize == DEPTH {
            return false;
        }
        state.frames[state.depth as usize] = frame;
        state.depth += 1;
        true
    }

    fn space(&self, state: &mut State) -> bool {
        state.space += 1;
        state.space <= MAX_SPACE
    }

    fn advance(&self, state: &mut State, byte: u8) -> bool {
        loop {
            if state.depth == 0 {
                return false;
            }
            let at = state.depth as usize - 1;
            let frame = state.frames[at];
            match frame.kind {
                VALUE => {
                    if is_space(byte) {
                        return self.space(state);
                    }
                    state.space = 0;
                    let kinds = &self.kinds[frame.node as usize];
                    if let Some(trie) = kinds.trie {
                        if let Some(node) = self.tries[trie as usize].child(0, byte) {
                            state.frames[at] = Frame { kind: LITERAL, node, mask: trie as u64, ..Frame::default() };
                            return true;
                        }
                    }
                    state.frames[at] = match byte {
                        b'"' if kinds.string => {
                            let mask = kinds.length.map_or(0, |length| (length as u64 + 1) << 32);
                            Frame { kind: STRING, node: NONE, mask, ..Frame::default() }
                        }
                        b'-' | b'0'..=b'9' if kinds.number.is_some() => {
                            let phase = match byte {
                                b'-' => 0,
                                b'0' => 1,
                                _ => 2,
                            };
                            let digits = u16::from(byte != b'-');
                            let flag = u8::from(kinds.number == Some(true));
                            let mut frame = Frame { kind: NUMBER, a: phase | digits << 4, flag, ..Frame::default() };
                            if let Some(range) = kinds.range {
                                // a sign some number within the bounds has, a digit one starts with
                                let negative = byte == b'-';
                                let value = u64::from(byte.wrapping_sub(b'0'));
                                match self.ranges[range as usize].magnitudes(negative) {
                                    Some(_) if negative => frame.flag |= 2,
                                    Some((least, most)) if reaches(value, 1, least, most) => frame.mask = value,
                                    _ => return false,
                                }
                                frame.node = range + 1;
                            }
                            frame
                        }
                        b'{' => match kinds.object {
                            Some(object) => Frame { kind: OBJECT, node: object, ..Frame::default() },
                            None => return false,
                        },
                        b'[' => match kinds.array {
                            Some(array) => Frame { kind: ARRAY, node: array, ..Frame::default() },
                            None => return false,
                        },
                        _ => return false,
                    };
                    return true;
                }
                LITERAL => {
                    let trie = &self.tries[frame.mask as usize];
                    if let Some(node) = trie.child(frame.node, byte) {
                        state.frames[at].node = node;
                        return true;
                    }
                    if trie.end[frame.node as usize] == NONE {
                        return false;
                    }
                    // the literal ended before this byte
                    self.pop(state);
                }
                NUMBER => {
                    let (phase, digits) = (frame.a & 15, frame.a >> 4);
                    match in_number(phase, byte, frame.flag & 1 == 1) {
                        Some(next) => {
                            let digits = digits + u16::from(byte.is_ascii_digit());
                            // a point or an exponent only where the digit it needs still fits
                            if digits > MAX_DIGITS || (digits == MAX_DIGITS && matches!(next, 3 | 5)) {
                                return false;
                            }
                            if let Some((least, most)) = self.bounds(&frame) {
                                // a whole number: the byte is a digit. No `-0`, and no digit from
                                // which nothing within the bounds can be written
                                let value = frame.mask.saturating_mul(10).saturating_add(u64::from(byte - b'0'));
                                if next == 1 || !reaches(value, digits, least, most) {
                                    return false;
                                }
                                state.frames[at].mask = value;
                            }
                            state.frames[at].a = next | digits << 4;
                            return true;
                        }
                        None if self.number_ends(&frame) => self.pop(state),
                        None => return false,
                    }
                }
                STRING => return self.string(state, at, frame, byte),
                OBJECT => {
                    if is_space(byte) {
                        return self.space(state);
                    }
                    state.space = 0;
                    let object = &self.objects[frame.node as usize];
                    let keys = &self.tries[object.keys as usize];
                    let left = object.additional.is_some() || keys.below[0] & !frame.mask != 0;
                    return match (frame.a & 7, byte) {
                        (OPEN | AFTER_COMMA, b'"') if left => self.push_frame(
                            state,
                            Frame { kind: STRING, flag: 1, node: 0, mask: object.keys as u64, ..Frame::default() },
                        ),
                        (OPEN | AFTER_VALUE, b'}') if object.required & !frame.mask == 0 => {
                            self.pop(state);
                            true
                        }
                        (AFTER_VALUE, b',') if left => {
                            state.frames[at].a = AFTER_COMMA;
                            true
                        }
                        (AFTER_KEY, b':') => {
                            let property = frame.a >> 3;
                            let value = match property {
                                ADDITIONAL => object.additional,
                                property => object.values.get(property as usize).copied(),
                            };
                            let Some(value) = value else { return false };
                            state.frames[at].a = IN_VALUE | property << 3;
                            self.push_frame(state, Frame { kind: VALUE, node: value, ..Frame::default() })
                        }
                        _ => false,
                    };
                }
                ARRAY => {
                    if is_space(byte) {
                        return self.space(state);
                    }
                    let items = &self.arrays[frame.node as usize];
                    match (frame.a, byte) {
                        (OPEN | AFTER_VALUE, b']') if frame.mask >= items.min => {
                            state.space = 0;
                            self.pop(state);
                            return true;
                        }
                        (AFTER_VALUE, b',') if frame.mask < items.max => {
                            state.space = 0;
                            state.frames[at].a = AFTER_COMMA;
                            return true;
                        }
                        // an item starts with this byte
                        (OPEN, _) if items.max > 0 => {}
                        (AFTER_COMMA, _) => {}
                        _ => return false,
                    }
                    state.frames[at].a = IN_VALUE;
                    if !self.push_frame(state, Frame { kind: VALUE, node: items.items, ..Frame::default() }) {
                        return false;
                    }
                }
                _ => return false,
            }
        }
    }

    /// A byte inside a string: a value, or a key of the object under it.
    fn string(&self, state: &mut State, at: usize, frame: Frame, byte: u8) -> bool {
        let mut frame = frame;
        if let Some((min, max, count)) = self.held(&frame) {
            if byte == b'"' && frame.a & 63 == 0 {
                if count < min {
                    return false;
                }
                self.pop(state);
                return true;
            }
            let Some((a, count)) = in_held(frame.a, byte, count, max) else { return false };
            state.frames[at].a = a;
            state.frames[at].mask = (frame.mask >> 32 << 32) | count as u64;
            return true;
        }
        if frame.flag == 1 && frame.node != NONE {
            let holder = state.frames[at - 1];
            let object = &self.objects[holder.node as usize];
            let keys = &self.tries[frame.mask as usize];
            match keys.child(frame.node, byte) {
                // a key of the schema goes on, if one not read yet is that way, or any key may come
                Some(node) if object.additional.is_some() || keys.below[node as usize] & !holder.mask != 0 => {
                    let property = keys.end[node as usize];
                    if property != NONE {
                        // its closing quote: a property is read once
                        if holder.mask & (1 << property) != 0 {
                            return false;
                        }
                        state.depth -= 1;
                        state.frames[at] = Frame::default();
                        state.frames[at - 1].a = AFTER_KEY | (property as u16) << 3;
                        return true;
                    }
                    let Some(a) = in_string(frame.a, byte) else { return false };
                    state.frames[at].node = node;
                    state.frames[at].a = a;
                    return true;
                }
                _ if object.additional.is_none() => return false,
                // some other key from here on
                _ => {
                    frame.node = NONE;
                    state.frames[at].node = NONE;
                }
            }
        }
        if byte == b'"' && frame.a == 0 {
            if frame.flag == 1 {
                state.depth -= 1;
                state.frames[at] = Frame::default();
                state.frames[at - 1].a = AFTER_KEY | ADDITIONAL << 3;
            } else {
                self.pop(state);
            }
            return true;
        }
        match in_string(frame.a, byte) {
            Some(a) => {
                state.frames[at].a = a;
                true
            }
            None => false,
        }
    }
}

/// Whether the literals of `kinds` start with characters no other kind of value starts with.
fn told_apart(kinds: &Kinds) -> bool {
    kinds.literals.iter().all(|literal| match literal.first() {
        Some(b'"') => !kinds.string,
        Some(b'-' | b'0'..=b'9') => kinds.number.is_none(),
        Some(b'{') => kinds.object.is_none(),
        Some(b'[') => kinds.array.is_none(),
        _ => true,
    })
}

/// A model's tokens by the bytes they write, for [`Vocabulary::allowed`].
pub struct Vocabulary {
    all: Tokens,
    /// The tokens that are not among `plain`
    rest: Tokens,
    /// The tokens that write whole characters a string has as they are written (no quote, no
    /// backslash, no part of a character), those of the fewest characters first: most of a
    /// vocabulary. Between two characters of a string they are allowed as far as the string has
    /// room for their characters, which no walk through their bytes is needed to tell.
    plain: Vec<u32>,
    /// `plain[..plain_upto[n]]` are those of `n` characters or fewer, up to the longest
    plain_upto: Vec<u32>,
    tokens: Vec<Option<Vec<u8>>>,
}

/// A trie of tokens' bytes.
struct Tokens {
    /// A node's edges are `edges[starts[node]..starts[node + 1]]`
    edges: Vec<(u8, u32)>,
    starts: Vec<u32>,
    /// The tokens that end at each node: `ends[ends_at[node]..ends_at[node + 1]]`
    ends: Vec<u32>,
    ends_at: Vec<u32>,
}

/// How many characters `bytes` writes inside a string, if they are whole characters written as
/// they are.
fn plain_characters(bytes: &[u8]) -> Option<u32> {
    let (mut a, mut count) = (0u16, 0u32);
    for &byte in bytes {
        if matches!(byte, b'"' | b'\\') {
            return None;
        }
        a = in_string(a, byte)?;
        count += u32::from(a == 0);
    }
    (a == 0 && count > 0).then_some(count)
}

impl Tokens {
    fn new<'a>(tokens: impl Iterator<Item = (u32, &'a [u8])>) -> Tokens {
        let mut edges: Vec<Vec<(u8, u32)>> = vec![Vec::new()];
        let mut ends: Vec<Vec<u32>> = vec![Vec::new()];
        for (id, bytes) in tokens {
            let mut node = 0usize;
            for &byte in bytes {
                node = match edges[node].iter().find(|edge| edge.0 == byte) {
                    Some(edge) => edge.1 as usize,
                    None => {
                        let next = edges.len();
                        edges[node].push((byte, next as u32));
                        edges.push(Vec::new());
                        ends.push(Vec::new());
                        next
                    }
                };
            }
            ends[node].push(id);
        }
        let flat = |lists: &[Vec<u32>]| -> (Vec<u32>, Vec<u32>) {
            let mut at = Vec::with_capacity(lists.len() + 1);
            let mut all = Vec::new();
            for list in lists {
                at.push(all.len() as u32);
                all.extend_from_slice(list);
            }
            at.push(all.len() as u32);
            (all, at)
        };
        let (ends, ends_at) = flat(&ends);
        let mut starts = Vec::with_capacity(edges.len() + 1);
        let mut all = Vec::new();
        for list in &edges {
            starts.push(all.len() as u32);
            all.extend_from_slice(list);
        }
        starts.push(all.len() as u32);
        Tokens { edges: all, starts, ends, ends_at }
    }

    fn edges(&self, node: usize) -> &[(u8, u32)] {
        &self.edges[self.starts[node] as usize..self.starts[node + 1] as usize]
    }

    /// The tokens that end at `node`.
    fn ends(&self, node: usize) -> &[u32] {
        &self.ends[self.ends_at[node] as usize..self.ends_at[node + 1] as usize]
    }
}

impl Vocabulary {
    /// `tokens[id]` is what token `id` writes; `None` for a token that writes nothing an answer
    /// may have (a control token), which is never allowed.
    pub fn new(tokens: Vec<Option<Vec<u8>>>) -> Vocabulary {
        let written = || {
            let some = tokens.iter().enumerate().filter_map(|(id, token)| Some((id as u32, token.as_deref()?)));
            some.filter(|(_, bytes)| !bytes.is_empty())
        };
        let mut plain: Vec<(u32, u32)> =
            written().filter_map(|(id, bytes)| Some((plain_characters(bytes)?, id))).collect();
        plain.sort_unstable();
        let longest = plain.last().map_or(0, |(characters, _)| *characters as usize);
        let mut plain_upto = vec![0u32; longest + 1];
        for (characters, _) in &plain {
            plain_upto[*characters as usize] += 1;
        }
        for n in 1..plain_upto.len() {
            plain_upto[n] += plain_upto[n - 1];
        }
        Vocabulary {
            all: Tokens::new(written()),
            rest: Tokens::new(written().filter(|(_, bytes)| plain_characters(bytes).is_none())),
            plain: plain.into_iter().map(|(_, id)| id).collect(),
            plain_upto,
            tokens,
        }
    }

    /// How many token ids there are.
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// What token `id` writes.
    pub fn bytes(&self, id: u32) -> Option<&[u8]> {
        self.tokens.get(id as usize)?.as_deref()
    }

    /// Per token id, whether the answer at `state` can go on with it.
    pub fn allowed(&self, grammar: &Grammar, state: &State) -> Vec<bool> {
        let mut allowed = vec![false; self.tokens.len()];
        let mut tokens = &self.all;
        if state.depth > 0 {
            let top = &state.frames[state.depth as usize - 1];
            // between two characters of a string that is any text: the plain tokens the string
            // has room for, and what the others' bytes tell
            if top.kind == STRING && top.node == NONE && top.a & 63 == 0 {
                let room = match grammar.held(top) {
                    Some((_, max, count)) => (max - count) as usize,
                    None => usize::MAX,
                };
                let upto = self.plain_upto[room.min(self.plain_upto.len() - 1)] as usize;
                for &id in &self.plain[..upto] {
                    allowed[id as usize] = true;
                }
                tokens = &self.rest;
            }
        }
        self.walk(tokens, grammar, 0, state, &mut allowed);
        allowed
    }

    fn walk(&self, tokens: &Tokens, grammar: &Grammar, node: usize, state: &State, allowed: &mut [bool]) {
        if state.depth > 0 {
            let top = &state.frames[state.depth as usize - 1];
            if let Some((min, max, count)) = grammar.held(top) {
                return self.walk_held(tokens, grammar, node, state, (top.a, count), (min, max), allowed);
            }
        }
        for &(byte, child) in tokens.edges(node) {
            let child = child as usize;
            let next;
            let after = match grammar.step(state, byte) {
                Step::No => continue,
                Step::Same => state,
                Step::To(state) => {
                    next = state;
                    &next
                }
            };
            for &id in tokens.ends(child) {
                allowed[id as usize] = true;
            }
            self.walk(tokens, grammar, child, after, allowed);
        }
    }

    /// [`Vocabulary::walk`] inside a string whose length is held: `state` is where the string
    /// was entered, and `(a, count)` what its frame has by now. Most of the tokens are met here,
    /// and each character moves the state: only the frame's two numbers are carried, and the
    /// state is written out where the string ends.
    #[allow(clippy::too_many_arguments)]
    fn walk_held(
        &self,
        tokens: &Tokens,
        grammar: &Grammar,
        node: usize,
        state: &State,
        (a, count): (u16, u32),
        (min, max): (u32, u32),
        allowed: &mut [bool],
    ) {
        for &(byte, child) in tokens.edges(node) {
            let child = child as usize;
            if byte == b'"' && a & 63 == 0 {
                if count < min {
                    continue;
                }
                let mut ended = *state;
                grammar.pop(&mut ended);
                for &id in tokens.ends(child) {
                    allowed[id as usize] = true;
                }
                self.walk(tokens, grammar, child, &ended, allowed);
                continue;
            }
            let Some(next) = in_held(a, byte, count, max) else { continue };
            for &id in tokens.ends(child) {
                allowed[id as usize] = true;
            }
            self.walk_held(tokens, grammar, child, state, next, (min, max), allowed);
        }
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn takes(grammar: &Grammar, text: &str) -> bool {
        grammar.feed(&grammar.start(), text.as_bytes()).is_some_and(|state| grammar.complete(&state))
    }

    fn starts(grammar: &Grammar, text: &str) -> bool {
        grammar.feed(&grammar.start(), text.as_bytes()).is_some()
    }

    #[test]
    fn any_object() {
        let grammar = Grammar::object();
        for text in [
            "{}",
            r#"{"a": 1, "b": [true, false, null, -0.5e+3, "x\néé"], "c": {"d": {}}}"#,
            "{\n  \"a\" : \"\\\"\"\n}",
        ] {
            assert!(takes(&grammar, text), "{text}");
        }
        for text in [
            "[]",
            "1",
            r#"{"a": 01}"#,
            r#"{"a": "b" "c"}"#,
            r#"{"a": tru}"#,
            "{\"a\": \"\t\"}",
            r#"{"a":1} "#,
            r#"{a: 1}"#,
        ] {
            assert!(!takes(&grammar, text), "{text}");
        }
        // an answer that has not ended is not complete, and a string cannot end inside a character
        assert!(starts(&grammar, r#"{"a": [1, {"b": "#) && !takes(&grammar, r#"{"a": [1, {"b": "#));
        assert!(grammar.feed(&grammar.start(), b"{\"a\": \"\xc3\"").is_none());
        assert!(grammar.feed(&grammar.start(), b"{\"a\": \"\xc3\xa9\"").is_some());
    }

    #[test]
    fn a_schema_of_properties() {
        let grammar = Grammar::from_schema(&json!({
            "type": "object",
            "additionalProperties": false,
            "required": ["action", "reason", "due", "points", "sure"],
            "properties": {
                "action": {"type": "string", "enum": ["reply", "archive", "ignore"]},
                "reason": {"type": "string"},
                "due": {"type": ["string", "null"]},
                "points": {"type": "array", "items": {"type": "string"}, "maxItems": 2},
                "sure": {"type": "boolean"},
                "count": {"type": "integer"}
            }
        }))
        .unwrap();
        let good = r#"{"action": "reply", "reason": "他说"好"", "due": null, "points": ["a", "b"], "sure": true}"#;
        assert!(!takes(&grammar, good), "a quote inside a string ends it");
        for text in [
            r#"{"action": "reply", "reason": "他说\"好\"", "due": null, "points": ["a", "b"], "sure": true}"#,
            // any order, the optional property or not
            r#"{"sure":false,"count":-12,"points":[],"due":"2026-10-15","reason":"","action":"ignore"}"#,
        ] {
            assert!(takes(&grammar, text), "{text}");
        }
        for text in [
            r#"{"action": "reply", "reason": "", "due": null, "points": [], "sure": true, "other": 1}"#,
            r#"{"action": "delete", "reason": "", "due": null, "points": [], "sure": true}"#,
            r#"{"action": "reply", "reason": "", "due": null, "points": ["a", "b", "c"], "sure": true}"#,
            r#"{"action": "reply", "reason": "", "due": 3, "points": [], "sure": true}"#,
            r#"{"action": "reply", "reason": "", "due": null, "points": [], "sure": true, "count": 1.5}"#,
            // a property twice, and one missing
            r#"{"action": "reply", "action": "reply", "reason": "", "due": null, "points": [], "sure": true}"#,
            r#"{"action": "reply", "reason": "", "due": null, "points": []}"#,
        ] {
            assert!(!takes(&grammar, text), "{text}");
        }
        // no key starts that could only be one already read, and no comma once every property is
        assert!(!starts(&grammar, r#"{"action": "reply", "a"#));
        assert!(starts(&grammar, r#"{"sure": true, "count": 1, "#));
        let all = r#"{"action": "reply", "reason": "", "due": null, "points": [], "sure": true, "count": 1"#;
        assert!(starts(&grammar, all) && !starts(&grammar, &format!("{all},")));
    }

    #[test]
    fn other_keywords() {
        let grammar = Grammar::from_schema(&json!({
            "$defs": {"node": {"type": "object", "required": ["value"], "additionalProperties": false,
                "properties": {"value": {"type": "number"}, "next": {"anyOf": [{"$ref": "#/$defs/node"}, {"type": "null"}]}}}},
            "type": "array", "minItems": 1, "items": {"$ref": "#/$defs/node"}
        }))
        .unwrap();
        assert!(takes(&grammar, r#"[{"value": 1, "next": {"value": 2.5, "next": null}}, {"value": 0}]"#));
        assert!(!takes(&grammar, "[]") && !takes(&grammar, r#"[{"value": "1"}]"#));
        let grammar = Grammar::from_schema(&json!({"enum": [1, 12, "a", null, {"k": [1]}]})).unwrap();
        for text in ["1", "12", "\"a\"", "null", r#"{"k":[1]}"#] {
            assert!(takes(&grammar, text), "{text}");
        }
        assert!(!takes(&grammar, "2") && !takes(&grammar, "\"b\"") && !takes(&grammar, "123"));
        // properties beside those named, of a schema of their own
        let grammar = Grammar::from_schema(&json!({"type": "object", "properties": {"a": {"const": 1}},
            "additionalProperties": {"type": "boolean"}}))
        .unwrap();
        assert!(takes(&grammar, r#"{"b": true, "a": 1, "ab": false, "": true}"#));
        assert!(!takes(&grammar, r#"{"a": true}"#) && !takes(&grammar, r#"{"a": 1, "a": 1}"#));
        for (schema, word) in [
            (json!({"type": "string", "pattern": "^a"}), "pattern"),
            (json!({"type": "object", "properties": {"a": {"type": "number", "minimum": 0}}}), "minimum"),
            (json!({"type": "integer", "multipleOf": 5}), "multipleOf"),
            (json!({"anyOf": [{"type": "string"}, {"enum": ["a"]}]}), "anyOf"),
            (json!({"$ref": "https://example.com/schema"}), "$ref"),
            (json!({"type": "text"}), "text"),
            (json!({"$defs": {"a": {"$ref": "#/$defs/a"}}, "$ref": "#/$defs/a"}), "$ref"),
        ] {
            let error = Grammar::from_schema(&schema).err().map(|e| e.to_string()).unwrap_or_default();
            assert!(error.contains(word), "{schema}: {error}");
        }
    }

    /// A string's length in characters, however they are written.
    #[test]
    fn lengths_of_strings() {
        let grammar = Grammar::from_schema(&json!({"type": "string", "minLength": 2, "maxLength": 4})).unwrap();
        for text in [
            r#""ab""#,
            r#""abcd""#,
            // two, three and four bytes a character
            r#""éé""#,
            r#""中文字符""#,
            r#""😀😀😀😀""#,
            // escapes: one character each, and a surrogate pair one
            r#""\n\t\"\\""#,
            r#""é中""#,
            r#""😀😀a😀""#,
            // halves that are no pair are a character each
            r#""\ude00\ud83d""#,
            r#""\ud83da\ud83dé""#,
        ] {
            assert!(takes(&grammar, text), "{text}");
        }
        for text in [
            r#""""#,
            r#""a""#,
            r#""é""#,
            r#""\n""#,
            r#""😀""#,
            r#""abcde""#,
            r#""中文字符串""#,
            r#""ééééé""#,
            r#""abcd\n""#,
            r#""😀😀😀😀😀""#,
            r#""\ude00😀\ud83dab""#,
            r#""ab\ud83d\ud83d\ud83d""#,
        ] {
            assert!(!takes(&grammar, text), "{text}");
        }
        // a full string takes its closing quote and nothing else, wherever a character would begin
        let full = grammar.feed(&grammar.start(), r#""abcd"#.as_bytes()).unwrap();
        let next: Vec<u8> = (0..=255u8).filter(|byte| !matches!(grammar.step(&full, *byte), Step::No)).collect();
        assert_eq!(next, b"\"");
        assert!(!grammar.open(&full) && grammar.open(&grammar.feed(&grammar.start(), b"\"abc").unwrap()));
        // but after the first half of a pair, the half that completes its last character too
        let half = grammar.feed(&grammar.start(), r#""abc\ud83d"#.as_bytes()).unwrap();
        let next: Vec<u8> = (0..=255u8).filter(|byte| !matches!(grammar.step(&half, *byte), Step::No)).collect();
        assert_eq!(next, b"\"\\");
        for (text, taken) in [
            (r#"\ude00""#, true),
            (r#"\uDFFF""#, true),
            (r#"\n"#, false),
            (r#"\u00"#, false),
            (r#"\ud8"#, false),
            (r#"\udb"#, false),
            (r#"\ude00a"#, false),
            (r#"\ude00\"#, false),
        ] {
            assert_eq!(grammar.feed(&half, text.as_bytes()).is_some(), taken, "{text}");
        }
        // too short to end, and no character ends half read
        assert!(starts(&grammar, r#""a"#) && !starts(&grammar, r#""a""#));
        assert!(grammar.feed(&grammar.start(), b"\"ab\xe4\xb8\"").is_none());
        // bytes that are no character are not taken, with a length held or without: what reads
        // them would count something else
        let free = Grammar::from_schema(&json!({"type": "string"})).unwrap();
        for grammar in [&grammar, &free] {
            let takes = |bytes: &[u8]| grammar.feed(&grammar.start(), &[b"\"a", bytes, b"\""].concat()).is_some();
            for (bytes, taken) in [
                (&b"\xc2\x80"[..], true),
                (b"\xe0\xa0\x80", true),
                (b"\xed\x9f\xbf", true),
                (b"\xee\x80\x80", true),
                (b"\xf0\x90\x80\x80", true),
                (b"\xf4\x8f\xbf\xbf", true),
                // written longer than they are
                (b"\xc0\xaf", false),
                (b"\xc1\xbf", false),
                (b"\xe0\x9f\xbf", false),
                (b"\xf0\x8f\xbf\xbf", false),
                // halves of a surrogate pair
                (b"\xed\xa0\x80", false),
                (b"\xed\xbf\xbf", false),
                // past the last character there is
                (b"\xf4\x90\x80\x80", false),
                (b"\xf5\x80\x80\x80", false),
                (b"\x80", false),
                (b"\xe4\xb8", false),
                (b"\xe4\x41\x80", false),
            ] {
                assert_eq!(takes(bytes), taken, "{bytes:x?}");
                assert_eq!(std::str::from_utf8(bytes).is_ok(), taken, "{bytes:x?}");
            }
        }
        // one bound alone; a value of any type; a key is no value
        let grammar = Grammar::from_schema(&json!({"type": "string", "maxLength": 0})).unwrap();
        assert!(takes(&grammar, r#""""#) && !starts(&grammar, r#""a"#) && !starts(&grammar, r#""\"#));
        let grammar = Grammar::from_schema(&json!({"type": "string", "minLength": 3})).unwrap();
        assert!(takes(&grammar, &format!("\"{}\"", "长".repeat(300))) && !takes(&grammar, r#""长长""#));
        let grammar = Grammar::from_schema(&json!({"maxLength": 2})).unwrap();
        assert!(
            takes(&grammar, r#""ab""#)
                && takes(&grammar, "123")
                && takes(&grammar, r#"{"abc": ["abcd", {"k": "abcd"}]}"#)
        );
        assert!(!takes(&grammar, r#""abc""#));
        let grammar = Grammar::from_schema(&json!({"type": "object", "additionalProperties": {"type": "string",
            "maxLength": 1}}))
        .unwrap();
        assert!(takes(&grammar, r#"{"a long key": "v", "": ""}"#) && !takes(&grammar, r#"{"k": "vv"}"#));
        // of a type that is no string they say nothing
        let grammar = Grammar::from_schema(&json!({"type": ["integer", "null"], "maxLength": 1})).unwrap();
        assert!(takes(&grammar, "12345") && takes(&grammar, "null"));
        let grammar = Grammar::from_schema(&json!({"type": ["string", "null"], "maxLength": 1})).unwrap();
        assert!(takes(&grammar, "null") && takes(&grammar, r#""a""#) && !takes(&grammar, r#""ab""#));
    }

    /// The whole numbers the bounds leave, as the grammar takes them.
    fn whole(grammar: &Grammar, min: i64, max: i64, window: std::ops::RangeInclusive<i64>) {
        for value in window {
            assert_eq!(takes(grammar, &value.to_string()), (min..=max).contains(&value), "{value} of {min}..={max}");
        }
    }

    #[test]
    fn bounds_of_integers() {
        let range = |min: i64, max: i64| {
            Grammar::from_schema(&json!({"type": "integer", "minimum": min, "maximum": max})).unwrap()
        };
        for (min, max) in [
            (1, 5),
            (0, 1000),
            (0, 0),
            (5, 5),
            (-5, 5),
            (-1000, -1),
            (-120, -17),
            (17, 120),
            (-3, 1205),
            (99, 101),
            (-101, -99),
            (10, 99),
            (7, 13),
        ] {
            whole(&range(min, max), min, max, -1300..=1300);
        }
        let grammar = range(1, 5);
        for text in ["0", "6", "10", "-1", "1.0", "1e0", "01", "+1", "-0", "3 "] {
            assert!(!takes(&grammar, text), "{text}");
        }
        assert!(!starts(&grammar, "-") && !starts(&grammar, "0") && !starts(&grammar, "6") && !starts(&grammar, "10"));
        // `-0` is not written, though zero is within
        let grammar = range(-5, 5);
        assert!(takes(&grammar, "0") && takes(&grammar, "-5") && !starts(&grammar, "-0") && !starts(&grammar, "00"));
        // a digit is taken only if a number within can be written from it
        let grammar = range(17, 120);
        for (text, taken) in [("1", true), ("12", true), ("121", false), ("13", false), ("19", true), ("2", true)] {
            assert_eq!(starts(&grammar, text), taken, "{text}");
        }
        assert!(!takes(&grammar, "1") && !takes(&grammar, "12") && takes(&grammar, "120") && takes(&grammar, "20"));
        assert!(!starts(&grammar, "200"));
        // one side open: up to the most digits a number has
        let grammar = Grammar::from_schema(&json!({"type": "integer", "minimum": 250})).unwrap();
        whole(&grammar, 250, i64::MAX, -300..=3000);
        let most = "9".repeat(MAX_DIGITS as usize);
        assert!(
            takes(&grammar, &most) && !starts(&grammar, &format!("{most}0")) && takes(&grammar, "18446744073709551616")
        );
        assert!(!starts(&grammar, "-") && starts(&grammar, "1") && !takes(&grammar, "24"));
        let grammar = Grammar::from_schema(&json!({"type": "integer", "maximum": -250})).unwrap();
        whole(&grammar, i64::MIN, -250, -3000..=300);
        assert!(takes(&grammar, &format!("-{most}")) && !starts(&grammar, "2") && !takes(&grammar, "-25"));
        let grammar = Grammar::from_schema(&json!({"type": "integer", "maximum": 30})).unwrap();
        whole(&grammar, i64::MIN, 30, -3000..=300);
        // the bound left out, bounds that are not whole, and the narrower of two
        for (schema, min, max) in [
            (json!({"type": "integer", "exclusiveMinimum": 0, "exclusiveMaximum": 10}), 1, 9),
            (json!({"type": "integer", "minimum": 0.5, "maximum": 9.5}), 1, 9),
            (json!({"type": "integer", "minimum": -9.5, "maximum": -0.5}), -9, -1),
            (json!({"type": "integer", "exclusiveMinimum": 0.5, "exclusiveMaximum": 9.5}), 1, 9),
            (json!({"type": "integer", "exclusiveMinimum": 2.0, "exclusiveMaximum": 9.0}), 3, 8),
            (
                json!({"type": "integer", "minimum": 3, "exclusiveMinimum": 1, "maximum": 20, "exclusiveMaximum": 8}),
                3,
                7,
            ),
            (json!({"type": ["integer", "string", "null"], "minimum": -2, "maximum": 2, "maxLength": 1}), -2, 2),
        ] {
            whole(&Grammar::from_schema(&schema).unwrap(), min, max, -40..=40);
        }
        // as far as 64 bits go
        let grammar = range(i64::MIN, i64::MAX);
        for (text, taken) in [
            ("9223372036854775807", true),
            ("9223372036854775808", false),
            ("-9223372036854775808", true),
            ("-9223372036854775809", false),
            ("92233720368547758070", false),
            ("0", true),
        ] {
            assert_eq!(takes(&grammar, text), taken, "{text}");
        }
        let grammar = range(i64::MAX - 1, i64::MAX);
        assert!(takes(&grammar, "9223372036854775806") && !takes(&grammar, "9223372036854775805"));
        assert!(!starts(&grammar, "8") && !starts(&grammar, "93"));
        // inside what holds them
        let grammar = Grammar::from_schema(&json!({"type": "object", "additionalProperties": false,
        "required": ["priority", "counts"], "properties": {
            "priority": {"type": "integer", "minimum": 1, "maximum": 5},
            "counts": {"type": "array", "items": {"type": "integer", "minimum": 0, "maximum": 1000}},
            "either": {"anyOf": [{"type": "integer", "minimum": 10, "maximum": 12}, {"type": "string", "maxLength": 2}]}
        }}))
        .unwrap();
        assert!(takes(&grammar, r#"{"priority": 5, "counts": [0, 1000, 37], "either": 11}"#));
        assert!(takes(&grammar, r#"{"priority":1,"counts":[],"either":"ab"}"#));
        for text in [
            r#"{"priority": 6, "counts": []}"#,
            r#"{"priority": 0, "counts": []}"#,
            r#"{"priority": 5, "counts": [1001]}"#,
            r#"{"priority": 5, "counts": [-1]}"#,
            r#"{"priority": 5, "counts": [], "either": 13}"#,
            r#"{"priority": 5, "counts": [], "either": "abc"}"#,
        ] {
            assert!(!takes(&grammar, text), "{text}");
        }
        // where no digit can follow, what comes next is the grammar's
        let at = |text: &str| grammar.open(&grammar.feed(&grammar.start(), text.as_bytes()).unwrap());
        assert!(!at(r#"{"priority": 5"#) && at(r#"{"priority": 5, "counts": [10"#));
        assert!(!at(r#"{"priority": 5, "counts": [0"#) && !at(r#"{"priority": 5, "counts": [1000"#));
        assert!(!at(r#"{"priority": 5, "counts": [101"#) && at(r#"{"priority": 5, "counts": [100"#));
    }

    /// Whatever digits a bounded integer was given, the answer can be finished: there is a digit
    /// to go on with, or the number can end where it is.
    #[test]
    fn a_bounded_integer_is_never_stuck() {
        let mut ranges: Vec<(Option<i64>, Option<i64>)> = vec![
            (Some(1), Some(5)),
            (Some(0), Some(1000)),
            (Some(17), Some(120)),
            (Some(-120), Some(-17)),
            (Some(-3), Some(1205)),
            (Some(999), Some(1001)),
            (Some(1_000_000_007), Some(1_000_000_009)),
            (Some(-1_000_000_009), Some(-1_000_000_007)),
            (Some(123_456_789_012_345), None),
            (None, Some(-123_456_789_012_345)),
            (None, Some(41)),
            (Some(-41), None),
            (Some(i64::MAX - 3), Some(i64::MAX)),
            (Some(i64::MIN), Some(i64::MIN + 3)),
            (Some(i64::MIN), None),
            (None, Some(i64::MAX)),
        ];
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut random = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for _ in 0..60 {
            let (a, b) = (random() as i64 >> (random() % 60), random() as i64 >> (random() % 60));
            ranges.push((Some(a.min(b)), Some(a.max(b))));
        }
        let mut finished = 0usize;
        for (min, max) in ranges {
            let mut schema = json!({"type": "integer"});
            if let Some(min) = min {
                schema["minimum"] = json!(min);
            }
            if let Some(max) = max {
                schema["maximum"] = json!(max);
            }
            let grammar = Grammar::from_schema(&schema).unwrap();
            let inside =
                |value: i128| min.is_none_or(|min| value >= min as i128) && max.is_none_or(|max| value <= max as i128);
            // every way to begin with up to three of these, then on at random
            let mut begun = vec![(String::new(), grammar.start())];
            for _ in 0..3 {
                let mut longer = Vec::new();
                for (text, state) in &begun {
                    for byte in b"-0123456789" {
                        if let Step::To(next) = grammar.step(state, *byte) {
                            longer.push((format!("{text}{}", *byte as char), next));
                        }
                    }
                }
                assert!(!longer.is_empty() || begun.iter().all(|(_, state)| grammar.complete(state)), "{schema}");
                for (text, state) in &longer {
                    let (mut text, mut state) = (text.clone(), *state);
                    // stops at random where it may, and where no digit is taken it must be able to
                    for _ in 0..=MAX_DIGITS + 1 {
                        let digits: Vec<(u8, State)> = b"0123456789"
                            .iter()
                            .filter_map(|byte| match grammar.step(&state, *byte) {
                                Step::To(next) => Some((*byte, next)),
                                _ => None,
                            })
                            .collect();
                        if grammar.complete(&state) && (digits.is_empty() || random() % 3 == 0) {
                            break;
                        }
                        assert!(!digits.is_empty(), "{schema}: nothing follows {text}");
                        let (byte, next) = digits[random() as usize % digits.len()];
                        text.push(byte as char);
                        state = next;
                    }
                    assert!(grammar.complete(&state), "{schema}: {text} does not end");
                    // what was written is a whole number within the bounds, as written
                    let digits = text.trim_start_matches('-');
                    assert!(digits == "0" || !digits.starts_with('0'), "{schema}: {text}");
                    assert!(text != "-0", "{schema}: {text}");
                    match text.parse::<i128>() {
                        Ok(value) => assert!(inside(value), "{schema}: {text}"),
                        // past 128 bits: only where that side is open
                        Err(_) => assert!(if text.starts_with('-') { min.is_none() } else { max.is_none() }, "{text}"),
                    }
                    finished += 1;
                }
                begun = longer;
            }
            // and every whole number within, near its ends, is taken
            for edge in [min, max].into_iter().flatten() {
                for value in (edge as i128 - 12)..=(edge as i128 + 12) {
                    assert_eq!(takes(&grammar, &value.to_string()), inside(value), "{schema}: {value}");
                }
            }
        }
        assert!(finished > 3000, "{finished}");
    }

    #[test]
    fn schemas_of_lengths_and_bounds() {
        for (schema, word) in [
            (json!({"type": "string", "minLength": 3, "maxLength": 2}), "minLength"),
            (json!({"type": "string", "maxLength": -1}), "maxLength"),
            (json!({"type": "string", "maxLength": 1.5}), "maxLength"),
            (json!({"type": "string", "minLength": 4294967296u64}), "minLength"),
            (json!({"type": "integer", "minimum": 5, "maximum": 4}), "no whole number"),
            (json!({"type": "integer", "minimum": 0.2, "maximum": 0.8}), "no whole number"),
            (json!({"type": "integer", "exclusiveMinimum": 4, "exclusiveMaximum": 5}), "no whole number"),
            (json!({"type": "integer", "minimum": "1"}), "minimum"),
            (json!({"type": "integer", "exclusiveMinimum": true, "minimum": 1}), "exclusiveMinimum"),
            (json!({"type": "integer", "maximum": 18446744073709551615u64}), "64 bits"),
            (json!({"type": "integer", "minimum": -1e30}), "64 bits"),
            (json!({"type": "number", "maximum": 5}), "number"),
            (json!({"type": ["number", "integer"], "minimum": 5}), "number"),
            (json!({"minimum": 5}), "type"),
            (json!({"properties": {"a": true}, "maxLength": 5}), "type"),
            (json!({"$defs": {"a": {"type": "string"}}, "$ref": "#/$defs/a", "maxLength": 5}), "$ref"),
            (json!({"anyOf": [{"type": "integer"}, {"type": "null"}], "minimum": 0}), "anyOf"),
            (json!({"const": "abc", "maxLength": 2}), "const"),
            (json!({"enum": [1, 2, 3], "minimum": 4}), "enum"),
            (json!({"type": "string", "pattern": "^a", "maxLength": 2}), "pattern"),
        ] {
            let error = Grammar::from_schema(&schema).err().map(|e| e.to_string()).unwrap_or_default();
            assert!(error.contains(word), "{schema}: {error:?}");
        }
        // beside `enum`, they hold the values listed
        let grammar = Grammar::from_schema(&json!({"enum": ["a", "abc", "中文", 1, 7.5, 12, null, [1, 2, 3]],
            "maxLength": 2, "minimum": 2, "exclusiveMaximum": 12}))
        .unwrap();
        for (text, taken) in [
            ("\"a\"", true),
            ("\"abc\"", false),
            ("\"中文\"", true),
            ("1", false),
            ("7.5", true),
            ("12", false),
            ("null", true),
            ("[1,2,3]", true),
        ] {
            assert_eq!(takes(&grammar, text), taken, "{text}");
        }
        assert!(Grammar::from_schema(&json!({"const": 5, "minimum": 5, "maximum": 5})).is_ok());
        // a `maxLength` past what is counted is no bound, and bounds that leave everything are none
        let grammar =
            Grammar::from_schema(&json!({"type": "string", "minLength": 0, "maxLength": 1u64 << 40})).unwrap();
        let inside = grammar.feed(&grammar.start(), b"\"abc").unwrap();
        assert!(matches!(grammar.step(&inside, b'd'), Step::Same));
    }

    /// The tokens allowed are those the bytes allow, in strings whose length is held and in
    /// bounded integers, with tokens of several characters that reach past the most.
    #[test]
    fn tokens_allowed_within_lengths_and_bounds() {
        let mut tokens: Vec<Option<Vec<u8>>> = (0..=255u8).map(|byte| Some(vec![byte])).collect();
        for text in [
            "ab",
            "abc",
            "abcd",
            "中",
            "中文",
            "é\"",
            "\",",
            "\", \"n\": ",
            "\"}",
            "b\", \"n\": 1",
            "\\n",
            "\\u",
            "\\ud83d",
            "\\ude00",
            "d83d\\ude00",
            "12",
            "100",
            "1000",
            "10",
            "00",
            "5}",
            "0}",
            "-1",
            "\": \"",
            "{\"s\": \"",
            "ab\", \"n\": 100}",
            "abc\", \"n\": 1000}",
            "abcde",
        ] {
            tokens.push(Some(text.as_bytes().to_vec()));
        }
        let vocabulary = Vocabulary::new(tokens.clone());
        let grammar =
            Grammar::from_schema(&json!({"type": "object", "additionalProperties": false, "required": ["s", "n"],
            "properties": {"s": {"type": "string", "minLength": 2, "maxLength": 4},
                "n": {"type": "integer", "minimum": 5, "maximum": 1000}}}))
            .unwrap();
        let mut prefixes: Vec<Vec<u8>> = [
            "",
            "{\"s\": \"",
            "{\"s\": \"a",
            "{\"s\": \"ab",
            "{\"s\": \"abc",
            "{\"s\": \"abcd",
            "{\"s\": \"ab\\",
            "{\"s\": \"abc\\ud83d",
            "{\"s\": \"ab\\ud83d\\ud83d",
            "{\"s\": \"ab\\ud83d\\ude",
            "{\"s\": \"abc\", \"n\": ",
            "{\"s\": \"abc\", \"n\": 1",
            "{\"s\": \"abc\", \"n\": 10",
            "{\"s\": \"abc\", \"n\": 100",
            "{\"s\": \"abc\", \"n\": 1000",
            "{\"s\": \"abc\", \"n\": 5",
            "{\"n\": 99, \"s\": \"\\u00e",
        ]
        .iter()
        .map(|prefix| prefix.as_bytes().to_vec())
        .collect();
        // inside a character of three bytes
        prefixes.push(["{\"s\": \"中".as_bytes(), b"\xe6"].concat());
        for prefix in &prefixes {
            let shown = String::from_utf8_lossy(prefix);
            let state = grammar.feed(&grammar.start(), prefix).unwrap_or_else(|| panic!("{shown:?}"));
            let allowed = vocabulary.allowed(&grammar, &state);
            for (id, token) in tokens.iter().enumerate() {
                let by_bytes = token.as_ref().is_some_and(|bytes| grammar.feed(&state, bytes).is_some());
                assert_eq!(allowed[id], by_bytes, "token {id} after {shown:?}");
            }
            assert!(allowed.iter().any(|allowed| *allowed), "nothing after {shown:?}");
        }
    }

    /// What a test's own reading of a schema says of a value: the keywords of these tests.
    fn valid(schema: &Value, value: &Value) -> bool {
        if let Some(values) = schema.get("enum").and_then(Value::as_array) {
            return values.contains(value);
        }
        let named = |name: &str| match schema.get("type") {
            Some(Value::String(one)) => one == name,
            Some(Value::Array(list)) => list.iter().any(|one| one == name),
            _ => false,
        };
        let count = |key: &str| schema.get(key).and_then(Value::as_u64);
        match value {
            Value::Null => named("null"),
            Value::Bool(_) => named("boolean"),
            Value::String(text) => {
                let length = text.chars().count() as u64;
                named("string")
                    && count("minLength").is_none_or(|min| length >= min)
                    && count("maxLength").is_none_or(|max| length <= max)
            }
            Value::Number(number) => {
                let Some(whole) = number.as_i64() else { return false };
                let bound = |key: &str| schema.get(key).and_then(Value::as_i64);
                named("integer")
                    && bound("minimum").is_none_or(|min| whole >= min)
                    && bound("maximum").is_none_or(|max| whole <= max)
                    && bound("exclusiveMinimum").is_none_or(|min| whole > min)
                    && bound("exclusiveMaximum").is_none_or(|max| whole < max)
            }
            Value::Array(items) => {
                named("array")
                    && count("minItems").is_none_or(|min| items.len() as u64 >= min)
                    && count("maxItems").is_none_or(|max| items.len() as u64 <= max)
                    && items.iter().all(|item| valid(&schema["items"], item))
            }
            Value::Object(object) => {
                let properties = schema["properties"].as_object().unwrap();
                named("object")
                    && object.iter().all(|(key, value)| properties.get(key).is_some_and(|schema| valid(schema, value)))
                    && schema["required"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .all(|key| object.contains_key(key.as_str().unwrap()))
            }
        }
    }

    fn checked() -> Value {
        json!({"type": "object", "additionalProperties": false, "required": ["reason", "priority", "summary", "count"],
        "properties": {
            "reason": {"type": "string", "maxLength": 60},
            "priority": {"type": "integer", "minimum": 1, "maximum": 5},
            "summary": {"type": "string", "minLength": 3, "maxLength": 8},
            "count": {"type": "integer", "minimum": 0, "maximum": 1000},
            "offset": {"type": ["integer", "null"], "exclusiveMinimum": -40, "exclusiveMaximum": 7},
            "kind": {"enum": ["a", "bc", 3]},
            "tags": {"type": "array", "minItems": 1, "maxItems": 3, "items": {"type": "string", "minLength": 1, "maxLength": 2}},
            "steps": {"type": "array", "maxItems": 4, "items": {"type": "integer", "minimum": -12, "maximum": 3000000000u64}}
        }})
    }

    /// Answers written piece by piece from what the grammar takes, at random: each one that ends
    /// is JSON, and the test's own reading of the schema accepts it.
    #[test]
    fn what_the_grammar_takes_the_schema_accepts() {
        let schema = checked();
        let grammar = Grammar::from_schema(&schema).unwrap();
        // a backslash only with what it escapes: serde_json, which reads the answers back, takes
        // no half of a surrogate pair without the other
        let mut pieces: Vec<Vec<u8>> = (0x20..0x7fu8).filter(|byte| *byte != b'\\').map(|byte| vec![byte]).collect();
        for text in [
            "é",
            "中",
            "😀",
            "\\n",
            "\\\"",
            "\\u00e9",
            "\\u4e2d",
            "\\ud83d\\ude00",
            "\n",
            "中文",
            "ab",
            "10",
            "999",
            "-1",
        ] {
            pieces.push(text.as_bytes().to_vec());
        }
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut random = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let (mut ended, mut longest, mut bounded) = (0usize, 0usize, 0usize);
        for round in 0..3000 {
            let (mut state, mut text) = (grammar.start(), Vec::<u8>::new());
            for _ in 0..1500 {
                if grammar.complete(&state) {
                    break;
                }
                let mut taken: Vec<(&Vec<u8>, State)> =
                    pieces.iter().filter_map(|piece| grammar.feed(&state, piece).map(|next| (piece, next))).collect();
                assert!(!taken.is_empty(), "nothing follows {}", String::from_utf8_lossy(&text));
                // one answer in three writes its strings as long as they may be
                if round % 3 == 0 && grammar.open(&state) && taken.iter().any(|(piece, _)| piece[0] != b'"') {
                    taken.retain(|(piece, _)| piece[0] != b'"');
                }
                // white space seldom, and what ends a value more often, so that answers end
                let closing: Vec<&(&Vec<u8>, State)> =
                    taken.iter().filter(|(piece, _)| matches!(piece[..], [b'"' | b',' | b'}' | b']' | b':'])).collect();
                let (piece, next) = match random() % 4 {
                    0 if !closing.is_empty() => *closing[random() as usize % closing.len()],
                    _ => loop {
                        let pick = taken[random() as usize % taken.len()];
                        if !matches!(pick.0[..], [b' ' | b'\n']) || random() % 8 == 0 {
                            break pick;
                        }
                    },
                };
                text.extend_from_slice(piece);
                state = next;
            }
            if !grammar.complete(&state) {
                continue;
            }
            let value: Value = serde_json::from_slice(&text)
                .unwrap_or_else(|error| panic!("{error}: {}", String::from_utf8_lossy(&text)));
            assert!(valid(&schema, &value), "{value}");
            ended += 1;
            longest = longest.max(value["reason"].as_str().unwrap().chars().count());
            bounded += usize::from(value["count"].as_u64().unwrap() > 9);
        }
        assert!(ended > 1000 && longest == 60 && bounded > 100, "{ended} ended, {longest}, {bounded}");
    }

    /// Values the schema accepts, made at random and written both ways serde_json writes: the
    /// grammar takes each.
    #[test]
    fn what_the_schema_accepts_the_grammar_takes() {
        let schema = checked();
        let grammar = Grammar::from_schema(&schema).unwrap();
        let mut seed = 0x0123_4567_89ab_cdefu64;
        let mut random = move |below: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % below
        };
        let letters: Vec<char> = "aZ9 é中文😀\n\"\\/\u{7f}\u{2028}𝄞".chars().collect();
        let text = |random: &mut dyn FnMut(u64) -> u64, min: u64, max: u64| -> String {
            let length = min + random(max - min + 1);
            (0..length).map(|_| letters[random(letters.len() as u64) as usize]).collect()
        };
        for round in 0..4000 {
            let mut value = json!({
                "reason": text(&mut random, 0, 60),
                "priority": 1 + random(5),
                "summary": text(&mut random, 3, 8),
                "count": random(1001),
            });
            if random(2) == 0 {
                value["offset"] = if random(4) == 0 { Value::Null } else { json!(random(46) as i64 - 39) };
            }
            if random(2) == 0 {
                value["kind"] = [json!("a"), json!("bc"), json!(3)][random(3) as usize].clone();
            }
            if random(2) == 0 {
                value["tags"] = (0..1 + random(3)).map(|_| json!(text(&mut random, 1, 2))).collect();
            }
            if random(2) == 0 {
                value["steps"] = (0..random(5)).map(|_| json!(random(3000000013) as i64 - 12)).collect();
            }
            assert!(valid(&schema, &value), "{value}");
            let written = match round % 2 {
                0 => serde_json::to_string(&value).unwrap(),
                _ => serde_json::to_string_pretty(&value).unwrap(),
            };
            assert!(takes(&grammar, &written), "{written}");
        }
        // and one character or one unit past a bound is not taken
        for (key, value) in [
            ("reason", json!("长".repeat(61))),
            ("summary", json!("ab")),
            ("summary", json!("😀".repeat(9))),
            ("priority", json!(0)),
            ("priority", json!(6)),
            ("count", json!(1001)),
            ("count", json!(-1)),
            ("offset", json!(-40)),
            ("offset", json!(7)),
            ("tags", json!(["abc"])),
            ("tags", json!([""])),
            ("steps", json!([3000000001u64])),
            ("steps", json!([-13])),
        ] {
            let mut answer = json!({"reason": "", "priority": 1, "summary": "abc", "count": 0});
            assert!(takes(&grammar, &answer.to_string()));
            answer[key] = value;
            assert!(!valid(&schema, &answer) && !takes(&grammar, &answer.to_string()), "{answer}");
        }
    }

    /// A number as long as numbers get ends there: it takes no point or exponent, which would
    /// need a digit more.
    #[test]
    fn a_number_of_the_most_digits() {
        let grammar = Grammar::from_schema(&json!({"type": "array", "items": {"type": "number"}})).unwrap();
        let most = "1".repeat(MAX_DIGITS as usize);
        let short = &most[1..];
        assert!(takes(&grammar, &format!("[{most}]")) && takes(&grammar, &format!("[-{most}, 0.5]")));
        assert!(takes(&grammar, &format!("[{short}.5]")) && takes(&grammar, &format!("[{short}e2]")));
        assert!(takes(&grammar, &format!("[1.{}e-{}]", &short[..20], &short[20..])));
        for text in [format!("[{most}1"), format!("[{most}."), format!("[{most}e"), format!("[1.{}E", &most[1..])] {
            assert!(!starts(&grammar, &text), "{text}");
        }
        // whatever was taken, a byte is taken after it
        for text in [format!("[{most}"), format!("[{short}."), format!("[{short}e"), format!("[{}e+", &short[1..])] {
            let state = grammar.feed(&grammar.start(), text.as_bytes()).unwrap_or_else(|| panic!("{text}"));
            assert!((0..=255u8).any(|byte| !matches!(grammar.step(&state, byte), Step::No)), "{text}");
        }
    }

    /// With tokens of one byte and of several, every way an answer can be written token by token
    /// from the allowed ones stays an answer the grammar takes, and nothing allowed is refused
    /// byte by byte.
    #[test]
    fn text_of_its_own() {
        let grammar = Grammar::from_schema(&json!({
            "type": "object",
            "properties": {"kind": {"enum": ["a", "b"]}, "note": {"type": "string"}, "count": {"type": "integer"}},
            "required": ["kind", "note", "count"],
            "additionalProperties": false
        }))
        .unwrap();
        let at = |text: &str| grammar.open(&grammar.feed(&grammar.start(), text.as_bytes()).unwrap());
        assert!(!at(""));
        assert!(!at("{"));
        assert!(!at("{\"ki"));
        assert!(!at("{\"kind\": \"a"));
        assert!(!at("{\"kind\": \"a\", \"note\": "));
        assert!(at("{\"kind\": \"a\", \"note\": \""));
        assert!(at("{\"kind\": \"a\", \"note\": \"so"));
        assert!(!at("{\"kind\": \"a\", \"note\": \"so\""));
        assert!(at("{\"kind\": \"a\", \"note\": \"so\", \"count\": 1"));
        assert!(!at("{\"kind\": \"a\", \"note\": \"so\", \"count\": 12}"));
    }

    #[test]
    fn tokens_allowed() {
        let mut tokens: Vec<Option<Vec<u8>>> = (0..=255u8).map(|byte| Some(vec![byte])).collect();
        for text in
            ["{\"", "\": ", "\",\n  \"", "true", "tr", "ue}", "null", "\"}", "ab\"c", "é", "\"a\"", "a\": 1", "}\n"]
        {
            tokens.push(Some(text.as_bytes().to_vec()));
        }
        tokens.push(None);
        let vocabulary = Vocabulary::new(tokens.clone());
        let grammar =
            Grammar::from_schema(&json!({"type": "object", "additionalProperties": false, "required": ["a", "b"],
            "properties": {"a": {"type": "string"}, "b": {"type": "boolean"}}}))
            .unwrap();
        let id = |text: &str| tokens.iter().position(|t| t.as_deref() == Some(text.as_bytes())).unwrap();
        let mut state = grammar.start();
        let allowed = vocabulary.allowed(&grammar, &state);
        assert!(
            allowed[id("{\"")] && allowed[id("{")] && allowed[id(" ")] && !allowed[id("\"a\"")] && !allowed[id("}")]
        );
        assert!(!allowed[tokens.len() - 1]);
        for (piece, then_allowed, then_refused) in [
            // `a": 1`: the key, but its value is a string
            ("{\"", vec!["a", "b"], vec!["\"", "c", "\": ", "a\": 1"]),
            ("a", vec!["\": ", "\""], vec!["a", "b"]),
            ("\": ", vec!["\"", " ", "\"a\""], vec!["true", "1", "{"]),
            ("\"", vec!["a", "é", "\"", "\\", "\",\n  \""], vec!["\n", "\"}", "ab\"c"]),
            ("ab", vec!["\"", "\",\n  \"", "a"], vec!["\n"]),
        ] {
            state = grammar.feed(&state, piece.as_bytes()).unwrap_or_else(|| panic!("{piece:?} is refused"));
            let allowed = vocabulary.allowed(&grammar, &state);
            for (text, wanted) in then_allowed.iter().map(|t| (t, true)).chain(then_refused.iter().map(|t| (t, false)))
            {
                assert_eq!(allowed[id(text)], wanted, "{text:?} after {piece:?}");
                assert_eq!(grammar.feed(&state, text.as_bytes()).is_some(), wanted, "{text:?} after {piece:?}");
            }
        }
        // every allowed token agrees with the bytes, in a state inside a string and in one outside
        for prefix in ["{\"a\": \"x", "{\"a\": \"x\", \"b\": "] {
            let state = grammar.feed(&grammar.start(), prefix.as_bytes()).unwrap();
            let allowed = vocabulary.allowed(&grammar, &state);
            for (id, token) in tokens.iter().enumerate() {
                let by_bytes = token.as_ref().is_some_and(|bytes| grammar.feed(&state, bytes).is_some());
                assert_eq!(allowed[id], by_bytes, "token {id} after {prefix:?}");
            }
        }
    }
}

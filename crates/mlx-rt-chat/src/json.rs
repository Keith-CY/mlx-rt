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
//! `additionalProperties`, `items`, `minItems`, `maxItems`, `anyOf` and `oneOf` of alternatives
//! that start with different characters, and `$ref` into `$defs` or `definitions`. An object's
//! properties may come in any order, each once. Keywords that only describe (`title`,
//! `description`, `default`, `format` ...) are passed over; one that restricts and is not in the
//! list above (`pattern`, `minimum`, `allOf` ...) is refused, not ignored. White space is allowed
//! where JSON allows it, up to 48 characters in a row, objects and arrays nest 15 deep, and a
//! number has up to 40 digits.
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
/// - `STRING`: `a` has the bytes the character being read still needs (bits 0 to 2) and where an
///   escape is (bits 3 to 5: 1 after the backslash, 2 to 5 with that many hexadecimal digits
///   less one to come). `flag` 1 for an object's key: `node` is then the node of the keys' trie
///   `mask`, or `NONE` once the key is none of the schema's.
/// - `NUMBER`: `a` has the phase (bits 0 to 3) and the digits so far; `flag` 1 for whole numbers.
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
    if need > 0 {
        return (0x80..=0xbf).contains(&byte).then_some(need - 1);
    }
    match byte {
        b'\\' => Some(1 << 3),
        0x20..=0x7f => Some(0),
        0xc2..=0xdf => Some(1),
        0xe0..=0xef => Some(2),
        0xf0..=0xf4 => Some(3),
        _ => None,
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
            "minLength",
            "maxLength",
            "minimum",
            "maximum",
            "exclusiveMinimum",
            "exclusiveMaximum",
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
            return Ok(self.push(Kinds { literals: vec![literal(value)?], ..Kinds::default() }));
        }
        if let Some(values) = schema.get("enum") {
            let values = values.as_array().filter(|values| !values.is_empty()).ok_or("`enum` is a list of values")?;
            let literals = values.iter().map(literal).collect::<Result<Vec<_>, _>>()?;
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
            match (of_object, of_array) {
                (false, false) => return Ok(self.any()),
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
        Ok(self.push(kinds))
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
                NUMBER => number_may_end(top.a & 15),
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
    /// the grammar knows.
    pub fn open(&self, state: &State) -> bool {
        if state.depth == 0 {
            return false;
        }
        let top = &state.frames[state.depth as usize - 1];
        match top.kind {
            STRING => top.flag == 0 || top.node == NONE,
            NUMBER => true,
            _ => false,
        }
    }

    /// `state` after `byte`.
    pub fn step(&self, state: &State, byte: u8) -> Step {
        if state.depth > 0 {
            let top = &state.frames[state.depth as usize - 1];
            let plain = (0x20..0x80).contains(&byte) && byte != b'"' && byte != b'\\';
            if top.kind == STRING && top.a == 0 && top.node == NONE && plain {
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
                        b'"' if kinds.string => Frame { kind: STRING, node: NONE, ..Frame::default() },
                        b'-' | b'0'..=b'9' if kinds.number.is_some() => {
                            let phase = match byte {
                                b'-' => 0,
                                b'0' => 1,
                                _ => 2,
                            };
                            let digits = u16::from(byte != b'-');
                            let flag = u8::from(kinds.number == Some(true));
                            Frame { kind: NUMBER, a: phase | digits << 4, flag, ..Frame::default() }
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
                    match in_number(phase, byte, frame.flag == 1) {
                        Some(next) => {
                            let digits = digits + u16::from(byte.is_ascii_digit());
                            // a point or an exponent only where the digit it needs still fits
                            if digits > MAX_DIGITS || (digits == MAX_DIGITS && matches!(next, 3 | 5)) {
                                return false;
                            }
                            state.frames[at].a = next | digits << 4;
                            return true;
                        }
                        None if number_may_end(phase) => self.pop(state),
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
    /// The trie of the tokens' bytes: a node's edges are `edges[starts[node]..starts[node + 1]]`
    edges: Vec<(u8, u32)>,
    starts: Vec<u32>,
    /// The tokens that end at each node: `ends[ends_at[node]..ends_at[node + 1]]`
    ends: Vec<u32>,
    ends_at: Vec<u32>,
    tokens: Vec<Option<Vec<u8>>>,
}

impl Vocabulary {
    /// `tokens[id]` is what token `id` writes; `None` for a token that writes nothing an answer
    /// may have (a control token), which is never allowed.
    pub fn new(tokens: Vec<Option<Vec<u8>>>) -> Vocabulary {
        let mut edges: Vec<Vec<(u8, u32)>> = vec![Vec::new()];
        let mut ends: Vec<Vec<u32>> = vec![Vec::new()];
        for (id, token) in tokens.iter().enumerate() {
            let Some(bytes) = token.as_ref().filter(|bytes| !bytes.is_empty()) else { continue };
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
            ends[node].push(id as u32);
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
        Vocabulary { edges: all, starts, ends, ends_at, tokens }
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
        self.walk(grammar, 0, state, &mut allowed);
        allowed
    }

    fn walk(&self, grammar: &Grammar, node: usize, state: &State, allowed: &mut [bool]) {
        for &(byte, child) in &self.edges[self.starts[node] as usize..self.starts[node + 1] as usize] {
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
            for &id in &self.ends[self.ends_at[child] as usize..self.ends_at[child + 1] as usize] {
                allowed[id as usize] = true;
            }
            self.walk(grammar, child, after, allowed);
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
            (json!({"type": "object", "properties": {"a": {"type": "integer", "minimum": 0}}}), "minimum"),
            (json!({"anyOf": [{"type": "string"}, {"enum": ["a"]}]}), "anyOf"),
            (json!({"$ref": "https://example.com/schema"}), "$ref"),
            (json!({"type": "text"}), "text"),
            (json!({"$defs": {"a": {"$ref": "#/$defs/a"}}, "$ref": "#/$defs/a"}), "$ref"),
        ] {
            let error = Grammar::from_schema(&schema).err().map(|e| e.to_string()).unwrap_or_default();
            assert!(error.contains(word), "{schema}: {error}");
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

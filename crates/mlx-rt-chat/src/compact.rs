//! JSON written on one line: where the text of an answer is, inside a string or not, and the
//! white space outside the strings taken out of text that arrives in pieces.
//!
//! An answer held to JSON may still be laid out over many lines, which costs tokens that say
//! nothing. A format held compact leaves the model no token of white space alone outside a string
//! but one space right after a colon or a comma (the `batcher` feature's hook masks the others),
//! and [`Squeeze`] takes out the white space that tokens carrying something else bring with them.

/// Where the text of an answer is: inside a string or not, by its bytes (the quote and the
/// backslash are ASCII, so a character cut between two tokens does no harm).
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub struct JsonText {
    in_string: bool,
    escaped: bool,
    /// The last byte read outside a string (0 before any, and inside one)
    last: u8,
}

pub(crate) fn is_blank(byte: u8) -> bool {
    matches!(byte, b' ' | b'\n' | b'\r' | b'\t')
}

/// Which tokens of white space alone a compact answer may go on with ([`JsonText::blanks`]): all
/// the grammar takes, one space, or none.
#[cfg_attr(not(feature = "batcher"), allow(dead_code))]
pub(crate) const ANY: u8 = 0;
#[cfg_attr(not(feature = "batcher"), allow(dead_code))]
pub(crate) const SPACE: u8 = 1;
#[cfg_attr(not(feature = "batcher"), allow(dead_code))]
pub(crate) const NONE: u8 = 2;

impl JsonText {
    /// Reads `byte`; whether it is white space outside a string.
    pub fn feed(&mut self, byte: u8) -> bool {
        if self.in_string {
            if self.escaped {
                self.escaped = false;
            } else if byte == b'\\' {
                self.escaped = true;
            } else if byte == b'"' {
                self.in_string = false;
                self.last = byte;
            }
            return false;
        }
        self.in_string = byte == b'"';
        self.last = if self.in_string { 0 } else { byte };
        is_blank(byte)
    }

    /// Whether the text is inside a string.
    pub fn in_string(&self) -> bool {
        self.in_string
    }

    /// What white space a compact answer may go on with here: [`ANY`] inside a string,
    /// [`SPACE`] right after a colon or a comma, [`NONE`] elsewhere.
    #[cfg_attr(not(feature = "batcher"), allow(dead_code))]
    pub(crate) fn blanks(&self) -> u8 {
        match (self.in_string, self.last) {
            (true, _) => ANY,
            (false, b':' | b',') => SPACE,
            _ => NONE,
        }
    }
}

/// Takes the white space outside the strings out of JSON text given in pieces.
#[derive(Default)]
pub struct Squeeze(JsonText);

impl Squeeze {
    pub fn feed(&mut self, piece: &str) -> String {
        // a character that is not ASCII is no quote, backslash or white space
        piece.chars().filter(|c| !self.0.feed(if c.is_ascii() { *c as u8 } else { 0x80 })).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn white_space_outside_strings_is_taken_out() {
        let mut squeeze = Squeeze::default();
        let pieces = ["{\n  \"a b\"", ": \"x \\\" y\" ,", " \"c\": [ 1, 2 ]\n}"];
        let out: String = pieces.iter().map(|piece| squeeze.feed(piece)).collect();
        assert_eq!(out, "{\"a b\":\"x \\\" y\",\"c\":[1,2]}");
    }

    #[test]
    fn one_space_is_left_after_a_colon_or_a_comma_and_nowhere_else() {
        let at = |text: &str| {
            let mut state = JsonText::default();
            text.bytes().for_each(|byte| {
                state.feed(byte);
            });
            state.blanks()
        };
        assert_eq!(at(""), NONE);
        assert_eq!(at("{"), NONE);
        assert_eq!(at("{\"a"), ANY);
        assert_eq!(at("{\"a\""), NONE);
        assert_eq!(at("{\"a\":"), SPACE);
        assert_eq!(at("{\"a\": "), NONE);
        assert_eq!(at("{\"a\":1,"), SPACE);
        assert_eq!(at("{\"a\":\"x\\\""), ANY);
    }
}

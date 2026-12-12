//! Generated ids to text as they come ([`Detokenizer`]), on the tokenizer of `tests/tiny-tools`:
//! one token per byte, the byte's value, so that a character of two bytes is two tokens.
use std::path::Path;

use mlx_rt_chat::{Detokenizer, Text};

const TOOLS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/tiny-tools");

fn text() -> Text {
    Text::from_dir(Path::new(TOOLS)).unwrap()
}

/// What each token sends, then what the end sends.
fn pieces(text: &Text, stops: &[&str], generated: &str) -> (Vec<String>, String, bool) {
    let mut detokenizer = Detokenizer::new(stops.iter().map(|s| s.to_string()).collect());
    let sent = generated.bytes().map(|byte| detokenizer.push(text, byte.into()).unwrap()).collect();
    let rest = detokenizer.finish(text).unwrap();
    (sent, rest, detokenizer.stopped)
}

#[test]
fn each_token_sends_its_text() {
    let (sent, rest, stopped) = pieces(&text(), &[], "hi there");
    assert_eq!(sent.concat(), "hi there");
    assert!(sent.iter().all(|piece| piece.len() == 1));
    assert_eq!(rest, "");
    assert!(!stopped);
}

#[test]
fn half_a_character_waits_for_the_rest() {
    let (sent, rest, _) = pieces(&text(), &[], "aé€b");
    assert_eq!(sent, ["a", "", "é", "", "", "€", "b"]);
    assert_eq!(rest, "");
}

#[test]
fn a_stop_string_ends_the_text_and_is_not_sent() {
    let (sent, rest, stopped) = pieces(&text(), &["END"], "abENDcd");
    // the E and the N are held while they could begin the stop string; after it nothing is read
    assert_eq!(sent, ["a", "b", "", "", "", "", ""]);
    assert_eq!(rest, "");
    assert!(stopped);
}

#[test]
fn what_only_began_a_stop_string_is_sent_after_all() {
    let (sent, rest, stopped) = pieces(&text(), &["END"], "ENx");
    assert_eq!(sent, ["", "", "ENx"]);
    assert_eq!(rest, "");
    assert!(!stopped);
    // and at the end, what is still held
    let (sent, rest, stopped) = pieces(&text(), &["END"], "abEN");
    assert_eq!(sent.concat(), "ab");
    assert_eq!(rest, "EN");
    assert!(!stopped);
}

#[test]
fn the_earliest_of_several_stop_strings() {
    let (sent, _, stopped) = pieces(&text(), &["cd", "b", ""], "abcd");
    assert_eq!(sent.concat(), "a");
    assert!(stopped);
}

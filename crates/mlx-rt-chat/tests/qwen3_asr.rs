//! Qwen3-ASR's prompt as token ids: what [`prompt`] puts together around the placeholders is
//! what the tokenizer makes of the whole prompt as one text, which is how the reference writes
//! it. On the small tokenizer of `tests/vocab-merges/qwen2` with the audio tokens added.
use std::path::{Path, PathBuf};

use mlx_rt_chat::qwen3_asr::{prompt, prompt_text, Options};
use mlx_rt_chat::Text;

/// A directory of its own for a test, removed when the test is over.
struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// The small vocabulary with the tokens of Qwen3-ASR's prompt after it, from 416.
fn tokenizer(name: &str) -> (Scratch, Text) {
    let from = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/vocab-merges/qwen2");
    let dir = std::env::temp_dir().join(format!("mlx-rt-chat-qwen3-asr-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    for file in ["vocab.json", "merges.txt"] {
        std::fs::copy(from.join(file), dir.join(file)).unwrap();
    }
    let added: Vec<String> = [
        ("<|endoftext|>", true),
        ("<|im_start|>", true),
        ("<|im_end|>", true),
        ("<|audio_start|>", true),
        ("<|audio_end|>", true),
        ("<|audio_pad|>", true),
        ("<asr_text>", false),
    ]
    .iter()
    .enumerate()
    .map(|(i, (token, special))| format!(r#""{}": {{"content": "{token}", "special": {special}}}"#, 416 + i))
    .collect();
    let config = format!(
        r#"{{"tokenizer_class": "Qwen2Tokenizer", "eos_token": "<|im_end|>", "added_tokens_decoder": {{{}}}}}"#,
        added.join(", ")
    );
    std::fs::write(dir.join("tokenizer_config.json"), config).unwrap();
    let text = Text::from_dir(&dir).unwrap();
    (Scratch(dir), text)
}

#[test]
fn the_ids_are_those_of_the_whole_text() {
    let (_scratch, text) = tokenizer("ids");
    let contexts =
        ["", "Names: Ada, Turing.", "\n\nstarts and ends with line breaks\n\n", "  spaces  ", "你好 😀", "ends in '"];
    for context in contexts {
        for language in [None, Some("English"), Some("Chinese")] {
            for placeholders in [0usize, 1, 13, 390] {
                let options = Options { context, language };
                let made = prompt(&text, placeholders, &options).unwrap();
                let whole = text.encode(&prompt_text(placeholders, &options)).unwrap();
                assert_eq!(made.tokens, whole, "{context:?}, {language:?}, {placeholders}");
                assert_eq!(made.placeholders, placeholders);
                // the placeholders, between the start of the sound and its end
                assert_eq!(made.tokens[made.audio_start - 1], 419);
                assert!(made.tokens[made.audio_start..made.audio_start + placeholders].iter().all(|&id| id == 421));
                assert_eq!(made.tokens[made.audio_start + placeholders], 420);
                assert_eq!(made.tokens.iter().filter(|&&id| id == 421).count(), placeholders);
            }
        }
    }
    // with the language given, the prompt ends with the mark the text comes after
    let made = prompt(&text, 2, &Options { context: "", language: Some("English") }).unwrap();
    assert_eq!(made.tokens.last(), Some(&422));
    assert_eq!(text.stop_ids, [418]);
}

#[test]
fn a_tokenizer_without_the_placeholder_is_refused() {
    let tiny = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/tiny-tools");
    let text = Text::from_dir(&tiny).unwrap();
    let error = prompt(&text, 3, &Options::default()).expect_err("no placeholder token").to_string();
    assert!(error.contains("<|audio_pad|>"), "{error}");
}

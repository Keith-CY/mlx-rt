//! Qwen3-ASR's prompt and answer: the chat format a speech-to-text request is written in, and
//! the text the model answers split from the language it names first. Written out by hand from
//! mlx-audio 0.6.12 (`mlx_audio/stt/models/qwen3_asr/qwen3_asr.py`: `_build_prompt`,
//! `extract_language`, `normalize_language`, `_join_chunk_texts`), which the checkpoints'
//! `chat_template.json` agrees with for one sound.
//!
//! The model itself, with the features and the audio tower, is `mlx_rt_models::qwen3_asr`. It
//! says how many placeholders a sound has; nothing here knows the model.
use crate::{Failure, Text};

/// The token before a sound's placeholders.
pub const AUDIO_START: &str = "<|audio_start|>";
/// The placeholder: one for each row the audio tower makes of the sound.
pub const AUDIO_PAD: &str = "<|audio_pad|>";
/// The token after a sound's placeholders.
pub const AUDIO_END: &str = "<|audio_end|>";
/// What the answer has between the language and the text.
pub const ASR_TEXT: &str = "<asr_text>";

/// What is asked of the model about one sound.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Options<'a> {
    /// The system message: words the sound is likely to have, or what it is about. Empty for
    /// none. It is read as the tokenizer reads a text, so a control token written in it is one:
    /// a program that takes it from elsewhere takes them out first
    pub context: &'a str,
    /// The language of the speech, by the name the model uses (`English`, `Chinese`;
    /// [`language_name`] gives it for a code). The answer is then the text alone. `None` lets
    /// the model say which language it hears before the text
    pub language: Option<&'a str>,
}

/// A prompt, as text: `<|im_start|>system\n{context}<|im_end|>\n<|im_start|>user\n
/// <|audio_start|>`, `placeholders` times `<|audio_pad|>`, `<|audio_end|><|im_end|>\n
/// <|im_start|>assistant\n`, and `language {name}<asr_text>` when the language is given.
pub fn prompt_text(placeholders: usize, options: &Options<'_>) -> String {
    let (before, after) = parts(options);
    format!("{before}{}{after}", AUDIO_PAD.repeat(placeholders))
}

/// The prompt before the placeholders and after them.
fn parts(options: &Options<'_>) -> (String, String) {
    let before = format!("<|im_start|>system\n{}<|im_end|>\n<|im_start|>user\n{AUDIO_START}", options.context);
    let mut after = format!("{AUDIO_END}<|im_end|>\n<|im_start|>assistant\n");
    if let Some(language) = options.language {
        after.push_str(&format!("language {language}{ASR_TEXT}"));
    }
    (before, after)
}

/// A prompt as token ids, and where the sound stands in it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Prompt {
    /// The whole prompt, the placeholders in it
    pub tokens: Vec<u32>,
    /// The index of the first placeholder in `tokens`: the `start` of the request's media
    pub audio_start: usize,
    /// The number of placeholders: the `len` of the request's media
    pub placeholders: usize,
}

/// The prompt for a sound of `placeholders` rows (`AudioConfig::placeholders` of the model's
/// crate, for the frames of its features), as the ids `text` gives [`prompt_text`]. `text` is
/// the checkpoint's tokenizer ([`Text::from_dir`]).
pub fn prompt(text: &Text, placeholders: usize, options: &Options<'_>) -> Result<Prompt, Failure> {
    let pad = match text.encode(AUDIO_PAD)?[..] {
        [pad] => pad,
        _ => return Err(format!("{AUDIO_PAD} is not one token of this tokenizer").into()),
    };
    // the placeholders are tokens of their own between two others: the text before them and the
    // text after are read as they would be in one piece
    let (before, after) = parts(options);
    let mut tokens = text.encode(&before)?;
    let audio_start = tokens.len();
    tokens.extend(std::iter::repeat_n(pad, placeholders));
    tokens.extend(text.encode(&after)?);
    Ok(Prompt { tokens, audio_start, placeholders })
}

/// An answer, decoded without its special tokens, as the language it names and its text:
/// `language English<asr_text>Hello.` is `(Some("English"), "Hello.")`. An answer to a prompt
/// that gave the language has no such start and is all text; so is one the model began
/// otherwise. `language None`, which the model writes when it hears no speech, is no language.
pub fn split_answer(answer: &str) -> (Option<&str>, &str) {
    let Some(at) = answer.find(ASR_TEXT).filter(|_| answer.starts_with("language ")) else {
        return (None, answer);
    };
    let language = answer["language ".len()..at].trim();
    let language = (!language.eq_ignore_ascii_case("none") && !language.is_empty()).then_some(language);
    (language, &answer[at + ASR_TEXT.len()..])
}

/// The languages the published checkpoints name, by their ISO 639 codes.
const LANGUAGE_CODES: [(&str, &str); 31] = [
    ("ar", "Arabic"),
    ("cs", "Czech"),
    ("da", "Danish"),
    ("de", "German"),
    ("el", "Greek"),
    ("en", "English"),
    ("es", "Spanish"),
    ("fa", "Persian"),
    ("fi", "Finnish"),
    ("fil", "Filipino"),
    ("fr", "French"),
    ("hi", "Hindi"),
    ("hu", "Hungarian"),
    ("id", "Indonesian"),
    ("it", "Italian"),
    ("ja", "Japanese"),
    ("ko", "Korean"),
    ("mk", "Macedonian"),
    ("ms", "Malay"),
    ("nl", "Dutch"),
    ("pl", "Polish"),
    ("pt", "Portuguese"),
    ("ro", "Romanian"),
    ("ru", "Russian"),
    ("sv", "Swedish"),
    ("th", "Thai"),
    ("tl", "Filipino"),
    ("tr", "Turkish"),
    ("vi", "Vietnamese"),
    ("yue", "Cantonese"),
    ("zh", "Chinese"),
];

/// The name the model uses for a language given by name or by code: `en`, `EN-us` and `english`
/// are `English`, `zh-CN` is `Chinese`, `yue` and `zh-yue` are `Cantonese`. `supported` are the
/// names the checkpoint lists (`support_languages` of its `config.json`), matched whatever
/// their case. A value that is neither a name nor a known code is returned as it is; an empty
/// one is `None`.
pub fn language_name(language: &str, supported: &[String]) -> Option<String> {
    let language = language.trim();
    if language.is_empty() {
        return None;
    }
    let key = language.to_lowercase().replace('_', "-");
    if let Some(name) = supported.iter().find(|name| name.to_lowercase() == key) {
        return Some(name.clone());
    }
    let mut subtags = key.splitn(3, '-');
    let (first, second) = (subtags.next().unwrap_or(""), subtags.next());
    let code = if (first, second) == ("zh", Some("yue")) { "yue" } else { first };
    let known = LANGUAGE_CODES.iter().find(|(known, _)| *known == code).map(|(_, name)| name.to_string());
    Some(known.unwrap_or_else(|| language.to_string()))
}

/// Whether a character is a letter of the Latin script: the blocks from Basic Latin to Latin
/// Extended-B, IPA and the later extensions, and the full-width forms.
fn is_latin_letter(c: char) -> bool {
    c.is_alphabetic()
        && matches!(c as u32,
            0x41..=0x5a | 0x61..=0x7a | 0xaa | 0xba | 0xc0..=0x24f | 0x250..=0x2af | 0x1d00..=0x1dbf
            | 0x1e00..=0x1eff | 0x2c60..=0x2c7f | 0xa720..=0xa7ff | 0xab30..=0xab6f | 0xfb00..=0xfb06
            | 0xff21..=0xff3a | 0xff41..=0xff5a)
}

/// The texts of the pieces of one long sound as one text, each given with its language (as
/// [`split_answer`] gave it, or as the prompt forced it): trimmed, the empty ones left out, and
/// joined with a space, except between two pieces of which one is in a language written without
/// spaces (Chinese, Cantonese, Japanese), where a space is put only between two Latin letters.
pub fn join_pieces<'a>(pieces: impl IntoIterator<Item = (Option<&'a str>, &'a str)>) -> String {
    let unspaced = |language: Option<&str>| matches!(language, Some("Chinese" | "Cantonese" | "Japanese"));
    let mut out = String::new();
    let mut before: Option<&str> = None;
    for (language, text) in pieces {
        let text = text.trim();
        if text.is_empty() {
            continue;
        }
        if let (Some(last), Some(first)) = (out.chars().last(), text.chars().next()) {
            let dense = unspaced(before) || unspaced(language);
            if !dense || (is_latin_letter(last) && is_latin_letter(first)) {
                out.push(' ');
            }
        }
        out.push_str(text);
        before = language;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_prompt_as_text() {
        assert_eq!(
            prompt_text(3, &Options::default()),
            "<|im_start|>system\n<|im_end|>\n<|im_start|>user\n<|audio_start|><|audio_pad|><|audio_pad|><|audio_pad|><|audio_end|><|im_end|>\n<|im_start|>assistant\n"
        );
        assert_eq!(
            prompt_text(1, &Options { context: "Names: Ada, Turing.", language: Some("English") }),
            "<|im_start|>system\nNames: Ada, Turing.<|im_end|>\n<|im_start|>user\n<|audio_start|><|audio_pad|><|audio_end|><|im_end|>\n<|im_start|>assistant\nlanguage English<asr_text>"
        );
    }

    #[test]
    fn an_answer_and_its_language() {
        assert_eq!(split_answer("language English<asr_text>Hello there."), (Some("English"), "Hello there."));
        assert_eq!(split_answer("language Chinese<asr_text>"), (Some("Chinese"), ""));
        assert_eq!(split_answer("language None<asr_text>"), (None, ""));
        assert_eq!(split_answer("Hello there."), (None, "Hello there."));
        // the mark alone, without the start, is text
        assert_eq!(split_answer("it said <asr_text> aloud"), (None, "it said <asr_text> aloud"));
        assert_eq!(split_answer("language of flowers"), (None, "language of flowers"));
        assert_eq!(split_answer(""), (None, ""));
    }

    #[test]
    fn languages_by_name_and_code() {
        let supported: Vec<String> = ["Chinese", "English", "Cantonese"].map(String::from).to_vec();
        let name = |language: &str| language_name(language, &supported);
        assert_eq!(name("english").as_deref(), Some("English"));
        assert_eq!(name(" EN-us ").as_deref(), Some("English"));
        assert_eq!(name("zh_CN").as_deref(), Some("Chinese"));
        assert_eq!(name("zh-yue-HK").as_deref(), Some("Cantonese"));
        assert_eq!(name("yue").as_deref(), Some("Cantonese"));
        assert_eq!(name("fr").as_deref(), Some("French"));
        assert_eq!(name("Klingon").as_deref(), Some("Klingon"));
        assert_eq!(name("  "), None);
    }

    #[test]
    fn pieces_joined() {
        assert_eq!(
            join_pieces([(Some("English"), " Hello. "), (None, ""), (Some("English"), "Again.")]),
            "Hello. Again."
        );
        assert_eq!(join_pieces([(Some("Chinese"), "你好。"), (Some("Chinese"), "再见。")]), "你好。再见。");
        // a Latin word at the end of one piece and at the start of the next keep their space
        assert_eq!(join_pieces([(Some("Chinese"), "我用 Rust"), (Some("English"), "and MLX")]), "我用 Rust and MLX");
        assert_eq!(join_pieces([(Some("Japanese"), "はい"), (Some("English"), "OK")]), "はいOK");
        assert_eq!(join_pieces([(None, "one"), (None, "two")]), "one two");
        assert_eq!(join_pieces(std::iter::empty()), "");
    }
}

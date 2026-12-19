//! A checkpoint with `vocab.json` and `merges.txt` and no `tokenizer.json`: the ids and the
//! decoded text of the small checkpoints in `tests/vocab-merges` against those of Hugging Face
//! transformers' `AutoTokenizer` (`reference.json` beside each, written by
//! `tools/make_reference.py make`), for the tokenizer classes read.
//!
//! Against a real checkpoint, ignored unless asked for: `MLX_RT_VOCAB_MERGES_MODEL` is the
//! directory of `mlx-community/Qwen3-ASR-1.7B-8bit`, whose reference is
//! `tests/vocab-merges/qwen3-asr.json` (`tools/make_reference.py real`).
use std::path::{Path, PathBuf};

use mlx_rt_chat::{Json, Text};

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/vocab-merges")
}

fn ids(value: &Json) -> Vec<u32> {
    let Json::Array(items) = value else { panic!("a list of ids") };
    items
        .iter()
        .map(|id| match id {
            Json::Number(n) => n.as_u64().unwrap() as u32,
            _ => panic!("an id"),
        })
        .collect()
}

/// Every text of `reference`: its ids and what they decode to. The number of texts and of ids.
fn compare(text: &Text, reference: &Path) -> (usize, usize) {
    let expected = Json::parse(&std::fs::read_to_string(reference).unwrap()).unwrap();
    let Some(Json::Array(cases)) = expected.get("cases") else { panic!("cases") };
    let mut tokens = 0;
    for case in cases {
        let written = case.get("text").and_then(Json::as_str).unwrap();
        let want = ids(case.get("ids").unwrap());
        assert_eq!(text.encode(written).unwrap(), want, "the ids of {written:?}");
        assert_eq!(text.encode_plain(written).unwrap(), want, "the ids of {written:?}, as data");
        // a text without it: the reference's decoder and the crate's differ there (see the tool)
        if let Some(decoded) = case.get("decoded").and_then(Json::as_str) {
            assert_eq!(text.decode(&want).unwrap(), decoded, "the text of the ids of {written:?}");
        }
        tokens += want.len();
    }
    (cases.len(), tokens)
}

/// A directory of its own for a test, removed when the test is over.
struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Scratch {
        let dir = std::env::temp_dir().join(format!("mlx-rt-chat-vocab-merges-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Scratch(dir)
    }

    fn copy(&self, from: &Path, names: &[&str]) {
        for name in names {
            std::fs::copy(from.join(name), self.0.join(name)).unwrap();
        }
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn qwen2s_ids_are_transformers() {
    let dir = fixtures().join("qwen2");
    let text = Text::from_dir(&dir).unwrap();
    let (texts, tokens) = compare(&text, &dir.join("reference.json"));
    assert!(texts >= 20 && tokens > 300, "{texts} texts, {tokens} ids");
    // an added token that is not special stays in the text, written as it is
    let ids = text.encode("<cafe\u{301}>").unwrap();
    assert_eq!((ids.len(), text.decode(&ids).unwrap().as_str()), (1, "<caf\u{e9}>"));
    // the end of a turn, from eos_token, ends a generation
    assert_eq!(text.stop_ids, text.encode("<|im_end|>").unwrap());
    assert!(!text.is_qwen4());
}

#[test]
fn gpt2s_ids_are_transformers() {
    for name in ["gpt2", "gpt2-prefix-space"] {
        let dir = fixtures().join(name);
        let text = Text::from_dir(&dir).unwrap();
        let (texts, tokens) = compare(&text, &dir.join("reference.json"));
        assert!(texts >= 20 && tokens > 300, "{name}: {texts} texts, {tokens} ids");
    }
}

/// The tokens write their bytes, as those of a byte-level `tokenizer.json`, and the special
/// ones nothing.
#[test]
fn the_bytes_of_the_tokens() {
    let text = Text::from_dir(&fixtures().join("qwen2")).unwrap();
    let tokens = text.token_bytes();
    let said = "{\"a\": \"你好\", \"b\": [1, 2]}\n";
    let written: Vec<u8> =
        text.encode(said).unwrap().iter().flat_map(|&id| tokens[id as usize].clone().unwrap()).collect();
    assert_eq!(written, said.as_bytes());
    let end = text.encode("<|im_end|>").unwrap();
    assert_eq!(end.len(), 1);
    assert_eq!(tokens[end[0] as usize], None);
}

#[test]
fn a_class_that_is_not_read_is_named() {
    let scratch = Scratch::new("class");
    scratch.copy(&fixtures().join("qwen2"), &["vocab.json", "merges.txt"]);
    std::fs::write(scratch.0.join("tokenizer_config.json"), r#"{"tokenizer_class": "RobertaTokenizer"}"#).unwrap();
    let error = Text::from_dir(&scratch.0).err().expect("a class that is not read").to_string();
    assert!(error.contains("RobertaTokenizer"), "{error}");

    std::fs::write(scratch.0.join("tokenizer_config.json"), "{}").unwrap();
    let error = Text::from_dir(&scratch.0).err().expect("no class").to_string();
    assert!(error.contains("tokenizer_class"), "{error}");
}

/// An added token whose id is not the next one after the vocabulary would be read with
/// another id: the files are refused.
#[test]
fn added_tokens_that_do_not_count_up_are_refused() {
    let scratch = Scratch::new("gap");
    scratch.copy(&fixtures().join("qwen2"), &["vocab.json", "merges.txt"]);
    std::fs::write(
        scratch.0.join("tokenizer_config.json"),
        r#"{"tokenizer_class": "Qwen2Tokenizer", "added_tokens_decoder": {"500": {"content": "<|end|>", "special": true}}}"#,
    )
    .unwrap();
    let error = Text::from_dir(&scratch.0).err().expect("a gap in the ids").to_string();
    assert!(error.contains("<|end|>") && error.contains("500"), "{error}");
}

/// With a `tokenizer.json` in the directory, it is what is read, as before.
#[test]
fn a_tokenizer_json_comes_first() {
    let tiny = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/tiny-tools");
    let scratch = Scratch::new("first");
    scratch.copy(&fixtures().join("qwen2"), &["vocab.json", "merges.txt", "tokenizer_config.json"]);
    scratch.copy(&tiny, &["tokenizer.json"]);
    let (both, alone) = (Text::from_dir(&scratch.0).unwrap(), Text::from_dir(&tiny).unwrap());
    let said = "The quick brown fox, 你好";
    assert_eq!(both.encode(said).unwrap(), alone.encode(said).unwrap());
    // one token per byte there; the merges of vocab.json would give fewer
    assert_eq!(both.encode(said).unwrap().len(), said.len());
    assert!(Text::from_dir(&fixtures().join("qwen2")).unwrap().encode(said).unwrap().len() < said.len());
}

#[test]
#[ignore = "needs a real checkpoint: MLX_RT_VOCAB_MERGES_MODEL"]
fn a_real_checkpoints_ids_are_transformers() {
    let dir = PathBuf::from(std::env::var("MLX_RT_VOCAB_MERGES_MODEL").expect("MLX_RT_VOCAB_MERGES_MODEL"));
    assert!(!dir.join("tokenizer.json").exists(), "the checkpoint has a tokenizer.json");
    let text = Text::from_dir(&dir).unwrap();
    let (texts, tokens) = compare(&text, &fixtures().join("qwen3-asr.json"));
    println!("{texts} texts, {tokens} ids");
    assert_eq!(text.stop_ids, [151643, 151645]);
    assert_eq!(
        text.encode("<|audio_start|><|audio_pad|><|audio_end|><asr_text>").unwrap(),
        [151669, 151676, 151670, 151704]
    );
    assert_eq!(text.decode(&[151644, 11528, 6364, 151704, 13048, 151645]).unwrap(), "language English<asr_text>Hi");
}

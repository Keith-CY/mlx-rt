//! Qwen3.5's text to token ids and back, and the chat format the model was trained on, written
//! out by hand for one user message: for programs that measure the model and want neither a chat
//! template nor the checkpoint's other text files. [`Text`](crate::Text) is the general way, with
//! the checkpoint's own template.
use std::path::Path;

use tokenizers::{DecodeOptions, EncodeOptions, Tokenizer};

use crate::Failure;

/// The token that ends a turn of the conversation.
pub const END_OF_TURN: &str = "<|im_end|>";
/// The token that ends a text outside of any conversation.
pub const END_OF_TEXT: &str = "<|endoftext|>";

/// One user message in Qwen's chat format, up to the point where the answer starts, with thinking
/// switched off: the empty `<think>` block is what the model's template writes for
/// `enable_thinking=false`.
///
/// This is the template written out by hand for that one case. The checkpoint's
/// `chat_template.jinja` also covers system messages, earlier turns, tools, images and the
/// thinking switch; none of that is here, and a change to the template is not picked up.
pub fn chat_prompt(user: &str) -> String {
    format!("<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", user.trim())
}

/// The tokenizer of a model directory.
pub struct Vocabulary {
    tokenizer: Tokenizer,
}

impl Vocabulary {
    /// Reads `tokenizer.json` from the model directory.
    pub fn from_dir(dir: &Path) -> Result<Vocabulary, Failure> {
        let path = dir.join("tokenizer.json");
        let tokenizer = tokenizers::from_file(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        Ok(Vocabulary { tokenizer })
    }

    /// The token ids of `text`. Nothing is added at either end; the markers of the chat format
    /// are in the text already and each becomes its one token.
    pub fn encode(&self, text: &str) -> Result<Vec<i32>, Failure> {
        let mut options = EncodeOptions::default();
        options.add_special_tokens = false;
        let encoding = self.tokenizer.encode(text, &options).wait()?;
        Ok(encoding.iter().flat_map(|encoding| encoding.ids()).map(|&id| id as i32).collect())
    }

    /// The text of `ids`, markers included.
    pub fn decode(&self, ids: &[i32]) -> Result<String, Failure> {
        let ids: Vec<u32> = ids.iter().map(|&id| id as u32).collect();
        self.tokenizer.decode(&ids, &DecodeOptions::keep_specials())
    }

    /// The ids generation stops at: the end of the turn and the end of the text.
    pub fn stop_ids(&self) -> Result<Vec<i32>, Failure> {
        [END_OF_TURN, END_OF_TEXT]
            .iter()
            .map(|token| match self.tokenizer.token_to_id(token) {
                Some(id) => Ok(id as i32),
                None => Err(format!("the tokenizer has no {token} token").into()),
            })
            .collect()
    }
}

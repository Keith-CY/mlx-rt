//! A chat request in the OpenAI interface's shape on its way to the prompt: its images taken out
//! of the messages, the messages through the chat template, the template's text as token ids.
use crate::text::{template_messages, Failure, Json, Text};

/// The messages with every `image_url` part made an `image` part, as chat templates take them,
/// and the URLs of the images in order.
pub fn image_parts(messages: &Json) -> Result<(Json, Vec<String>), Failure> {
    let mut urls = Vec::new();
    let mut messages = messages.clone();
    for message in messages.as_array_mut().ok_or("`messages` is a list")? {
        let Some(parts) = message.get_mut("content").and_then(Json::as_array_mut) else { continue };
        for part in parts {
            match part.get("type").and_then(Json::as_str) {
                Some("text") | Some("image") => {}
                Some("image_url") => {
                    let url = match part.get("image_url") {
                        Some(Json::String(url)) => Some(url.as_str()),
                        Some(entry) => entry.get("url").and_then(Json::as_str),
                        None => None,
                    };
                    urls.push(url.ok_or("an `image_url` part without a URL")?.to_string());
                    *part = Json::Object(vec![("type".to_string(), Json::String("image".to_string()))]);
                }
                other => return Err(format!("a content part of type {other:?}: text and image_url are read").into()),
            }
        }
    }
    Ok((messages, urls))
}

/// The bytes of a `data:` URL.
pub fn data_url(url: &str) -> Result<Vec<u8>, Failure> {
    let rest = url.strip_prefix("data:").ok_or("images are read from data: URLs only")?;
    let (kind, data) = rest.split_once(',').ok_or("a data: URL without a comma")?;
    if !kind.ends_with(";base64") {
        return Err("a data: URL that is not base64".into());
    }
    base64(data).ok_or_else(|| "a data: URL that is not valid base64".into())
}

/// Standard base64, padded or not, spaces and line breaks ignored.
fn base64(text: &str) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(text.len() * 3 / 4);
    let (mut bits, mut count) = (0u32, 0);
    for byte in text.bytes() {
        let value = match byte {
            b'A'..=b'Z' => byte - b'A',
            b'a'..=b'z' => byte - b'a' + 26,
            b'0'..=b'9' => byte - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            b'=' | b' ' | b'\n' | b'\r' | b'\t' => continue,
            _ => return None,
        };
        bits = (bits << 6) | value as u32;
        count += 6;
        if count >= 8 {
            count -= 8;
            out.push((bits >> count) as u8);
        }
    }
    Some(out)
}

impl Text {
    /// The prompt of a chat request as token ids, and the URLs of its images in order.
    ///
    /// `request` is the request's body read with the keys of its objects in their order
    /// ([`Json::parse`]). Its `messages` go through [`image_parts`] and [`template_messages`], then
    /// to the chat template with the request's `tools` and `chat_template_kwargs`
    /// ([`Text::chat_prompt`]), as mlx-lm's server gives them to it. A Qwen4 checkpoint has no
    /// template: its prompt is built by [`crate::qwen4::segments`] ([`Text::chat_tokens`]). Where each image goes in the
    /// prompt is the template's to say: the placeholder it writes for an `image` part.
    pub fn request_prompt(&self, request: &Json) -> Result<(Vec<u32>, Vec<String>), Failure> {
        let messages = request.get("messages").ok_or("`messages` is needed")?;
        let (mut messages, urls) = image_parts(messages)?;
        // Qwen4's format reads the messages as the request has them
        if !self.is_qwen4() {
            template_messages(&mut messages)?;
        }
        Ok((self.chat_tokens(&messages, request.get("tools"), request.get("chat_template_kwargs"))?, urls))
    }
}

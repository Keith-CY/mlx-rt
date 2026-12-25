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

    /// Where the prompt of a chat request parts from the prompts of the conversation's other
    /// requests, as positions of `prompt` (what [`Text::request_prompt`] gave for `request`): what
    /// an engine names as the `snapshots` of a request to mlx-rt's batcher, so that a later
    /// request resumes there, and so that every request of a conversation is read in the same
    /// pieces as far as it goes (the batcher's `exact_resume`).
    ///
    /// They are the end of a leading system message (what conversations with the same
    /// instructions share), the start of every assistant message (where the request that was
    /// answered by it ended), and where the answer to this request starts once it is a message
    /// of the next one. Each is found from the messages before it alone, so that two requests
    /// name the same positions as far as their messages agree: the request is rendered with
    /// those messages and one other message after them, and the position is the length of what
    /// that prompt and `prompt` share. Before the start of an assistant message the position one
    /// before it is named too: the request that the message answered ended there, and a batcher
    /// keeps a snapshot in the block of a prompt's last token.
    ///
    /// Empty for a request with images (their tokens are placed after the prompt is rendered:
    /// [`Text::turn_points_with`] takes them); a position whose rendering fails is left out.
    pub fn turn_points(&self, request: &Json, prompt: &[u32]) -> Vec<u32> {
        self.turn_points_with(request, prompt, None, None)
    }

    /// [`Text::turn_points`] for a request whose images are placed after it is rendered, and
    /// with the positions found before.
    ///
    /// `images` says how the images take their places: `prompt` is then the prompt with the
    /// images placed, and so is every rendering it is compared with. `memo` keeps the positions
    /// found, by the messages they were found from, the request's other fields and the tokens
    /// its images take: the next request of the conversation renders only for the positions
    /// its new messages add, and not once more for every assistant message before them. A memo
    /// is one tokenizer's: the caller keeps one beside each [`Text`]. A position is taken to
    /// depend on the messages before it alone, as the positions are meant to: with a template
    /// that writes a message differently for what follows it, a remembered position may differ
    /// from the one found anew, and is the same for every request that asks.
    pub fn turn_points_with(
        &self,
        request: &Json,
        prompt: &[u32],
        images: Option<&TurnImages<'_>>,
        memo: Option<&TurnMemo>,
    ) -> Vec<u32> {
        use std::hash::{Hash, Hasher};
        let Some(Json::Array(messages)) = request.get("messages") else { return Vec::new() };
        let role = |message: &Json| message.get("role").and_then(Json::as_str).map(str::to_string);
        // how many messages are kept, and the role of the message put after them
        let mut cuts: Vec<(usize, &str)> = Vec::new();
        if messages.len() > 1 && messages.first().and_then(role).as_deref() == Some("system") {
            cuts.push((1, "user"));
        }
        cuts.extend(
            (1..messages.len())
                .filter(|&i| role(&messages[i]).as_deref() == Some("assistant"))
                .map(|i| (i, "assistant")),
        );
        cuts.push((messages.len(), "assistant"));
        // what a position is known by: the request's other fields, which the template reads too
        // (the tools, whether the model reasons), then the messages kept and their images' tokens
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        if let (Some(_), Json::Object(fields)) = (memo, request) {
            for (name, value) in fields.iter().filter(|(name, _)| name != "messages") {
                name.hash(&mut hasher);
                serde_json::to_string(value).unwrap_or_default().hash(&mut hasher);
            }
        }
        let mut hashed = 0;
        let mut points = Vec::new();
        for (keep, role) in cuts {
            let known = memo.map(|memo| {
                for (i, message) in messages.iter().enumerate().take(keep).skip(hashed) {
                    serde_json::to_string(message).unwrap_or_default().hash(&mut hasher);
                    images.and_then(|images| images.counts.get(i)).hash(&mut hasher);
                }
                hashed = keep;
                let mut key = hasher.clone();
                (role, images.is_some()).hash(&mut key);
                (memo, key.finish())
            });
            let found = known.and_then(|(memo, key)| memo.get(key));
            let same = match found {
                Some(same) => same,
                None => {
                    let mut kept: Vec<Json> = messages[..keep].to_vec();
                    kept.push(Json::Object(vec![
                        ("role".to_string(), Json::String(role.to_string())),
                        ("content".to_string(), Json::String("\u{1}".to_string())),
                    ]));
                    let mut cut = request.clone();
                    match cut.get_mut("messages") {
                        Some(list) => *list = Json::Array(kept),
                        None => return Vec::new(),
                    }
                    let Ok((tokens, urls)) = self.request_prompt(&cut) else { continue };
                    let tokens = match images {
                        Some(images) => {
                            let counts: Vec<usize> = images.counts.iter().take(keep).flatten().copied().collect();
                            match (images.place)(tokens, &counts) {
                                Some(tokens) => tokens,
                                None => continue,
                            }
                        }
                        None if !urls.is_empty() => return Vec::new(),
                        None => tokens,
                    };
                    let same = tokens.iter().zip(prompt).take_while(|(a, b)| a == b).count();
                    if let Some((memo, key)) = known {
                        memo.put(key, same);
                    }
                    same
                }
            };
            if same == 0 || same >= prompt.len() {
                continue;
            }
            if role == "assistant" && same > 1 {
                points.push(same as u32 - 1);
            }
            points.push(same as u32);
        }
        points.sort_unstable();
        points.dedup();
        points
    }
}

/// How the images of a request take their places in its prompt, for
/// [`Text::turn_points_with`].
pub struct TurnImages<'a> {
    /// For each message of the request, the tokens each of its images takes
    pub counts: &'a [Vec<usize>],
    /// A rendered prompt, and the tokens each of its images takes, to the prompt with the
    /// images placed; `None` where the two do not match
    pub place: &'a PlaceImages<'a>,
}

/// A rendered prompt, and the tokens each of its images takes, to the prompt with the images
/// placed ([`TurnImages::place`]).
pub type PlaceImages<'a> = dyn Fn(Vec<u32>, &[usize]) -> Option<Vec<u32>> + 'a;

/// The positions [`Text::turn_points_with`] found, kept for the requests to come: of the last
/// few thousand renderings.
#[derive(Default)]
pub struct TurnMemo(std::sync::Mutex<std::collections::HashMap<u64, usize>>);

impl TurnMemo {
    /// How many renderings are remembered before all are forgotten.
    const MOST: usize = 4096;

    pub fn new() -> TurnMemo {
        TurnMemo::default()
    }

    fn get(&self, key: u64) -> Option<usize> {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).get(&key).copied()
    }

    fn put(&self, key: u64, same: usize) {
        let mut known = self.0.lock().unwrap_or_else(|e| e.into_inner());
        if known.len() >= TurnMemo::MOST {
            known.clear();
        }
        known.insert(key, same);
    }
}

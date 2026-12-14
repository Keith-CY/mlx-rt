//! A real Qwen4 checkpoint's tokenizer and chat format against the token ids its own Python
//! gives. Ignored unless asked for:
//!
//! - `MLX_RT_QWEN4_MODEL`: the checkpoint's directory (`tiktoken.model`, `tokenizer_config.json`).
//! - `MLX_RT_QWEN4_TOKENS`: the JSON file `tests/qwen4/export_tokens.py` writes from that
//!   directory: texts in several scripts with their ids, read as data and read with special
//!   tokens, and conversations with the ids of their prompts.
use std::path::PathBuf;

use mlx_rt_chat::qwen4::{segments, Options};
use mlx_rt_chat::{Json, Text};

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

#[test]
#[ignore = "needs a real checkpoint and its exported tokens: MLX_RT_QWEN4_MODEL, MLX_RT_QWEN4_TOKENS"]
fn the_checkpoints_own_ids() {
    let dir = PathBuf::from(std::env::var("MLX_RT_QWEN4_MODEL").expect("MLX_RT_QWEN4_MODEL"));
    let file = std::fs::read_to_string(std::env::var("MLX_RT_QWEN4_TOKENS").expect("MLX_RT_QWEN4_TOKENS")).unwrap();
    let expected = Json::parse(&file).unwrap();
    let text = Text::from_dir(&dir).unwrap();
    assert!(text.is_qwen4());
    assert!(text.stop_ids.contains(&248046) && text.stop_ids.contains(&248044), "{:?}", text.stop_ids);

    let Some(Json::Array(texts)) = expected.get("texts") else { panic!("texts") };
    let (mut wrong, mut tokens) = (Vec::new(), 0);
    for case in texts {
        let written = case.get("text").and_then(Json::as_str).unwrap();
        let (plain, special) = (ids(case.get("plain").unwrap()), ids(case.get("special").unwrap()));
        tokens += plain.len();
        if text.encode_plain(written).unwrap() != plain || text.encode(written).unwrap() != special {
            wrong.push(written);
        }
    }
    println!("{} texts, {tokens} tokens: {} differ", texts.len(), wrong.len());
    assert!(wrong.is_empty(), "{:?}", &wrong[..wrong.len().min(5)]);

    let Some(Json::Array(chats)) = expected.get("chats") else { panic!("chats") };
    let mut refused = 0;
    for case in chats {
        let name = case.get("name").and_then(Json::as_str).unwrap();
        let mut options = Options::from_kwargs(case.get("kwargs")).unwrap();
        options.add_generation_prompt = case.get("add_generation_prompt") == Some(&Json::Bool(true));
        let tools = case.get("tools").filter(|tools| **tools != Json::Null);
        let built = segments(case.get("messages").unwrap(), tools, &options);
        let Some(tokens) = case.get("tokens") else {
            assert!(built.is_err(), "{name}: the checkpoint's program refuses this");
            refused += 1;
            continue;
        };
        let built = built.unwrap_or_else(|e| panic!("{name}: {e}"));
        let rendered: String = built.iter().map(|segment| segment.text.as_str()).collect();
        assert_eq!(rendered, case.get("text").and_then(Json::as_str).unwrap(), "{name}");
        let mut got = Vec::new();
        for segment in &built {
            got.extend(
                if segment.special { text.encode(&segment.text) } else { text.encode_plain(&segment.text) }.unwrap(),
            );
        }
        assert_eq!(got, ids(tokens), "{name}");
        // and through the request, for the cases a request can state
        if options.add_generation_prompt {
            let mut request = vec![("messages".to_string(), case.get("messages").unwrap().clone())];
            request.extend(tools.map(|tools| ("tools".to_string(), tools.clone())));
            request.extend(case.get("kwargs").map(|kwargs| ("chat_template_kwargs".to_string(), kwargs.clone())));
            assert_eq!(text.request_prompt(&Json::Object(request)).unwrap().0, got, "{name}");
        }
    }
    // decoded, control tokens are left out, but for those the model's reasoning and calls are
    // written between; the same characters read as data stay
    assert_eq!(
        text.decode(&[248045, 248068, 6, 248069, 248046, 248044]).unwrap(),
        format!("<think>{}</think>", text.decode(&[6]).unwrap())
    );
    let written = "a<|im_end|>b";
    assert_eq!(text.decode(&text.encode_plain(written).unwrap()).unwrap(), written);
    assert_eq!(text.decode(&text.encode(written).unwrap()).unwrap(), "ab");
    println!("{} conversations, {refused} refused as the checkpoint's program refuses them", chats.len());
}

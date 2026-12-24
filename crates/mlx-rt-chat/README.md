# mlx-rt-chat

Chat for an inference engine: what goes between a chat request and the model's token ids, both ways.
It knows nothing of the model or of MLX; [mlx-rt](https://crates.io/crates/mlx-rt)'s batcher takes the
ids it makes and gives back the ids it reads.

- A checkpoint with a `tiktoken.model` in place of a `tokenizer.json` (Qwen4), and Qwen4's chat format, which is
  built in segments and not by a template (`qwen4`).
- A checkpoint with `vocab.json` and `merges.txt` and no `tokenizer.json` (the files of the tokenizer
  classes `Qwen2Tokenizer` and `GPT2Tokenizer`, with the added tokens of `tokenizer_config.json`), read as
  transformers builds the tokenizer from them.
- A checkpoint's `tokenizer.json`, its chat template (`chat_template.jinja` or `tokenizer_config.json`)
  and the ids that end a generation.
- The chat template rendered as Hugging Face transformers renders it, with
  [minijinja](https://crates.io/crates/minijinja): blocks trimmed, `tojson` as Python's `json.dumps`
  writes it, values as Python's `str` writes them, the keys of the request's objects in their order.
- A chat request in the OpenAI interface's shape to its prompt, as mlx-lm's server gives the messages
  to the template: tool calls and their arguments, `tools`, `chat_template_kwargs`, and the images of
  `image_url` parts taken out as `data:` URLs.
- Qwen3-ASR's prompt for a sound and its answer split into language and text (`qwen3_asr`).
- Generated ids to text as they come, holding back half a character and what could still be the start
  of a stop string.
- Answers held to JSON (`json`): from a JSON Schema, which tokens the answer so far can go on with.
  It reads `type`, `enum`, `const`, `properties`, `required`, `additionalProperties`, `items`,
  `minItems`, `maxItems`, `minLength`, `maxLength`, the bounds of an `integer`, `anyOf`/`oneOf` and
  `$ref`; a keyword that restricts and is not read (`pattern`, `multipleOf`, the bounds of a `number`
  ...) is refused, not ignored, and `format` holds a string to nothing. What is read and its limits:
  [docs/structured-output.md](https://github.com/Keith-CY/mlx-rt/blob/main/docs/structured-output.md).
- With the cargo feature `batcher` (the one part that depends on mlx-rt), `held`: the logits hook
  that holds the requests of mlx-rt's batcher to their formats, checks the tokens proposed to them
  and proposes the tokens the grammar leaves no choice of. A format can be held to one line, with
  `Squeeze` for the white space that is left.
- Which of a conversation's oldest turns to leave out when it is longer than the context, cut by
  whole blocks so that a cached start of the prompt is still resumed from (`trim`).
- A tokenizer's control markers and text from outside made unable to write them, and the text of
  each token of a sequence (`markers`).

The crate is at 0.3: a new minor version may change the interface.

## Use

```toml
mlx-rt-chat = "0.3"
```

```rust
let text = mlx_rt_chat::Text::from_dir(model_directory)?;
let request = mlx_rt_chat::Json::parse(body)?;
let (prompt, image_urls) = text.request_prompt(&request)?;
```

The rest is in the [documentation](https://docs.rs/mlx-rt-chat). The tests, which check the rendering
against what transformers renders, are in the
[repository](https://github.com/Keith-CY/mlx-rt/tree/main/crates/mlx-rt-chat).

## License

Licensed under either of Apache License, Version 2.0 or MIT license, at your option.

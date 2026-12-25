# mlx-rt-server

An OpenAI-compatible server on [mlx-rt](https://crates.io/crates/mlx-rt)'s batcher, as a library: what
an engine built on MLX RT needs between a request in the OpenAI interface's shape and the batcher. It
loads no model: the model, its batcher and its options are the engine's.

It comes in layers that are taken separately.

- **Requests and answers, without I/O.** A request's body to what it sets (`Params`: `max_tokens`,
  the sampling, `stop`, `response_format`, `stream` ...) and to its prompt (`Engine::prompt`: a chat
  request's `messages`, `tools` and `chat_template_kwargs` through the checkpoint's chat template with
  [mlx-rt-chat](https://crates.io/crates/mlx-rt-chat), its images read, placed and named by a hash of
  their pixels, the positions where the batcher keeps snapshots of the state); both to the batcher's
  request (`Prepared`), held to its `response_format` when it has one; and the generation's tokens to
  the chunks of a stream or to one body (`Answer`): content, `reasoning_content`, `tool_calls`, the
  finish reason, `usage` with the cached tokens and the fields a request adds to it. Error bodies
  (`Refusal`). An engine with an HTTP stack of its own, or with requests of another shape, takes this
  layer alone: it gives a request the embeddings of images it made itself (`Prepared::media`, placed by
  the tokens each takes with `place_images` and named by `content_hash` of the file), and reads the
  counts and the finish reason of an answer from the `Answer`. One that shapes its own chunks takes the
  answer in its parts: a `Piece` per token (the text as written, the reasoning, the content, the calls
  of tools), what was held back, and the finish reason and usage as values; `Stops` matches stop strings
  in the content it sends, after its own changes, kept or left out.
- **HTTP** (the cargo feature `http`, on by default): a listener that answers each request on a thread
  of its own, and server-sent events written on the connection, with a comment line while no token
  comes that tells when the client has gone. [tiny_http](https://crates.io/crates/tiny_http); no async
  runtime. `GET /health`, `GET /v1/models`, `POST /v1/completions`, `POST /v1/chat/completions`,
  `POST /tokenize`.
- **What a product changes, without a fork**: limits (the body's bytes, the prompt's tokens,
  `max_tokens`; whether a value of the wrong type is refused or read as absent, and what is done with
  too many `max_tokens` and with `n`); a conversation over a number of tokens refused or with its oldest
  turns left out (`Engine::prompt_within`); and a `Policy`: who may ask, where snapshots are kept (by default where the requests
  of a conversation part), a look at every request before it is submitted, to change it or refuse it,
  fields of its own in the answers, what is done with a failure, and what is answered for an error of
  the batcher. Routes of its own beside the server's (`http::Routes`). The names of the model and of its
  adapters.

Status: early.

## Use

```toml
mlx-rt-server = "0.3"
```

```rust
// the batcher of a loaded model, started with `constraints` as its hook
let engine = mlx_rt_server::Engine::new(batcher, text, "model-name")
    .with_constraints(constraints)
    .with_limits(mlx_rt_server::Limits::new().max_body_bytes(Some(8 << 20)));
let server = mlx_rt_server::http::Server::bind(std::sync::Arc::new(engine), "127.0.0.1", 8080)?;
loop {
    server.poll(std::time::Duration::from_millis(50))?;
}
```

Without the HTTP layer (`default-features = false`):

```rust
let prepared = engine.read(&body, body_text, mlx_rt_server::Kind::Chat)?;
let (mut generation, mut answer) = engine.submit(prepared)?;
for token in generation.by_ref() {
    if let Some(chunk) = answer.push(engine.text(), token?)? {
        // a chunk of the stream
    }
    if answer.done() {
        break;
    }
}
let last = answer.finish(engine.text(), generation.finish(), generation.cached().unwrap_or(0));
```

The rest is in the [documentation](https://docs.rs/mlx-rt-server). A whole server on it, with a command
line, the loading of the models and counters of its own, is
[examples/serve](https://github.com/Keith-CY/mlx-rt/tree/main/examples/serve) of the repository.

## License

Licensed under either of Apache License, Version 2.0 or MIT license, at your option.

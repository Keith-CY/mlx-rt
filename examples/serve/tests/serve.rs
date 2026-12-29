//! The server on the small models of the repository (random weights: the outputs are checked for
//! shape, counts and determinism, not sense): every endpoint, streamed and not, a client that
//! goes away in the middle of a stream, a prefix read back from the disk cache, images given to
//! the small Gemma 4 model, adapters chosen by name, the chat template with tools against
//! transformers' rendering, the requests of a benchmark client, the API key, the line on standard
//! error for an answer the server fails with, and the start and the end of the process.
use std::io::{BufRead, BufReader, Lines, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::process::{Child, ChildStderr, Command, Stdio};
use std::sync::mpsc::{channel, RecvTimeoutError};
use std::sync::{Arc, Mutex, PoisonError, RwLock};
use std::time::{Duration, Instant};

use serde_json::{json, Value};

const MODEL: &str =
    concat!(env!("CARGO_MANIFEST_DIR"), "/../../crates/mlx-rt-models/tests/qwen35/reference/tiny_bf16.safetensors");
const TEXT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/tiny");
const GEMMA: &str =
    concat!(env!("CARGO_MANIFEST_DIR"), "/../../crates/mlx-rt-models/tests/gemma4/reference/vision_bf16.safetensors");
const GEMMA_TEXT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/tiny-gemma4");

struct Server {
    child: Child,
    port: u16,
    /// The lines the server wrote on its standard error after the one that says it listens
    said: Arc<Mutex<Vec<String>>>,
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn start(extra: &[&str]) -> Server {
    start_model(MODEL, TEXT, extra)
}

/// The server on a port the system picks when it listens (`--port 0`), read from the line that
/// says it listens: a port picked by the test and given up before the server takes it could be
/// taken by then.
fn start_model(model: &str, text: &str, extra: &[&str]) -> Server {
    let mut child = spawn(
        Command::new(env!("CARGO_BIN_EXE_mlx-rt-serve"))
            .args(["--model", model, "--tokenizer", text, "--name", "tiny", "--port", "0"])
            .args(extra)
            .stdout(Stdio::null())
            .stderr(Stdio::piped()),
    );
    let mut lines = BufReader::new(child.stderr.take().unwrap()).lines();
    let (port_sender, port) = channel();
    let said = Arc::new(Mutex::new(Vec::new()));
    let kept = said.clone();
    std::thread::spawn(move || {
        let found = listens(&mut lines).map(|(_, port)| port);
        let _ = port_sender.send(found);
        // the rest to the test's standard error, as when the server wrote there itself, and kept
        for line in lines.map_while(Result::ok) {
            let _ = writeln!(std::io::stderr(), "{line}");
            kept.lock().unwrap_or_else(PoisonError::into_inner).push(line);
        }
    });
    let start = Instant::now();
    loop {
        match port.recv_timeout(Duration::from_millis(100)) {
            Ok(Some(port)) => return Server { child, port, said },
            Ok(None) | Err(RecvTimeoutError::Disconnected) => {
                panic!("the server ended before it listened: {:?}", child.wait())
            }
            Err(RecvTimeoutError::Timeout) if start.elapsed() > Duration::from_secs(60) => {
                panic!("the server did not say that it listens")
            }
            Err(RecvTimeoutError::Timeout) => {}
        }
    }
}

/// Reads a server's standard error up to the line that says it listens, passing every line on
/// to the test's: that line and its port, or none if the server ended before it.
fn listens(lines: &mut Lines<BufReader<ChildStderr>>) -> Option<(String, u16)> {
    for line in lines.map_while(Result::ok) {
        let _ = writeln!(std::io::stderr(), "{line}");
        // mlx-rt-serve: <name> on http://<host>:<port> (memory budget ...
        let address = line.strip_prefix("mlx-rt-serve: ").and_then(|rest| rest.split_once(" on http://"));
        let port = address.and_then(|(_, address)| address.split(' ').next()?.rsplit_once(':')?.1.parse().ok());
        if let Some(port) = port {
            return Some((line, port));
        }
    }
    None
}

/// Taken to read while a test makes a socket, and to write while it starts a process. On macOS
/// the standard library marks a new socket or pipe to be closed in a child process with a call
/// after the one that makes it, and a child started between the two keeps it open: a server
/// started by one test would keep another test's socket, and a listening socket its port.
static DESCRIPTORS: RwLock<()> = RwLock::new(());

fn spawn(command: &mut Command) -> Child {
    let _alone = DESCRIPTORS.write().unwrap_or_else(PoisonError::into_inner);
    command.spawn().unwrap()
}

fn connect(port: u16) -> std::io::Result<TcpStream> {
    let _shared = DESCRIPTORS.read().unwrap_or_else(PoisonError::into_inner);
    TcpStream::connect(("127.0.0.1", port))
}

fn send(server: &Server, method: &str, path: &str, body: Option<&Value>) -> std::io::Result<TcpStream> {
    let mut stream = connect(server.port)?;
    stream.set_read_timeout(Some(Duration::from_secs(60)))?;
    let body = body.map(Value::to_string).unwrap_or_default();
    write!(
        stream,
        "{method} {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    )?;
    Ok(stream)
}

/// Status and body of a request.
fn call(server: &Server, method: &str, path: &str, body: Option<&Value>) -> std::io::Result<(u16, String)> {
    let mut stream = send(server, method, path, body)?;
    let mut response = String::new();
    stream.read_to_string(&mut response)?;
    let status = response.split_whitespace().nth(1).and_then(|s| s.parse().ok()).unwrap_or(0);
    let (head, body) = response.split_once("\r\n\r\n").unwrap_or((&response, ""));
    if head.to_ascii_lowercase().contains("transfer-encoding: chunked") {
        return Ok((status, dechunk(body)));
    }
    Ok((status, body.to_string()))
}

/// The body of a response in chunked transfer encoding; every chunk is checked to end where
/// its size says, and the body to end with the empty chunk.
fn dechunk(mut rest: &str) -> String {
    let mut body = String::new();
    loop {
        let (size, after) = rest.split_once("\r\n").expect("a chunk size line");
        let size = usize::from_str_radix(size.trim(), 16).expect("a chunk size");
        if size == 0 {
            return body;
        }
        body.push_str(&after[..size]);
        assert_eq!(&after[size..size + 2], "\r\n");
        rest = &after[size + 2..];
    }
}

fn post(server: &Server, path: &str, body: Value) -> (u16, Value) {
    let (status, text) = call(server, "POST", path, Some(&body)).unwrap();
    (status, serde_json::from_str(&text).unwrap_or_else(|e| panic!("{e}: status {status}: {text}")))
}

/// The events of a streamed response, `[DONE]` as `Value::Null`. A failure after the status line
/// comes as an event with an error: the test fails on it, with the whole stream.
fn events(server: &Server, path: &str, body: Value) -> Vec<Value> {
    let (status, text) = call(server, "POST", path, Some(&body)).unwrap();
    assert_eq!(status, 200, "{text}");
    let events: Vec<Value> = text
        .split("\n\n")
        .filter_map(|event| event.strip_prefix("data: "))
        .map(|data| match data {
            "[DONE]" => Value::Null,
            _ => serde_json::from_str(data).unwrap_or_else(|e| panic!("{e}: {text}")),
        })
        .collect();
    assert!(events.iter().all(|event| event.get("error").is_none()), "{text}");
    events
}

#[test]
fn every_endpoint() {
    let server = start(&[]);

    let (status, models) = call(&server, "GET", "/v1/models", None).unwrap();
    assert_eq!(status, 200, "{models}");
    let models: Value = serde_json::from_str(&models).unwrap();
    assert_eq!(models["data"][0]["id"], "tiny");

    // a completion: as many tokens as asked for, and the same text twice (greedy)
    let ask = json!({"prompt": "hello", "max_tokens": 8, "temperature": 0, "ignore_eos": true});
    let (status, first) = post(&server, "/v1/completions", ask.clone());
    assert_eq!(status, 200, "{first}");
    assert_eq!(first["object"], "text_completion");
    assert_eq!(first["usage"]["prompt_tokens"], 5);
    assert_eq!(first["usage"]["completion_tokens"], 8);
    assert_eq!(first["usage"]["total_tokens"], 13);
    assert_eq!(first["choices"][0]["finish_reason"], "length");
    let (status, second) = post(&server, "/v1/completions", ask.clone());
    assert_eq!(status, 200, "{second}");
    assert_eq!(first["choices"][0]["text"], second["choices"][0]["text"], "{first}\n{second}");

    // token ids as the prompt: "hello" is these bytes
    let ids = json!({"prompt": [104, 101, 108, 108, 111], "max_tokens": 8, "temperature": 0, "ignore_eos": true});
    let (status, by_ids) = post(&server, "/v1/completions", ids);
    assert_eq!(status, 200, "{by_ids}");
    assert_eq!(by_ids["choices"][0]["text"], first["choices"][0]["text"], "{by_ids}\n{first}");

    // streamed: a chunk per token, the last with the finish reason and the usage, then [DONE]
    let mut streamed = ask.clone();
    streamed["stream"] = json!(true);
    let chunks = events(&server, "/v1/completions", streamed);
    assert_eq!(chunks.last(), Some(&Value::Null));
    let data = &chunks[..chunks.len() - 1];
    assert_eq!(data.len(), 9, "{data:?}");
    let last = data.last().unwrap();
    assert_eq!(last["choices"][0]["finish_reason"], "length");
    assert_eq!(last["usage"]["completion_tokens"], 8);
    let text: String = data.iter().map(|c| c["choices"][0]["text"].as_str().unwrap()).collect();
    assert_eq!(text, first["choices"][0]["text"].as_str().unwrap(), "{data:?}\n{first}");

    // chat, with the template of tests/tiny
    let chat = json!({
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 6, "temperature": 0, "ignore_eos": true
    });
    let (status, answer) = post(&server, "/v1/chat/completions", chat.clone());
    assert_eq!(status, 200, "{answer}");
    assert_eq!(answer["object"], "chat.completion");
    assert_eq!(answer["choices"][0]["message"]["role"], "assistant");
    // "<user>hi\n<assistant>"
    assert_eq!(answer["usage"]["prompt_tokens"], 20);
    assert_eq!(answer["usage"]["completion_tokens"], 6);
    let mut chat_stream = chat;
    chat_stream["stream"] = json!(true);
    let chunks = events(&server, "/v1/chat/completions", chat_stream);
    assert_eq!(chunks[0]["object"], "chat.completion.chunk");
    assert_eq!(chunks[chunks.len() - 2]["usage"]["completion_tokens"], 6);
    let text: String =
        chunks[..chunks.len() - 1].iter().map(|c| c["choices"][0]["delta"]["content"].as_str().unwrap()).collect();
    assert_eq!(text, answer["choices"][0]["message"]["content"].as_str().unwrap(), "{chunks:?}\n{answer}");

    // sampling with a seed is repeatable too
    let seeded = json!({"prompt": "hello", "max_tokens": 8, "temperature": 0.8, "seed": 7, "ignore_eos": true});
    let (status, a) = post(&server, "/v1/completions", seeded.clone());
    assert_eq!(status, 200, "{a}");
    let (status, b) = post(&server, "/v1/completions", seeded);
    assert_eq!(status, 200, "{b}");
    assert_eq!(a["choices"][0]["text"], b["choices"][0]["text"], "{a}\n{b}");

    // what is wrong with a request is said, with 400
    let (status, text) = call(&server, "POST", "/v1/completions", Some(&json!({"max_tokens": 3}))).unwrap();
    assert_eq!(status, 400, "{text}");
    let (status, _) = call(&server, "GET", "/v1/nothing", None).unwrap();
    assert_eq!(status, 404);
}

#[test]
fn a_client_that_goes_away_ends_its_request() {
    // one sequence at a time: a request left running would hold up the next one
    let server = start(&["--max-sequences", "1"]);
    let long = json!({"prompt": "hello", "max_tokens": 100000, "temperature": 0, "ignore_eos": true, "stream": true});
    let stream = send(&server, "POST", "/v1/completions", Some(&long)).unwrap();
    let mut reader = BufReader::new(stream);
    let mut seen = 0;
    let mut line = String::new();
    while seen < 5 {
        line.clear();
        assert!(reader.read_line(&mut line).unwrap() > 0, "the stream ended");
        if line.starts_with("data: ") {
            seen += 1;
        }
    }
    drop(reader);

    let start = Instant::now();
    let (status, answer) = post(
        &server,
        "/v1/completions",
        json!({"prompt": "hi", "max_tokens": 4, "temperature": 0, "ignore_eos": true}),
    );
    assert_eq!(status, 200, "{answer}");
    assert_eq!(answer["usage"]["completion_tokens"], 4);
    assert!(start.elapsed() < Duration::from_secs(20), "the next request waited {:?}", start.elapsed());
}

/// `/v1/stats`, polled until `ready` says yes (for up to 20 s).
fn stats_when(server: &Server, ready: impl Fn(&Value) -> bool) -> Value {
    let start = Instant::now();
    loop {
        let (status, text) = call(server, "GET", "/v1/stats", None).unwrap();
        assert_eq!(status, 200, "{text}");
        let stats: Value = serde_json::from_str(&text).unwrap();
        if ready(&stats) {
            return stats;
        }
        assert!(start.elapsed() < Duration::from_secs(20), "{stats}");
        std::thread::sleep(Duration::from_millis(20));
    }
}

#[test]
fn a_prefix_that_left_memory_comes_back_from_the_disk_cache() {
    let dir = std::env::temp_dir().join(format!("mlx-rt-serve-disk-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    // 200 tokens (a byte each): 6 full blocks of 32
    let prompt: String = (0..200).map(|i| char::from(b'a' + (i * 7 % 26) as u8)).collect();
    let ask = json!({"prompt": prompt, "max_tokens": 8, "temperature": 0, "ignore_eos": true});
    // without the option: the answer to compare with, and no tier in the counters
    let plain = start(&[]);
    let (status, expected) = post(&plain, "/v1/completions", ask.clone());
    assert_eq!(status, 200, "{expected}");
    assert!(stats_when(&plain, |_| true)["disk_files"].is_null());
    drop(plain);
    // a prefix cache too small for one block: everything leaves memory when its request ends
    let options = ["--prefix-cache", "0.000001", "--disk-cache", dir.to_str().unwrap(), "--disk-cache-limit", "1"];
    let server = start(&options);
    let (status, first) = post(&server, "/v1/completions", ask.clone());
    assert_eq!(status, 200, "{first}");
    assert_eq!(first["usage"]["prompt_tokens_details"]["cached_tokens"], 0, "{first}");
    assert_eq!(first["choices"][0]["text"], expected["choices"][0]["text"], "{first}\n{expected}");
    let written = |stats: &Value| {
        stats["cached_blocks"] == 0 && stats["spilling_bytes"] == 0 && stats["disk_files"].as_u64() >= Some(7)
    };
    let stats = stats_when(&server, written);
    assert_eq!(stats["unspilled"], 0, "{stats}");
    // read back from the files: the same answer, the 6 blocks not read again
    let (status, second) = post(&server, "/v1/completions", ask.clone());
    assert_eq!(status, 200, "{second}");
    assert_eq!(second["usage"]["prompt_tokens_details"]["cached_tokens"], 192, "{second}");
    assert_eq!(second["choices"][0]["text"], expected["choices"][0]["text"], "{second}\n{expected}");
    let stats = stats_when(&server, |stats| stats["running"] == 0);
    assert_eq!(stats["restored_blocks"], 6, "{stats}");
    assert!(stats["disk_read_bytes"].as_u64() > Some(0), "{stats}");
    // every file written is still there: the bytes written are the bytes of the files
    assert!(stats["disk_written_bytes"].as_u64() > Some(0), "{stats}");
    assert_eq!(stats["disk_written_bytes"], stats["disk_bytes"], "{stats}");
    assert_eq!(stats["disk_over_budget_files"], 0, "{stats}");
    drop(server);
    // and after a restart with the same directory
    let server = start(&options);
    let (status, third) = post(&server, "/v1/completions", ask);
    assert_eq!(status, 200, "{third}");
    assert_eq!(third["usage"]["prompt_tokens_details"]["cached_tokens"], 192, "{third}");
    assert_eq!(third["choices"][0]["text"], expected["choices"][0]["text"], "{third}\n{expected}");
    drop(server);
    let _ = std::fs::remove_dir_all(&dir);
}

fn base64(bytes: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for chunk in bytes.chunks(3) {
        let n = chunk.iter().enumerate().fold(0u32, |n, (i, &b)| n | (b as u32) << (16 - 8 * i));
        for i in 0..4 {
            match i <= chunk.len() {
                true => out.push(ALPHABET[(n >> (18 - 6 * i) & 63) as usize] as char),
                false => out.push('='),
            }
        }
    }
    out
}

fn image_url(file: &str) -> Value {
    let bytes = std::fs::read(format!("{GEMMA_TEXT}/{file}")).unwrap();
    json!({"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{}", base64(&bytes))}})
}

#[test]
fn images_go_to_the_vision_tower() {
    // blocks of 16 tokens: the first holds the text before the image (4 tokens: the begin, the
    // turn, the role and the image's begin token) and the image's 12, so it ends where the image's
    // span ends and can be taken again by a later request (a block ending inside the span could not)
    let server = start_model(GEMMA, GEMMA_TEXT, &["--block-size", "16"]);
    let ask = |content: Value| json!({"messages": [{"role": "user", "content": content}], "max_tokens": 6, "temperature": 0, "ignore_eos": true});
    let question = json!({"type": "text", "text": "what is in this picture ?"});

    // the image of 61 by 45 pixels is resized to 48 by 36 for the budget of 16 soft tokens: 12 of
    // them between the begin and end tokens, where the template put one placeholder
    let (status, plain) = post(&server, "/v1/chat/completions", ask(json!([question])));
    assert_eq!(status, 200, "{plain}");
    let (status, first) = post(&server, "/v1/chat/completions", ask(json!([image_url("picture.png"), question])));
    assert_eq!(status, 200, "{first}");
    let added = first["usage"]["prompt_tokens"].as_u64().unwrap() - plain["usage"]["prompt_tokens"].as_u64().unwrap();
    assert_eq!(added, 14);
    assert_eq!(first["usage"]["completion_tokens"], 6);
    // the same answer again (greedy), from the cached block of the image's tokens this time
    let (status, second) = post(&server, "/v1/chat/completions", ask(json!([image_url("picture.png"), question])));
    assert_eq!(status, 200, "{second}");
    assert_eq!(first["choices"][0]["message"], second["choices"][0]["message"], "{first}\n{second}");
    assert_eq!(second["usage"]["prompt_tokens_details"]["cached_tokens"], 16, "{second}");

    // another image: its own blocks, and streamed
    let events = events(
        &server,
        "/v1/chat/completions",
        json!({"messages": [{"role": "user", "content": [image_url("small.png"), question]}], "max_tokens": 4,
               "temperature": 0, "ignore_eos": true, "stream": true}),
    );
    assert_eq!(events.last(), Some(&Value::Null));

    // what is refused: an image by URL, a part of another type
    let by_url = json!({"type": "image_url", "image_url": {"url": "https://example.com/a.png"}});
    let (status, _) = post(&server, "/v1/chat/completions", ask(json!([by_url, question])));
    assert_eq!(status, 400);
    let (status, _) = post(&server, "/v1/chat/completions", ask(json!([{"type": "input_audio"}, question])));
    assert_eq!(status, 400);
}

#[test]
fn a_text_model_refuses_images() {
    let server = start(&[]);
    let body = json!({"messages": [{"role": "user", "content": [image_url("small.png"), {"type": "text", "text": "hi"}]}],
                      "max_tokens": 2});
    let (status, reply) = post(&server, "/v1/chat/completions", body);
    assert_eq!(status, 400, "{reply}");
}

/// `response_format`: whatever the model would write (this one's weights are random), the
/// content is JSON the schema accepts, greedy or drawn, streamed or not, with requests held and
/// not held running together; what is asked for and not served is refused.
#[test]
fn a_response_format_holds_the_answer_to_json() {
    let server = start(&["--prompt-lookup", "on", "--prompt-lookup-min", "1", "--speculation", "always"]);
    let schema = json!({
        "type": "object",
        "additionalProperties": false,
        "required": ["action", "sure", "due", "tags"],
        "properties": {
            "action": {"type": "string", "enum": ["reply", "archive", "ignore"]},
            "sure": {"type": "boolean"},
            "due": {"type": "null"},
            "tags": {"type": "array", "maxItems": 2, "items": {"enum": ["a", "b", 7]}}
        }
    });
    let format = json!({"type": "json_schema", "json_schema": {"name": "triage", "strict": true, "schema": schema}});
    let check = |content: &str| {
        let value: Value = serde_json::from_str(content).unwrap_or_else(|e| panic!("{e}: {content:?}"));
        let object = value.as_object().unwrap_or_else(|| panic!("{content:?}"));
        assert_eq!(object.len(), 4, "{content:?}");
        assert!(["reply", "archive", "ignore"].iter().any(|action| object["action"] == *action), "{content:?}");
        assert!(object["sure"].is_boolean() && object["due"].is_null(), "{content:?}");
        let tags = object["tags"].as_array().unwrap_or_else(|| panic!("{content:?}"));
        assert!(tags.len() <= 2 && tags.iter().all(|tag| tag == "a" || tag == "b" || tag == 7), "{content:?}");
    };
    let ask = |sampling: Value| {
        let mut body = json!({"messages": [{"role": "user", "content": "Sort this mail."}], "max_tokens": 2000,
            "response_format": format});
        for (key, value) in sampling.as_object().unwrap() {
            body[key] = value.clone();
        }
        body
    };
    for sampling in [
        json!({"temperature": 0}),
        json!({"temperature": 1.5, "seed": 3}),
        json!({"temperature": 0.8, "seed": 4, "top_k": 50}),
    ] {
        let (status, answer) = post(&server, "/v1/chat/completions", ask(sampling.clone()));
        assert_eq!(status, 200, "{answer}");
        assert_eq!(answer["choices"][0]["finish_reason"], "stop", "{sampling}: {answer}");
        check(answer["choices"][0]["message"]["content"].as_str().unwrap());
    }
    // streamed, beside a request that is not held
    let free = json!({"prompt": "hello", "max_tokens": 48, "temperature": 0, "ignore_eos": true});
    std::thread::scope(|scope| {
        let beside = scope.spawn(|| post(&server, "/v1/completions", free.clone()));
        let mut streamed = ask(json!({"temperature": 1.0, "seed": 9}));
        streamed["stream"] = json!(true);
        let content: String = events(&server, "/v1/chat/completions", streamed)
            .iter()
            .filter_map(|event| event["choices"][0]["delta"]["content"].as_str().map(str::to_string))
            .collect();
        check(&content);
        let (status, answer) = beside.join().unwrap();
        assert_eq!(status, 200, "{answer}");
        assert_eq!(answer["usage"]["completion_tokens"], 48, "{answer}");
    });
    // any object
    let mut body = ask(json!({"temperature": 0}));
    body["response_format"] = json!({"type": "json_object"});
    body["max_tokens"] = json!(64);
    let (status, answer) = post(&server, "/v1/chat/completions", body);
    assert_eq!(status, 200, "{answer}");
    let content = answer["choices"][0]["message"]["content"].as_str().unwrap();
    assert!(content.trim_start().starts_with('{'), "{content:?}");
    if answer["choices"][0]["finish_reason"] == "stop" {
        assert!(serde_json::from_str::<Value>(content).is_ok_and(|value| value.is_object()), "{content:?}");
    }
    // with no token to end it, the answer ends where nothing can follow it: an object at its
    // closing bracket, a number at its last digit
    let mut body = ask(json!({"temperature": 1.0, "seed": 5, "ignore_eos": true}));
    let (status, answer) = post(&server, "/v1/chat/completions", body.clone());
    assert_eq!(status, 200, "{answer}");
    assert_eq!(answer["choices"][0]["finish_reason"], "stop", "{answer}");
    check(answer["choices"][0]["message"]["content"].as_str().unwrap());
    body["response_format"] = json!({"type": "json_schema", "json_schema": {"schema": {"type": "integer"}}});
    let (status, answer) = post(&server, "/v1/chat/completions", body);
    assert_eq!(status, 200, "{answer}");
    assert_eq!(answer["choices"][0]["finish_reason"], "stop", "{answer}");
    let content = answer["choices"][0]["message"]["content"].as_str().unwrap().trim();
    let digits = content.strip_prefix('-').unwrap_or(content);
    assert!(
        !digits.is_empty() && digits.len() <= 40 && digits.bytes().all(|byte| byte.is_ascii_digit()),
        "{content:?}"
    );
    assert!(digits == "0" || !digits.starts_with('0'), "{content:?}");
    // not served: said, not passed over
    for (format, word) in [
        (json!({"type": "json_schema", "json_schema": {"schema": {"type": "string", "pattern": "^a"}}}), "pattern"),
        (json!({"type": "json_schema", "json_schema": {}}), "schema"),
        (json!({"type": "xml"}), "response_format.type"),
    ] {
        let mut body = ask(json!({"temperature": 0}));
        body["response_format"] = format;
        let (status, answer) = post(&server, "/v1/chat/completions", body);
        assert_eq!(status, 400, "{answer}");
        assert!(answer["error"]["message"].as_str().unwrap().contains(word), "{answer}");
    }
    // the tokens proposed to a held request change nothing of its answer: the proposer's, and
    // the hook's own once an answer wrote what stands between its values. The same
    // requests, of a server that proposes nothing to a held request
    let unproposed = start(&["--format-proposals", "off"]);
    let asked = [
        json!({"temperature": 0}),
        json!({"temperature": 0, "max_tokens": 300}),
        json!({"temperature": 0.9, "seed": 11}),
        json!({"temperature": 0}),
        json!({"temperature": 1.2, "seed": 12, "top_k": 40}),
        json!({"temperature": 0}),
    ];
    let before = stats_when(&server, |stats| stats["running"] == 0);
    for sampling in &asked {
        let answers = [&server, &unproposed].map(|server| {
            let (status, answer) = post(server, "/v1/chat/completions", ask(sampling.clone()));
            assert_eq!(status, 200, "{answer}");
            (answer["choices"][0]["message"]["content"].clone(), answer["usage"]["completion_tokens"].clone())
        });
        assert_eq!(answers[0], answers[1], "{sampling}");
    }
    let after = stats_when(&server, |stats| stats["running"] == 0);
    let count = |stats: &Value, name: &str| stats["format"][name].as_u64().unwrap();
    assert!(count(&after, "expected_agreed") > count(&before, "expected_agreed"), "{after}");
    assert!(after["accepted_tokens"].as_u64() > before["accepted_tokens"].as_u64(), "{after}");
    let none = stats_when(&unproposed, |stats| stats["running"] == 0);
    assert_eq!((none["proposed_tokens"].as_u64(), count(&none, "expected_agreed")), (Some(0), 0), "{none}");
    // requests that are not held are served as before, proposals and all
    let before = stats_when(&server, |stats| stats["running"] == 0)["proposed_tokens"].as_u64().unwrap();
    let prompt: String = (0..90).map(|i| char::from(b'a' + (i * 5 % 7) as u8)).collect();
    let (status, _) = post(
        &server,
        "/v1/completions",
        json!({"prompt": prompt, "max_tokens": 40, "temperature": 0, "ignore_eos": true}),
    );
    assert_eq!(status, 200);
    let after = stats_when(&server, |stats| stats["running"] == 0)["proposed_tokens"].as_u64().unwrap();
    assert!(after > before, "{before} proposed tokens before, {after} after");
}

/// `response_format` with lengths of strings and bounds of integers: whatever the model would
/// write (this one's weights are random), every string has the characters the schema allows and
/// every integer is within its bounds, with tokens proposed and without; schemas whose lengths
/// or bounds leave nothing, and bounds that are not served, are refused.
#[test]
fn a_response_format_holds_lengths_and_bounds() {
    let server = start(&["--prompt-lookup", "on", "--prompt-lookup-min", "1", "--speculation", "always"]);
    let unproposed = start(&["--format-proposals", "off"]);
    let schema = json!({
        "type": "object",
        "additionalProperties": false,
        "required": ["reason", "priority", "summary", "count", "code", "offset"],
        "properties": {
            "reason": {"type": "string", "maxLength": 60},
            "priority": {"type": "integer", "minimum": 1, "maximum": 5},
            "summary": {"type": "string", "maxLength": 80},
            "count": {"type": "integer", "minimum": 0, "maximum": 1000},
            "code": {"type": "string", "minLength": 2, "maxLength": 3},
            "offset": {"type": "integer", "exclusiveMinimum": -120, "exclusiveMaximum": -17}
        }
    });
    let check = |content: &str| {
        let value: Value = serde_json::from_str(content).unwrap_or_else(|e| panic!("{e}: {content:?}"));
        let object = value.as_object().unwrap_or_else(|| panic!("{content:?}"));
        assert_eq!(object.len(), 6, "{content:?}");
        for (key, least, most) in [("reason", 0, 60), ("summary", 0, 80), ("code", 2, 3)] {
            let length = object[key].as_str().unwrap_or_else(|| panic!("{key}: {content:?}")).chars().count();
            assert!((least..=most).contains(&length), "{key} has {length} characters: {content:?}");
        }
        for (key, least, most) in [("priority", 1, 5), ("count", 0, 1000), ("offset", -119, -18)] {
            let whole = object[key].as_i64().unwrap_or_else(|| panic!("{key}: {content:?}"));
            assert!((least..=most).contains(&whole), "{key} is {whole}: {content:?}");
        }
    };
    let ask = |sampling: &Value| {
        let mut body = json!({"messages": [{"role": "user", "content": "Sort this mail."}], "max_tokens": 6000,
            "response_format": {"type": "json_schema", "json_schema": {"name": "triage", "schema": schema}}});
        for (key, value) in sampling.as_object().unwrap() {
            body[key] = value.clone();
        }
        body
    };
    // nothing in the schema goes on without end, so every answer ends, and of itself
    let mut filled = false;
    for sampling in [
        json!({"temperature": 0}),
        json!({"temperature": 1.5, "seed": 3}),
        json!({"temperature": 0.8, "seed": 4, "top_k": 50}),
        json!({"temperature": 0}),
        json!({"temperature": 1.0, "seed": 21, "ignore_eos": true}),
        json!({"temperature": 2.0, "seed": 22}),
        json!({"temperature": 0}),
    ] {
        let answers = [&server, &unproposed].map(|server| {
            let (status, answer) = post(server, "/v1/chat/completions", ask(&sampling));
            assert_eq!(status, 200, "{answer}");
            assert_eq!(answer["choices"][0]["finish_reason"], "stop", "{sampling}: {answer}");
            (answer["choices"][0]["message"]["content"].clone(), answer["usage"]["completion_tokens"].clone())
        });
        assert_eq!(answers[0], answers[1], "{sampling}");
        let content = answers[0].0.as_str().unwrap();
        check(content);
        let value: Value = serde_json::from_str(content).unwrap();
        filled |= value["reason"].as_str().unwrap().chars().count() == 60;
    }
    // weights that are random write on: the lengths were what ended the strings
    assert!(filled, "no answer filled its `reason`");
    // streamed
    let mut streamed = ask(&json!({"temperature": 1.0, "seed": 9}));
    streamed["stream"] = json!(true);
    let content: String = events(&server, "/v1/chat/completions", streamed)
        .iter()
        .filter_map(|event| event["choices"][0]["delta"]["content"].as_str().map(str::to_string))
        .collect();
    check(&content);
    // a value alone
    for (schema, least, most) in [
        (json!({"type": "integer", "minimum": -5, "maximum": -5}), -5, -5),
        (json!({"type": "integer", "minimum": 250, "maximum": 260}), 250, 260),
        (json!({"type": "integer", "minimum": 0.5, "exclusiveMaximum": 3}), 1, 2),
    ] {
        let mut body = ask(&json!({"temperature": 1.0, "seed": 5}));
        body["response_format"] = json!({"type": "json_schema", "json_schema": {"schema": schema}});
        let (status, answer) = post(&server, "/v1/chat/completions", body);
        assert_eq!(status, 200, "{answer}");
        let content = answer["choices"][0]["message"]["content"].as_str().unwrap();
        let whole: i64 = content.trim().parse().unwrap_or_else(|e| panic!("{e}: {content:?}"));
        assert!((least..=most).contains(&whole), "{content:?}");
    }
    // refused: said, not passed over
    for (schema, word) in [
        (json!({"type": "string", "minLength": 5, "maxLength": 4}), "minLength"),
        (json!({"type": "integer", "minimum": 3, "maximum": 2}), "no whole number"),
        (json!({"type": "number", "minimum": 0}), "minimum"),
        (json!({"type": "integer", "multipleOf": 5}), "multipleOf"),
        (json!({"type": "object", "properties": {"n": {"type": "integer", "maximum": 1e30}}}), "64 bits"),
    ] {
        let mut body = ask(&json!({"temperature": 0}));
        body["response_format"] = json!({"type": "json_schema", "json_schema": {"schema": schema}});
        let (status, answer) = post(&server, "/v1/chat/completions", body);
        assert_eq!(status, 400, "{answer}");
        assert!(answer["error"]["message"].as_str().unwrap().contains(word), "{answer}");
    }
    let stats = stats_when(&server, |stats| stats["running"] == 0);
    assert!(stats["format"]["expected_agreed"].as_u64() > Some(0), "{stats}");
}

/// Speculative decoding: with prompt lookup the answers are those of the server without it, and
/// the counters say what was proposed.
#[test]
fn proposed_tokens_change_no_answer() {
    let prompt: String = (0..90).map(|i| char::from(b'a' + (i * 5 % 7) as u8)).collect();
    let asks = [
        json!({"prompt": prompt, "max_tokens": 40, "temperature": 0, "ignore_eos": true}),
        json!({"prompt": "hello", "max_tokens": 24, "temperature": 0.9, "seed": 11, "top_k": 30, "ignore_eos": true}),
    ];
    let plain = start(&[]);
    let expected: Vec<Value> = asks
        .iter()
        .map(|ask| {
            let (status, answer) = post(&plain, "/v1/completions", ask.clone());
            assert_eq!(status, 200, "without prompt lookup: {answer}");
            answer
        })
        .collect();
    let stats = stats_when(&plain, |stats| stats["running"] == 0);
    assert_eq!(stats["proposed_tokens"], 0, "{stats}");
    drop(plain);
    let always = ["--speculation", "always"];
    for options in [
        &["--prompt-lookup", "on", "--prompt-lookup-min", "1", always[0], always[1]][..],
        &["--prompt-lookup", "on", "--prompt-lookup-min", "1"],
    ] {
        let server = start(options);
        for (ask, expected) in asks.iter().zip(&expected) {
            let (status, answer) = post(&server, "/v1/completions", ask.clone());
            assert_eq!(status, 200, "{options:?}: {answer}");
            assert_eq!(
                answer["choices"][0]["text"], expected["choices"][0]["text"],
                "{options:?}:\n{answer}\n{expected}"
            );
            assert_eq!(answer["usage"], expected["usage"], "{options:?}:\n{answer}\n{expected}");
        }
        let stats = stats_when(&server, |stats| stats["running"] == 0);
        // adaptive: proposals where they pay, which on a model this small may be nowhere
        if options.contains(&"always") {
            assert!(stats["proposed_tokens"].as_u64() > Some(0), "{options:?}: {stats}");
        }
        // a request that asks for none is given none
        let before = stats["proposed_tokens"].clone();
        let mut none = asks[0].clone();
        none["num_draft_tokens"] = json!(0);
        none["prompt"] = json!("another prompt, read by nobody before");
        let (status, answer) = post(&server, "/v1/completions", none);
        assert_eq!(status, 200, "{options:?}: {answer}");
        let stats = stats_when(&server, |stats| stats["running"] == 0);
        assert_eq!(stats["proposed_tokens"], before, "{options:?}: {stats}");
    }
}

#[test]
fn adapters_are_models_chosen_by_name() {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../crates/mlx-rt-models/tests/qwen35/reference/adapters");
    let (lora, dora) = (format!("lora={dir}/lora"), format!("dora={dir}/dora"));
    // the float32 model: the same answer is asked of a prompt read whole and of one resumed from
    // the cache, which in bfloat16 can round to another token of this random model
    let model =
        concat!(env!("CARGO_MANIFEST_DIR"), "/../../crates/mlx-rt-models/tests/qwen35/reference/tiny_f32.safetensors");
    // the base model by the name `--served-model-name` gives it
    let server = start_model(model, TEXT, &["--served-model-name", "base", "--lora-modules", &lora, &dora]);

    // the model, and each adapter as a model whose parent it is
    let (status, models) = call(&server, "GET", "/v1/models", None).unwrap();
    assert_eq!(status, 200, "{models}");
    let models: Value = serde_json::from_str(&models).unwrap();
    let ids: Vec<&str> = models["data"].as_array().unwrap().iter().map(|m| m["id"].as_str().unwrap()).collect();
    assert_eq!(ids, ["base", "lora", "dora"]);
    assert_eq!(models["data"][1]["parent"], "base");
    assert_eq!(models["data"][1]["root"], format!("{dir}/lora"));
    assert!(models["data"][0].get("parent").is_none());
    let (status, stats) = call(&server, "GET", "/v1/stats", None).unwrap();
    assert_eq!(status, 200, "{stats}");
    let stats: Value = serde_json::from_str(&stats).unwrap();
    assert_eq!(stats["adapters"], 2);
    assert!(stats["adapter_bytes"].as_u64().unwrap() > 0);

    // 70 tokens: two full blocks of 32 to find again
    let prompt: Vec<u32> = (0..70).map(|i| 97 + (i * 7) % 26).collect();
    let ask = |model: Option<&str>| {
        let mut body = json!({"prompt": prompt, "max_tokens": 8, "temperature": 0, "ignore_eos": true});
        if let Some(model) = model {
            body["model"] = json!(model);
        }
        let (status, answer) = post(&server, "/v1/completions", body);
        assert_eq!(status, 200, "{answer}");
        assert_eq!(answer["usage"]["completion_tokens"], 8);
        answer
    };
    let cached = |answer: &Value| answer["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap();
    // without `model` and with the model's name: the model as it is
    let base = ask(None);
    assert_eq!(base["model"], "base");
    assert_eq!(cached(&base), 0);
    let named = ask(Some("base"));
    assert_eq!(named["choices"][0]["text"], base["choices"][0]["text"], "{named}\n{base}");
    assert_eq!(cached(&named), 64);
    // an adapter's first request finds nothing of what the model or another adapter left; its
    // second finds its own, and answers the same
    for name in ["lora", "dora"] {
        let first = ask(Some(name));
        assert_eq!(first["model"], name);
        assert_eq!(cached(&first), 0, "{name}");
        let second = ask(Some(name));
        assert_eq!(cached(&second), 64, "{name}");
        assert_eq!(first["choices"][0]["text"], second["choices"][0]["text"], "{name}:\n{first}\n{second}");
    }
    assert_eq!(cached(&ask(None)), 64);

    // all three at once, streamed: each as alone
    let alone: Vec<Value> = [None, Some("lora"), Some("dora")].into_iter().map(ask).collect();
    std::thread::scope(|scope| {
        let threads: Vec<_> = [None, Some("lora"), Some("dora")]
            .into_iter()
            .map(|model| {
                let (server, prompt) = (&server, &prompt);
                scope.spawn(move || {
                    let mut body = json!({
                        "prompt": prompt, "max_tokens": 8, "temperature": 0, "ignore_eos": true, "stream": true,
                    });
                    if let Some(model) = model {
                        body["model"] = json!(model);
                    }
                    let chunks = events(server, "/v1/completions", body);
                    let data = &chunks[..chunks.len() - 1];
                    assert!(data.iter().all(|c| c["model"] == model.unwrap_or("base")), "{data:?}");
                    data.iter().map(|c| c["choices"][0]["text"].as_str().unwrap()).collect::<String>()
                })
            })
            .collect();
        for (thread, alone) in threads.into_iter().zip(&alone) {
            assert_eq!(thread.join().unwrap(), alone["choices"][0]["text"].as_str().unwrap(), "{alone}");
        }
    });

    // chat too
    let chat =
        json!({"model": "dora", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 4, "ignore_eos": true});
    let (status, answer) = post(&server, "/v1/chat/completions", chat);
    assert_eq!((status, &answer["model"]), (200, &json!("dora")), "{answer}");

    // the tokens of a prompt do not depend on the adapter
    let tokens = |model: &str| {
        let (status, answer) = post(&server, "/tokenize", json!({"model": model, "prompt": "hello there"}));
        assert_eq!(status, 200, "{answer}");
        answer["tokens"].clone()
    };
    assert_eq!(tokens("lora"), tokens("base"));

    // a model that is neither: 404, as vLLM answers it
    let (status, answer) = post(&server, "/v1/completions", json!({"model": "other", "prompt": "hello"}));
    assert_eq!(status, 404);
    assert_eq!(answer["error"]["type"], "NotFoundError");
    assert_eq!(answer["error"]["param"], "model");
    assert_eq!(answer["error"]["message"], "The model `other` does not exist.");
}

/// Before it loads, the server says what the weights will take, from the headers of the files;
/// with `--fit-weights on`, weights estimated over the memory budget are not loaded.
#[test]
fn weights_estimated_over_the_budget_are_not_loaded_when_asked() {
    let run = |extra: &[&str]| {
        let mut command = Command::new(env!("CARGO_BIN_EXE_mlx-rt-serve"));
        command.args(["--model", MODEL, "--tokenizer", TEXT, "--port", "0"]).args(extra);
        spawn(command.stdout(Stdio::piped()).stderr(Stdio::piped())).wait_with_output().unwrap()
    };
    let output = run(&["--memory-budget", "0.000001", "--fit-weights", "on"]);
    assert!(!output.status.success());
    let said = String::from_utf8_lossy(&output.stderr);
    assert!(said.contains("mlx-rt-serve: qwen3_5: weights of ") && said.contains("\n  model: "), "{said}");
    assert!(said.contains("over the memory budget") && said.ends_with("not loaded (--fit-weights on)\n"), "{said}");
    assert!(!said.contains(" on http://"), "{said}");
    let output = run(&["--fit-weights", "perhaps"]);
    assert!(String::from_utf8_lossy(&output.stderr).contains("--fit-weights is on or off"));

    // without it the model is loaded, and the server says that its weights are over the budget
    let server = start(&["--memory-budget", "0.000001"]);
    let (status, reply) = call(&server, "GET", "/v1/models", None).unwrap();
    assert_eq!(status, 200, "{reply}");
}

/// `--alone-step-tokens`: the fastest of 512 to 2048 by default, of which 512 is tried first, a
/// fixed size, none, and other sizes to choose from, each said in `/v1/stats`; and a range that
/// cannot be stops the start.
#[test]
fn the_lone_piece_is_the_fastest_by_default_and_said_in_the_stats() {
    let cases: [(&[&str], u64); 4] = [
        (&[], 512),
        (&["--alone-step-tokens", "1024"], 1024),
        (&["--alone-step-tokens", "0"], 0),
        (&["--alone-step-tokens", "256-1024"], 256),
    ];
    for (extra, piece) in cases {
        let server = start(extra);
        let stats = stats_when(&server, |_| true);
        assert_eq!(stats["lone_piece"], piece, "{extra:?}: {stats}");
    }
    for range in ["2048-512", "0-512"] {
        let mut command = Command::new(env!("CARGO_BIN_EXE_mlx-rt-serve"));
        command.args(["--model", MODEL, "--tokenizer", TEXT, "--port", "0", "--alone-step-tokens", range]);
        let output = spawn(command.stdout(Stdio::piped()).stderr(Stdio::piped())).wait_with_output().unwrap();
        assert!(!output.status.success());
        let said = String::from_utf8_lossy(&output.stderr);
        assert!(said.contains("--alone-step-tokens is <n>, or <min>-<max>"), "{range}: {said}");
    }
}

/// `--fit-prompt-tokens` and `--fit-memory` go together, and the piece of a prompt is chosen for
/// the memory only for an architecture whose steps were measured (Qwen4): the small Qwen3.5
/// model stops the start, said, rather than being served with pieces chosen from no figures.
#[test]
fn a_piece_fitted_to_the_memory_needs_both_flags_and_measured_steps() {
    let run = |extra: &[&str]| {
        let mut command = Command::new(env!("CARGO_BIN_EXE_mlx-rt-serve"));
        command.args(["--model", MODEL, "--tokenizer", TEXT, "--port", "0"]).args(extra);
        let output = spawn(command.stdout(Stdio::piped()).stderr(Stdio::piped())).wait_with_output().unwrap();
        assert!(!output.status.success());
        String::from_utf8_lossy(&output.stderr).into_owned()
    };
    for alone in [&["--fit-prompt-tokens", "1000"][..], &["--fit-memory", "4"]] {
        let said = run(alone);
        assert!(said.contains("--fit-prompt-tokens and --fit-memory go together"), "{said}");
    }
    let said = run(&["--fit-prompt-tokens", "0", "--fit-memory", "4"]);
    assert!(said.contains("--fit-prompt-tokens is a number of tokens above 0"), "{said}");
    let said = run(&["--fit-prompt-tokens", "1000", "--fit-memory", "0"]);
    assert!(said.contains("--fit-memory is a number of GiB above 0"), "{said}");
    let said = run(&["--fit-prompt-tokens", "1000", "--fit-memory", "4"]);
    assert!(said.contains("no steps of qwen3_5 models are measured"), "{said}");
    assert!(!said.contains(" on http://"), "{said}");
}

#[test]
fn an_adapter_that_does_not_fit_the_model_or_has_its_name_stops_the_start() {
    // one directory that is an adapter and one that is not there
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../crates/mlx-rt-models/tests/qwen35/reference/adapters/lora");
    let run = |extra: &[&str]| {
        let mut command = Command::new(env!("CARGO_BIN_EXE_mlx-rt-serve"));
        command.args(["--model", MODEL, "--tokenizer", TEXT, "--port", "0"]).args(extra);
        spawn(command.stdout(Stdio::piped()).stderr(Stdio::piped())).wait_with_output().unwrap()
    };
    let output = run(&["--lora-modules", &format!("here={dir}"), &format!("missing={dir}/none")]);
    assert!(!output.status.success());
    let said = String::from_utf8_lossy(&output.stderr);
    assert!(said.contains("adapter missing") && said.contains("adapters.safetensors"), "{said}");

    // an adapter by the name `--served-model-name` gives the model
    let output = run(&["--served-model-name", "here", "--lora-modules", &format!("here={dir}")]);
    assert!(!output.status.success());
    let said = String::from_utf8_lossy(&output.stderr);
    assert!(said.contains("which is the model's name"), "{said}");
}

/// `--keep-alive-ms`: the model reads a token at that pace while the server has no request (by
/// default, one a second), and the answers, their usage and what the prefix cache finds are those
/// of a server without.
#[test]
fn a_server_kept_warm_answers_as_one_that_is_not() {
    let prompt: String = (0..90).map(|i| char::from(b'a' + (i * 3 % 7) as u8)).collect();
    let asks = [
        json!({"prompt": prompt, "max_tokens": 24, "temperature": 0, "ignore_eos": true}),
        json!({"prompt": "hello", "max_tokens": 24, "temperature": 0.9, "seed": 5, "top_p": 0.9, "ignore_eos": true}),
    ];
    let answers = |extra: &[&str]| {
        let server = start(extra);
        let mut got = Vec::new();
        // each twice: the second time its prefix is found in the cache
        for ask in asks.iter().chain(&asks) {
            let (status, answer) = post(&server, "/v1/completions", ask.clone());
            assert_eq!(status, 200, "{extra:?}: {answer}");
            got.push((answer["choices"][0]["text"].clone(), answer["usage"].clone()));
            std::thread::sleep(Duration::from_millis(60));
        }
        let stats = stats_when(&server, |stats| stats["running"] == 0);
        (got, stats)
    };
    let (plain, stats) = answers(&["--keep-alive-ms", "off"]);
    assert_eq!(stats["idle_runs"], 0, "{stats}");
    let (warm, stats) = answers(&["--keep-alive-ms", "10"]);
    assert_eq!(warm, plain);
    assert!(stats["idle_runs"].as_u64() > Some(0), "{stats}");
    let (by_default, _) = answers(&[]);
    assert_eq!(by_default, plain);
}

/// `--keep-alive-for-s`: the reads stop that long after the last request, their cache is let go
/// of, and they start again after the next request.
#[test]
fn the_reads_while_idle_stop_after_their_window() {
    let server = start(&["--keep-alive-ms", "10", "--keep-alive-for-s", "1"]);
    // runs, and a cache of their own while they go on
    let stats =
        stats_when(&server, |stats| stats["idle_runs"].as_u64() > Some(0) && stats["idle_bytes"].as_u64() > Some(0));
    let bytes = stats["idle_bytes"].clone();
    // then none for half a second, and no cache
    let quiet = |server: &Server| {
        let start = Instant::now();
        let mut last = stats_when(server, |_| true);
        let mut since = Instant::now();
        while since.elapsed() < Duration::from_millis(500) {
            assert!(start.elapsed() < Duration::from_secs(10), "the reads go on: {last}");
            std::thread::sleep(Duration::from_millis(20));
            let now = stats_when(server, |_| true);
            if now["idle_runs"] != last["idle_runs"] {
                (last, since) = (now, Instant::now());
            }
        }
        assert_eq!(last["idle_bytes"], 0, "{last}");
        last["idle_runs"].as_u64().unwrap()
    };
    let first = quiet(&server);
    assert!(first <= 100, "{first} runs in a window of 100 periods");
    let ask = json!({"prompt": "hello", "max_tokens": 4, "temperature": 0});
    let (status, answer) = post(&server, "/v1/completions", ask);
    assert_eq!(status, 200, "{answer}");
    let stats = stats_when(&server, |stats| stats["idle_runs"].as_u64() > Some(first));
    assert_eq!(stats["idle_bytes"], bytes, "{stats}");
    let second = quiet(&server);
    assert!(second - first <= 100, "{} runs in the second window", second - first);
}

/// `--experts-limit` bounds the experts left in files, so it needs their directory; and a model
/// that has no experts is served as without the directory, which is not made.
#[test]
fn experts_in_files_need_a_directory_and_a_model_with_experts() {
    let run = |extra: &[&str]| {
        let mut command = Command::new(env!("CARGO_BIN_EXE_mlx-rt-serve"));
        command.args(["--model", MODEL, "--tokenizer", TEXT, "--port", "0"]).args(extra);
        spawn(command.stdout(Stdio::piped()).stderr(Stdio::piped())).wait_with_output().unwrap()
    };
    let output = run(&["--experts-limit", "4"]);
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("--experts-limit needs --experts-dir"));
    for limit in ["0", "none"] {
        let output = run(&["--experts-dir", "/nowhere", "--experts-limit", limit]);
        assert!(!output.status.success());
        let said = String::from_utf8_lossy(&output.stderr);
        assert!(said.contains("--experts-limit is a number of GiB above 0"), "{said}");
    }
    let dir = std::env::temp_dir().join(format!("mlx-rt-serve-no-experts-{}", std::process::id()));
    let server = start(&["--experts-dir", dir.to_str().unwrap(), "--experts-limit", "1"]);
    let (status, reply) = post(&server, "/v1/completions", json!({"prompt": [1, 2, 3], "max_tokens": 2}));
    assert_eq!(status, 200, "{reply}");
    assert!(!dir.exists());
}

const TOOLS_TEXT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../crates/mlx-rt-chat/tests/tiny-tools");

/// Status, head and body of a request with a body sent as it is, and other header lines.
fn raw(server: &Server, method: &str, path: &str, headers: &str, body: &str) -> (u16, String, String) {
    let mut stream = connect(server.port).unwrap();
    stream.set_read_timeout(Some(Duration::from_secs(60))).unwrap();
    write!(
        stream,
        "{method} {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n{headers}Content-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    let mut response = String::new();
    stream.read_to_string(&mut response).unwrap();
    let status = response.split_whitespace().nth(1).and_then(|s| s.parse().ok()).unwrap_or(0);
    let (head, body) = response.split_once("\r\n\r\n").unwrap_or((&response, ""));
    (status, head.to_string(), body.to_string())
}

/// Tools, earlier tool calls and their results reach the model through the chat template as
/// transformers renders it for mlx-lm's server: `crates/mlx-rt-chat/tests/tiny-tools/reference.json`,
/// written by `crates/mlx-rt-chat/tools/template_reference.py`. The tokenizer has a token per byte,
/// so the tokens are the text.
#[test]
fn the_chat_template_is_rendered_as_transformers_renders_it() {
    let server = start_model(MODEL, TOOLS_TEXT, &[]);
    let reference = std::fs::read_to_string(format!("{TOOLS_TEXT}/reference.json")).unwrap();
    let reference: Value = serde_json::from_str(&reference).unwrap();
    let cases = reference["cases"].as_array().unwrap();
    assert!(cases.len() >= 7);
    for case in cases {
        // the body as the file has it: the order of the keys is part of what is checked
        let (status, _, body) = raw(&server, "POST", "/tokenize", "", case["body"].as_str().unwrap());
        assert_eq!(status, 200, "{}: {body}", case["name"]);
        let answer: Value = serde_json::from_str(&body).unwrap();
        let bytes: Vec<u8> = answer["tokens"].as_array().unwrap().iter().map(|t| t.as_u64().unwrap() as u8).collect();
        assert_eq!(answer["count"], bytes.len());
        assert_eq!(String::from_utf8_lossy(&bytes), case["text"].as_str().unwrap(), "{}", case["name"]);
    }
    // a chat request reads the same prompt
    let body: Value = serde_json::from_str(cases[5]["body"].as_str().unwrap()).unwrap();
    assert!(body["messages"][2]["tool_calls"][0]["function"]["arguments"].is_string());
    let mut ask: Value = body.clone();
    ask["max_tokens"] = json!(3);
    ask["ignore_eos"] = json!(true);
    let (status, answer) = post(&server, "/v1/chat/completions", ask);
    assert_eq!(status, 200, "{answer}");
    assert_eq!(answer["usage"]["prompt_tokens"], cases[5]["text"].as_str().unwrap().len());

    // /tokenize of a plain prompt; arguments that are not JSON are refused
    let (status, plain) = post(&server, "/tokenize", json!({"prompt": "hello"}));
    assert_eq!(status, 200, "{plain}");
    assert_eq!(plain, json!({"count": 5, "tokens": [104, 101, 108, 108, 111]}));
    let call = json!({"function": {"name": "now", "arguments": "{not json"}});
    let bad = json!({"messages": [{"role": "user", "content": "hi"},
                                  {"role": "assistant", "content": null, "tool_calls": [call]}]});
    let (status, reply) = post(&server, "/v1/chat/completions", bad);
    assert_eq!(status, 400, "{reply}");
}

/// A request as SiliconBench's `benchmark.py` sends it: the fields of its payload, and what its
/// reading of the stream needs.
#[test]
fn a_benchmark_client_gets_what_it_reads() {
    let server = start(&["--max-sequences", "2"]);
    let ask = json!({
        "model": "/a/path/that/is/not/the/name",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 6, "temperature": 0.0, "stream": true,
        "stream_options": {"include_usage": true},
        "chat_template_kwargs": {"enable_thinking": false},
        "ignore_eos": true
    });
    let chunks = events(&server, "/v1/chat/completions", ask.clone());
    assert_eq!(chunks.last(), Some(&Value::Null));
    let data = &chunks[..chunks.len() - 1];
    // the usage on a chunk of its own, the last, with no choices; no other chunk has one
    let last = data.last().unwrap();
    assert_eq!(last["choices"], json!([]));
    assert_eq!(last["usage"]["prompt_tokens"], 20);
    assert_eq!(last["usage"]["completion_tokens"], 6);
    assert!(data[..data.len() - 1].iter().all(|chunk| chunk.get("usage").is_none()));
    let finish = &data[data.len() - 2];
    assert_eq!(finish["choices"][0]["finish_reason"], "length");
    assert!(data[..data.len() - 2].iter().all(|chunk| chunk["choices"][0]["finish_reason"].is_null()));
    // the role first, then a chunk for each token
    assert_eq!(data[0]["choices"][0]["delta"]["role"], "assistant");
    assert_eq!(data.len(), 1 + 6 + 1 + 1);

    // without the option the usage is on the chunk with the finish reason, as before
    let mut plain = ask.clone();
    plain.as_object_mut().unwrap().remove("stream_options");
    let chunks = events(&server, "/v1/chat/completions", plain);
    let finish = &chunks[chunks.len() - 2];
    assert_eq!(finish["choices"][0]["finish_reason"], "length");
    assert_eq!(finish["usage"]["completion_tokens"], 6);
    // completions too
    let streamed = json!({"prompt": "hello", "max_tokens": 4, "temperature": 0, "ignore_eos": true, "stream": true,
                          "stream_options": {"include_usage": true}});
    let chunks = events(&server, "/v1/completions", streamed);
    assert_eq!(chunks[chunks.len() - 2]["choices"], json!([]));
    assert_eq!(chunks[chunks.len() - 2]["usage"]["completion_tokens"], 4);

    // more requests at once than sequences: all are answered, none refused (16 over 2 slots)
    let server = std::sync::Arc::new(server);
    let clients: Vec<_> = (0..16)
        .map(|i| {
            let (server, mut ask) = (server.clone(), ask.clone());
            ask["messages"][0]["content"] = json!(format!("request {i}"));
            std::thread::spawn(move || events(&server, "/v1/chat/completions", ask))
        })
        .collect();
    for client in clients {
        let chunks = client.join().unwrap();
        assert_eq!(chunks[chunks.len() - 2]["usage"]["completion_tokens"], 6);
    }
}

#[test]
fn an_api_key_is_asked_for_when_one_is_set() {
    let server = start(&["--api-key", "secret", "--served-model-name", "by-another-name"]);
    let (status, head, body) = raw(&server, "GET", "/v1/models", "", "");
    assert_eq!(status, 401, "{body}");
    assert!(head.to_ascii_lowercase().contains("www-authenticate: bearer"), "{head}");
    let error: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(error["error"]["type"], "authentication_error");
    let ask = json!({"prompt": "hello", "max_tokens": 2, "temperature": 0, "ignore_eos": true}).to_string();
    let (status, _, _) = raw(&server, "POST", "/v1/completions", "", &ask);
    assert_eq!(status, 401);
    let (status, _, _) = raw(&server, "POST", "/v1/completions", "Authorization: Bearer wrong\r\n", &ask);
    assert_eq!(status, 401);
    let (status, _, _) = raw(&server, "POST", "/tokenize", "", &ask);
    assert_eq!(status, 401);
    // the health check needs none
    let (status, _, _) = raw(&server, "GET", "/health", "", "");
    assert_eq!(status, 200);
    // with the key: served, under the name given last
    let key = "authorization: Bearer secret\r\n";
    let (status, _, body) = raw(&server, "GET", "/v1/models", key, "");
    assert_eq!(status, 200, "{body}");
    let models: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(models["data"][0]["id"], "by-another-name");
    let (status, _, body) = raw(&server, "POST", "/v1/completions", key, &ask);
    assert_eq!(status, 200, "{body}");
    let answer: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(answer["model"], "by-another-name");

    // without the option no key is asked for, and one that is sent is not looked at
    let open = start(&[]);
    let (status, _, body) = raw(&open, "POST", "/v1/completions", "Authorization: Bearer anything\r\n", &ask);
    assert_eq!(status, 200, "{body}");
}

/// The lines the server wrote on its standard error after it listened that start with `start`,
/// once there are `count` of them (for up to 20 s: the test reads them on a thread of its own).
fn said(server: &Server, start: &str, count: usize) -> Vec<String> {
    let begun = Instant::now();
    loop {
        let all = server.said.lock().unwrap_or_else(PoisonError::into_inner).clone();
        let lines: Vec<String> = all.into_iter().filter(|line| line.starts_with(start)).collect();
        if lines.len() >= count {
            return lines;
        }
        assert!(begun.elapsed() < Duration::from_secs(20), "{lines:?}");
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// An answer the server fails with is said on its standard error in one line, with the error as
/// the batcher gave it and nothing of the prompt; a request refused for what it asks is not. The
/// failure: a prompt that can never fit, longer than the 256 blocks of 8 positions the pools start
/// with, in a memory budget of about a kilobyte, which the weights alone are over.
#[test]
fn a_failed_answer_is_said_on_standard_error() {
    let server = start(&["--memory-budget", "0.000001", "--block-size", "8", "--fit-steps", "off"]);
    // refused for what it asks: 400, and nothing said
    let (status, reply) = post(&server, "/v1/completions", json!({"prompt": "", "max_tokens": 3}));
    assert_eq!(status, 400, "{reply}");

    // 2100 tokens (a byte each)
    let prompt: String = (0..2100).map(|i| char::from(b'a' + (i * 11 % 26) as u8)).collect();
    let ask = json!({"prompt": prompt, "max_tokens": 2, "temperature": 0, "ignore_eos": true});
    let (status, answer) = post(&server, "/v1/completions", ask);
    assert_eq!(status, 500, "{answer}");
    let message = answer["error"]["message"].as_str().unwrap();
    assert!(message.contains("does not fit"), "{answer}");
    let lines = said(&server, "mlx-rt-serve: ", 1);
    assert_eq!(lines, [format!("mlx-rt-serve: /v1/completions 500 (tiny): {message}")]);

    // streamed: the failure comes after the status line and ends the stream with an error
    let chat = json!({"messages": [{"role": "user", "content": prompt}], "max_tokens": 2, "stream": true});
    let (status, text) = call(&server, "POST", "/v1/chat/completions", Some(&chat)).unwrap();
    assert_eq!(status, 200, "{text}");
    let error = text
        .split("\n\n")
        .filter_map(|event| serde_json::from_str::<Value>(event.strip_prefix("data: ")?).ok())
        .find_map(|event| event["error"]["message"].as_str().map(str::to_string))
        .unwrap_or_else(|| panic!("no error in {text}"));
    let lines = said(&server, "mlx-rt-serve: ", 2);
    assert_eq!(lines[1], format!("mlx-rt-serve: /v1/chat/completions stream (tiny): {error}"));
    assert_eq!(lines.len(), 2, "{lines:?}");
    assert!(lines.iter().all(|line| !line.contains(&prompt[..26])), "{lines:?}");
}

/// The line on standard error that says the server listens, and SIGTERM: status 0, soon, also
/// with a request running.
#[test]
fn says_when_it_listens_and_ends_on_sigterm() {
    extern "C" {
        fn kill(pid: i32, signal: i32) -> i32;
    }
    let mut child = spawn(
        Command::new(env!("CARGO_BIN_EXE_mlx-rt-serve"))
            .args(["--model", MODEL, "--tokenizer", TEXT, "--name", "tiny", "--host", "127.0.0.1", "--port", "0"])
            .stdout(Stdio::null())
            .stderr(Stdio::piped()),
    );
    let mut lines = BufReader::new(child.stderr.take().unwrap()).lines();
    let (said, port) = listens(&mut lines).expect("no line that says it listens");
    // the port the system picked
    assert!(port != 0 && said.starts_with(&format!("mlx-rt-serve: tiny on http://127.0.0.1:{port} (")), "{said}");
    // it listens by then: the first request is answered, with no waiting for the server
    let server = Server { child, port, said: Default::default() };
    let (status, body) = call(&server, "GET", "/v1/models", None).unwrap();
    assert_eq!(status, 200, "{body}");

    // a request that would run for long
    let long = json!({"prompt": "hello", "max_tokens": 1000000, "temperature": 0, "ignore_eos": true, "stream": true});
    let stream = send(&server, "POST", "/v1/completions", Some(&long)).unwrap();
    let mut reader = BufReader::new(stream);
    let mut line = String::new();
    while !line.starts_with("data: ") {
        line.clear();
        assert!(reader.read_line(&mut line).unwrap() > 0, "the stream ended");
    }
    let asked = Instant::now();
    // SAFETY: a signal to the process this test started
    assert_eq!(unsafe { kill(server.child.id() as i32, 15) }, 0);
    let mut server = server;
    let status = server.child.wait().unwrap();
    assert_eq!(status.code(), Some(0), "{status:?}");
    assert!(asked.elapsed() < Duration::from_secs(5), "stopping took {:?}", asked.elapsed());
    assert!(lines.any(|line| line.unwrap().contains("stopped by a signal")));
    // the port is free again
    let _shared = DESCRIPTORS.read().unwrap_or_else(PoisonError::into_inner);
    assert!(TcpListener::bind(("127.0.0.1", port)).is_ok());
}

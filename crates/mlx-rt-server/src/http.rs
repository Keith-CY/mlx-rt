//! HTTP/1.1 on [tiny_http](https://docs.rs/tiny_http), one thread per connection: the endpoints
//! of an [`Engine`], and a streamed answer written on the connection as server-sent events.
//!
//! `GET /health`, `GET /v1/models`, `POST /v1/completions`, `POST /v1/chat/completions` and
//! `POST /tokenize` (the token ids of a `prompt`, or of `messages` through the chat template as
//! a chat request would have them: `{"count", "tokens"}`). A product's own routes are asked
//! first ([`Routes`]).
//!
//! ```no_run
//! use std::sync::Arc;
//! use std::time::Duration;
//!
//! use mlx_rt_server::http::Server;
//! use mlx_rt_server::Engine;
//!
//! # fn engine() -> Engine { unimplemented!() }
//! # fn main() -> Result<(), mlx_rt_chat::Failure> {
//! let server = Server::bind(Arc::new(engine()), "127.0.0.1", 8080)?;
//! loop {
//!     server.poll(Duration::from_millis(50))?;
//! }
//! # }
//! ```
use std::io::{Read, Write};
use std::sync::Arc;
use std::time::Duration;

use mlx_rt::serve::Next;
use mlx_rt_chat::Failure;
use serde_json::{json, Value};
pub use tiny_http::{Header, Method, Request, Response};

use crate::engine::{error_body, Engine, Refusal, Shape};
use crate::request::{Kind, Prepared};

/// How long a streamed answer waits for a token before it writes a comment to its client, to
/// find out whether the client is still there.
pub const STREAM_PROBE: Duration = Duration::from_secs(1);

/// A body of JSON with its status.
pub fn json_response(status: u16, body: &Value) -> Response<std::io::Cursor<Vec<u8>>> {
    Response::from_data(body.to_string().into_bytes())
        .with_status_code(status)
        .with_header(Header::from_bytes("Content-Type", "application/json").unwrap())
}

/// Answers `request` with a body of JSON. A client that has gone away is not an error.
pub fn reply(request: Request, status: u16, body: &Value) {
    let _ = request.respond(json_response(status, body));
}

/// Routes of a product's own, beside the server's.
pub trait Routes: Send + Sync {
    /// Asked for every request that may be served ([`Policy::authorized`](crate::Policy::authorized)),
    /// before the server's own routes: answers the request and returns `None`, or returns it
    /// for the server to answer.
    fn route(&self, engine: &Engine, request: Request) -> Option<Request>;
}

/// The path of a request, without its query.
pub fn path(request: &Request) -> &str {
    request.url().split('?').next().unwrap_or("")
}

/// A listening socket and the engine whose endpoints it serves.
pub struct Server {
    listener: tiny_http::Server,
    engine: Arc<Engine>,
    routes: Option<Arc<dyn Routes>>,
}

impl Server {
    /// Listens on `host` and `port`; with port 0 the system picks a free one ([`Server::port`]).
    pub fn bind(engine: Arc<Engine>, host: &str, port: u16) -> Result<Server, Failure> {
        let listener = tiny_http::Server::http((host, port)).map_err(|e| format!("listening: {e}"))?;
        Ok(Server { listener, engine, routes: None })
    }

    pub fn with_routes(mut self, routes: impl Routes + 'static) -> Server {
        self.routes = Some(Arc::new(routes));
        self
    }

    /// The port listened on.
    pub fn port(&self) -> Option<u16> {
        self.listener.server_addr().to_ip().map(|address| address.port())
    }

    pub fn engine(&self) -> &Arc<Engine> {
        &self.engine
    }

    /// Waits up to `timeout` for a request and answers it on a thread of its own. Whether one
    /// came. Called in a loop; the time is how often the loop looks at whatever ends it.
    pub fn poll(&self, timeout: Duration) -> std::io::Result<bool> {
        let Some(request) = self.listener.recv_timeout(timeout)? else { return Ok(false) };
        let (engine, routes) = (self.engine.clone(), self.routes.clone());
        std::thread::spawn(move || handle(&engine, routes.as_deref(), request));
        Ok(true)
    }
}

/// Answers one request: the check of [`Policy::authorized`](crate::Policy::authorized), then
/// `routes`, then the server's own endpoints. For a caller with an accept loop of its own.
pub fn handle(engine: &Engine, routes: Option<&dyn Routes>, mut request: Request) {
    let url = path(&request).to_string();
    let authorized = {
        let mut given =
            request.headers().iter().filter(|header| header.field.equiv("Authorization")).map(|h| h.value.as_str());
        match given.next() {
            None => engine.policy().authorized(&url, None),
            Some(first) => {
                engine.policy().authorized(&url, Some(first))
                    || given.any(|value| engine.policy().authorized(&url, Some(value)))
            }
        }
    };
    if !authorized {
        let body = error_body("a valid API key is needed: Authorization: Bearer <key>", "authentication_error");
        let response = json_response(401, &body).with_header(Header::from_bytes("WWW-Authenticate", "Bearer").unwrap());
        let _ = request.respond(response);
        return;
    }
    if let Some(routes) = routes {
        request = match routes.route(engine, request) {
            Some(request) => request,
            None => return,
        };
    }
    let method = request.method().clone();
    match (method, url.as_str()) {
        (Method::Get, "/health") => {
            let mut body = json!({"status": "ok"});
            engine.policy().extend(Shape::Health, &mut body);
            reply(request, 200, &body)
        }
        (Method::Get, "/v1/models") => reply(request, 200, &engine.models()),
        (Method::Post, "/v1/completions") | (Method::Post, "/v1/chat/completions") | (Method::Post, "/tokenize") => {
            let mut text = String::new();
            let read = match engine.limits().max_body_bytes {
                Some(most) => Read::take(request.as_reader(), most as u64 + 1).read_to_string(&mut text),
                None => request.as_reader().read_to_string(&mut text),
            };
            if let Err(e) = read {
                return reply(request, 400, &error_body(&format!("reading the body: {e}"), "invalid_request_error"));
            }
            if let Some(most) = engine.limits().max_body_bytes.filter(|&most| text.len() > most) {
                let message = format!("the body is longer than {most} bytes");
                return reply(request, 413, &error_body(&message, "invalid_request_error"));
            }
            let body: Value = match serde_json::from_str(&text) {
                Ok(v) => v,
                Err(e) => {
                    return reply(
                        request,
                        400,
                        &error_body(&format!("the body is not JSON: {e}"), "invalid_request_error"),
                    )
                }
            };
            // the model or adapter a generation names (404 for neither); the tokens of a prompt
            // do not depend on it
            let (model, adapter) = match url.as_str() {
                "/tokenize" => (engine.name().to_string(), None),
                _ => match engine.chosen(&body) {
                    Ok(chosen) => chosen,
                    Err(refusal) => return reply(request, refusal.status, &refusal.body),
                },
            };
            // the prompt of a chat request, when it has `messages`; of a completion otherwise
            let chat = match url.as_str() {
                "/tokenize" => body.get("messages").is_some(),
                _ => url.ends_with("chat/completions"),
            };
            let kind = if chat { Kind::Chat } else { Kind::Completion };
            match engine.read(&body, &text, kind) {
                Ok(prepared) if url == "/tokenize" => {
                    reply(request, 200, &json!({"count": prepared.prompt.len(), "tokens": prepared.prompt}))
                }
                Ok(mut prepared) => {
                    prepared.model = model;
                    prepared.adapter = adapter;
                    match engine.policy().review(&mut prepared, &body) {
                        Ok(()) => generate(engine, request, prepared),
                        Err(refusal) => reply(request, refusal.status, &refusal.body),
                    }
                }
                Err(e) => reply(request, 400, &error_body(&e.to_string(), "invalid_request_error")),
            }
        }
        _ => reply(request, 404, &error_body("not found", "not_found_error")),
    }
}

/// Server-sent events written on a connection in chunks (chunked transfer encoding), one per
/// event, flushed at once. A write that fails says that the client went away.
pub struct Sse {
    writer: Box<dyn Write + Send + 'static>,
}

impl Sse {
    /// Takes the connection of `request` and writes the head of the response. `None` when the
    /// client is gone already.
    pub fn open(request: Request) -> Option<Sse> {
        let mut writer = request.into_writer();
        let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
        if writer.write_all(head.as_bytes()).is_err() || writer.flush().is_err() {
            return None;
        }
        Some(Sse { writer })
    }

    /// One chunk of the transfer encoding; an empty one is the last.
    pub fn chunk(&mut self, data: &[u8]) -> bool {
        let framed = [format!("{:x}\r\n", data.len()).as_bytes(), data, b"\r\n"].concat();
        self.writer.write_all(&framed).and_then(|_| self.writer.flush()).is_ok()
    }

    /// An event whose data is `value`.
    pub fn send(&mut self, value: &Value) -> bool {
        self.chunk(format!("data: {value}\n\n").as_bytes())
    }

    /// A comment, which a client of server-sent events skips: whether the client is still there.
    pub fn probe(&mut self) -> bool {
        self.chunk(b": waiting\n\n")
    }

    /// `data: [DONE]` and the last chunk.
    pub fn done(mut self) {
        if self.chunk(b"data: [DONE]\n\n") {
            self.chunk(b"");
        }
    }

    /// The last chunk, without `data: [DONE]`: the end of a stream that failed.
    pub fn close(mut self) {
        self.chunk(b"");
    }
}

/// Submits `prepared` and answers `request` with its generation: one body, or with
/// [`Prepared::stream`] server-sent events ended by `data: [DONE]`. A client of a streamed answer
/// that goes away ends its request, also while its prompt is still being read: after every
/// [`STREAM_PROBE`] without a token the stream is sent a comment line, which fails once the
/// client is gone. An answer that is not streamed is computed to its end.
pub fn generate(engine: &Engine, request: Request, prepared: Prepared) {
    let endpoint = prepared.kind.endpoint();
    let model = prepared.model.clone();
    let stream = prepared.stream;
    let failed = |status: &str, message: &str| engine.policy().failed(endpoint, status, &model, message);
    let (mut generation, mut answer) = match engine.submit(prepared) {
        Ok(submitted) => submitted,
        Err(Refusal { status, body }) => {
            let message = body.pointer("/error/message").and_then(Value::as_str).unwrap_or("");
            failed(&status.to_string(), message);
            return reply(request, status, &body);
        }
    };
    let text = engine.text();
    // an error of the batcher is answered as the policy says, or 500
    let broken = |error: &mlx_rt::Error| {
        engine.policy().error(error).unwrap_or_else(|| Refusal::server(500, &error.to_string()))
    };
    if !stream {
        let mut failure = None;
        let mut probe_ids: Vec<u32> = Vec::new();
        for token in generation.by_ref() {
            let pushed = match token {
                Ok(token) => {
                    probe_ids.push(token);
                    answer.push(text, token).map_err(|e| Refusal::server(500, &e.to_string()))
                }
                Err(e) => Err(broken(&e)),
            };
            match pushed {
                Ok(_) if answer.done() => break,
                Ok(_) => {}
                Err(refusal) => {
                    failure = Some(refusal);
                    break;
                }
            }
        }
        if let Some(Refusal { status, body }) = failure {
            failed(&status.to_string(), body.pointer("/error/message").and_then(Value::as_str).unwrap_or(""));
            return reply(request, status, &body);
        }
        let cached = generation.cached().unwrap_or(0);
        let mut body = answer.finish(text, generation.finish(), cached).pop().unwrap_or(Value::Null);
        if body.is_object() {
            body["probe_token_ids"] = json!(probe_ids);
        }
        return reply(request, 200, &body);
    }

    let Some(mut events) = Sse::open(request) else { return };
    if let Some(opening) = answer.opening() {
        if !events.send(&opening) {
            return;
        }
    }
    let mut failure = None;
    loop {
        let token = match generation.next_within(STREAM_PROBE) {
            Ok(Next::Token(token)) => token,
            Ok(Next::Ended) => break,
            Ok(Next::Pending) => {
                // no token for a while (a long prompt is being read)
                if !events.probe() {
                    return; // the generation is dropped: the batcher cancels it
                }
                continue;
            }
            Err(e) => {
                failure = Some(broken(&e));
                break;
            }
        };
        match answer.push(text, token) {
            Ok(Some(chunk)) => {
                if !events.send(&chunk) {
                    return; // the generation is dropped: the batcher cancels it
                }
            }
            Ok(None) => {}
            Err(e) => {
                failure = Some(Refusal::server(500, &e.to_string()));
                break;
            }
        }
        if answer.done() {
            break;
        }
    }
    if let Some(Refusal { body, .. }) = failure {
        failed("stream", body.pointer("/error/message").and_then(Value::as_str).unwrap_or(""));
        if events.send(&body) {
            events.close();
        }
        return;
    }
    let cached = generation.cached().unwrap_or(0);
    for chunk in answer.finish(text, generation.finish(), cached) {
        if !events.send(&chunk) {
            return;
        }
    }
    events.done();
}

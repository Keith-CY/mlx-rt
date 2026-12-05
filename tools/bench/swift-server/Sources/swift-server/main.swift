// A minimal OpenAI-compatible server over mlx-swift-lm, for tools/bench: what an engine author
// starting from the Swift library of the MLX project would have. GET /v1/models and POST
// /v1/completions (streamed or not, with usage); a prompt is a string. A checkpoint with a vision
// tower (`vision_config` in its config.json) is loaded with MLXVLM, and POST /v1/chat/completions
// takes its messages, with `image_url` parts as data: URLs and `chat_template_kwargs`, through the
// library's own processor. mlx-swift-lm has no batched generation, so requests are generated one
// at a time, in the order they arrive; the others wait.
//
//   swift-server --model <directory> [--port 8080]
import CoreImage
import Darwin
import Foundation
import HuggingFace
import MLX
import MLXHuggingFace
import MLXLLM
import MLXLMCommon
import MLXVLM
import Tokenizers

var modelPath = ""
var port: UInt16 = 8080
var arguments = CommandLine.arguments.dropFirst().makeIterator()
while let flag = arguments.next() {
    switch flag {
    case "--model": modelPath = arguments.next() ?? ""
    case "--port": port = UInt16(arguments.next() ?? "") ?? 8080
    default:
        FileHandle.standardError.write("unknown argument \(flag)\n".data(using: .utf8)!)
        exit(2)
    }
}
guard !modelPath.isEmpty else {
    FileHandle.standardError.write("--model <directory> is needed\n".data(using: .utf8)!)
    exit(2)
}

let directory = URL(fileURLWithPath: modelPath)
let configuration = (try? JSONSerialization.jsonObject(
    with: Data(contentsOf: directory.appendingPathComponent("config.json")))) as? [String: Any]
let vision = configuration?["vision_config"] != nil
let container =
    vision
    ? try await VLMModelFactory.shared.loadContainer(from: directory, using: #huggingFaceTokenizerLoader())
    : try await LLMModelFactory.shared.loadContainer(from: directory, using: #huggingFaceTokenizerLoader())
let modelName = directory.lastPathComponent
let created = Int(Date().timeIntervalSince1970)
// one generation at a time
let generating = DispatchSemaphore(value: 1)

func write(_ fd: Int32, _ text: String) -> Bool {
    let data = Array(text.utf8)
    let total = data.count
    var offset = 0
    while offset < total {
        let start = offset
        let n = data.withUnsafeBytes { Darwin.write(fd, $0.baseAddress! + start, total - start) }
        if n <= 0 { return false }
        offset += n
    }
    return true
}

func json(_ value: Any) -> String {
    let data = try! JSONSerialization.data(withJSONObject: value, options: [])
    return String(data: data, encoding: .utf8)!
}

func respond(_ fd: Int32, _ status: Int, _ body: Any) {
    let text = json(body)
    _ = write(
        fd,
        "HTTP/1.1 \(status) \(status == 200 ? "OK" : "Error")\r\nContent-Type: application/json\r\nContent-Length: \(text.utf8.count)\r\nConnection: close\r\n\r\n\(text)"
    )
}

/// The request line, the headers and the body of one HTTP request.
func readRequest(_ fd: Int32) -> (String, String, Data)? {
    var buffer = Data()
    var chunk = [UInt8](repeating: 0, count: 65536)
    var headerEnd: Range<Data.Index>?
    while headerEnd == nil {
        let n = read(fd, &chunk, chunk.count)
        if n <= 0 { return nil }
        buffer.append(contentsOf: chunk[0..<n])
        headerEnd = buffer.range(of: Data("\r\n\r\n".utf8))
    }
    let head = String(data: buffer[..<headerEnd!.lowerBound], encoding: .utf8) ?? ""
    let lines = head.components(separatedBy: "\r\n")
    let parts = (lines.first ?? "").split(separator: " ")
    guard parts.count >= 2 else { return nil }
    var length = 0
    for line in lines.dropFirst() {
        let pair = line.split(separator: ":", maxSplits: 1)
        if pair.count == 2, pair[0].lowercased() == "content-length" {
            length = Int(pair[1].trimmingCharacters(in: .whitespaces)) ?? 0
        }
    }
    var body = Data(buffer[headerEnd!.upperBound...])
    while body.count < length {
        let n = read(fd, &chunk, chunk.count)
        if n <= 0 { return nil }
        body.append(contentsOf: chunk[0..<n])
    }
    return (String(parts[0]), String(parts[1]), body)
}

/// The image of a data: URL.
func image(_ url: String) -> UserInput.Image? {
    guard url.hasPrefix("data:"), let comma = url.firstIndex(of: ","),
        let data = Data(base64Encoded: String(url[url.index(after: comma)...])),
        let picture = CIImage(data: data)
    else { return nil }
    return .ciImage(picture)
}

/// A chat request's messages as the library takes them: the text parts of each message joined,
/// its images beside them.
func chatInput(_ request: [String: Any]) -> UserInput? {
    guard let messages = request["messages"] as? [[String: Any]] else { return nil }
    var chat = [Chat.Message]()
    for message in messages {
        var text = message["content"] as? String ?? ""
        var images = [UserInput.Image]()
        for part in message["content"] as? [[String: Any]] ?? [] {
            switch part["type"] as? String {
            case "text": text += part["text"] as? String ?? ""
            case "image_url":
                guard let entry = part["image_url"] as? [String: Any], let url = entry["url"] as? String,
                    let picture = image(url)
                else { return nil }
                images.append(picture)
            default: return nil
            }
        }
        switch message["role"] as? String {
        case "system": chat.append(.system(text))
        case "assistant": chat.append(.assistant(text))
        default: chat.append(.user(text, images: images))
        }
    }
    var context = [String: any Sendable]()
    for (key, value) in request["chat_template_kwargs"] as? [String: Any] ?? [:] {
        if let flag = value as? Bool { context[key] = flag } else if let text = value as? String { context[key] = text }
    }
    return UserInput(chat: chat, additionalContext: context.isEmpty ? nil : context)
}

func complete(_ fd: Int32, _ request: [String: Any], chat: Bool) async {
    let prompt = request["prompt"] as? String
    let userInput = chat ? chatInput(request) : nil
    guard chat ? userInput != nil : prompt != nil else {
        let message = chat ? "`messages` with text and data: URL images" : "`prompt` is a string"
        respond(fd, 400, ["error": ["message": message]])
        return
    }
    let stream = request["stream"] as? Bool ?? false
    let maxTokens = request["max_tokens"] as? Int ?? 256
    let temperature = (request["temperature"] as? NSNumber)?.floatValue ?? 1.0
    let id = "\(chat ? "chatcmpl" : "cmpl")-\(UUID().uuidString)"
    let object = chat ? (stream ? "chat.completion.chunk" : "chat.completion") : "text_completion"
    func choice(_ text: String, _ finish: Any) -> [String: Any] {
        switch (chat, stream) {
        case (true, true): return ["index": 0, "delta": ["role": "assistant", "content": text], "finish_reason": finish]
        case (true, false):
            return ["index": 0, "message": ["role": "assistant", "content": text], "finish_reason": finish]
        default: return ["index": 0, "text": text, "finish_reason": finish]
        }
    }
    do {
        let input: LMInput
        var promptTokens: Int
        if let userInput {
            input = try await container.prepare(input: userInput)
            promptTokens = input.text.tokens.size
        } else {
            let tokens = await container.encode(prompt!)
            input = LMInput(tokens: MLXArray(tokens.map { Int32($0) }))
            promptTokens = tokens.count
        }
        let parameters = GenerateParameters(maxTokens: maxTokens, temperature: temperature)
        var text = ""
        var completionTokens = 0
        if stream {
            guard write(fd, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n") else { return }
        }
        let generation = try await container.generate(input: input, parameters: parameters)
        for await event in generation {
            switch event {
            case .chunk(let piece):
                if stream {
                    let chunk: [String: Any] = [
                        "id": id, "object": object, "created": created, "model": modelName,
                        "choices": [choice(piece, NSNull())],
                    ]
                    if !write(fd, "data: \(json(chunk))\n\n") { return }
                } else {
                    text += piece
                }
            case .info(let info):
                promptTokens = info.promptTokenCount
                completionTokens = info.generationTokenCount
            default:
                break
            }
        }
        let finish = completionTokens >= maxTokens ? "length" : "stop"
        let usage: [String: Any] = [
            "prompt_tokens": promptTokens, "completion_tokens": completionTokens,
            "total_tokens": promptTokens + completionTokens,
        ]
        let last: [String: Any] = [
            "id": id, "object": object, "created": created, "model": modelName,
            "choices": [choice(stream ? "" : text, finish)],
            "usage": usage,
        ]
        if stream {
            _ = write(fd, "data: \(json(last))\n\n") && write(fd, "data: [DONE]\n\n")
        } else {
            respond(fd, 200, last)
        }
    } catch {
        respond(fd, 500, ["error": ["message": "\(error)"]])
    }
}

func serve(_ fd: Int32) {
    defer { close(fd) }
    guard let (method, path, body) = readRequest(fd) else { return }
    switch (method, path.split(separator: "?").first.map(String.init) ?? path) {
    case ("GET", "/v1/models"):
        respond(fd, 200, ["object": "list", "data": [["id": modelName, "object": "model", "created": created]]])
    case ("POST", "/v1/completions"), ("POST", "/v1/chat/completions"):
        let chat = path.hasPrefix("/v1/chat/")
        guard let request = (try? JSONSerialization.jsonObject(with: body)) as? [String: Any] else {
            respond(fd, 400, ["error": ["message": "the body is not JSON"]])
            return
        }
        generating.wait()
        let done = DispatchSemaphore(value: 0)
        Task.detached {
            await complete(fd, request, chat: chat)
            done.signal()
        }
        done.wait()
        generating.signal()
    default:
        respond(fd, 404, ["error": ["message": "not found"]])
    }
}

signal(SIGPIPE, SIG_IGN)
let listener = socket(AF_INET, SOCK_STREAM, 0)
var yes: Int32 = 1
setsockopt(listener, SOL_SOCKET, SO_REUSEADDR, &yes, socklen_t(MemoryLayout<Int32>.size))
var address = sockaddr_in()
address.sin_family = sa_family_t(AF_INET)
address.sin_port = port.bigEndian
address.sin_addr.s_addr = inet_addr("127.0.0.1")
let bound = withUnsafePointer(to: &address) {
    $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { bind(listener, $0, socklen_t(MemoryLayout<sockaddr_in>.size)) }
}
guard bound == 0, listen(listener, 64) == 0 else {
    FileHandle.standardError.write("cannot listen on port \(port)\n".data(using: .utf8)!)
    exit(1)
}
FileHandle.standardError.write("swift-server: \(modelName) on http://127.0.0.1:\(port)\n".data(using: .utf8)!)
while true {
    let client = accept(listener, nil, nil)
    if client < 0 { continue }
    Thread.detachNewThread { serve(client) }
}

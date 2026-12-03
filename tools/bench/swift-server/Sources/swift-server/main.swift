// A minimal OpenAI-compatible server over mlx-swift-lm, for tools/bench: what an engine author
// starting from the Swift library of the MLX project would have. GET /v1/models and POST
// /v1/completions (streamed or not, with usage); a prompt is a string. mlx-swift-lm has no batched
// generation, so requests are generated one at a time, in the order they arrive; the others wait.
//
//   swift-server --model <directory> [--port 8080]
import Darwin
import Foundation
import HuggingFace
import MLX
import MLXHuggingFace
import MLXLLM
import MLXLMCommon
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
let container = try await LLMModelFactory.shared.loadContainer(
    from: directory, using: #huggingFaceTokenizerLoader())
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

func complete(_ fd: Int32, _ request: [String: Any]) async {
    guard let prompt = request["prompt"] as? String else {
        respond(fd, 400, ["error": ["message": "`prompt` is a string"]])
        return
    }
    let stream = request["stream"] as? Bool ?? false
    let maxTokens = request["max_tokens"] as? Int ?? 256
    let temperature = (request["temperature"] as? NSNumber)?.floatValue ?? 1.0
    let id = "cmpl-\(UUID().uuidString)"
    do {
        let tokens = await container.encode(prompt)
        let input = LMInput(tokens: MLXArray(tokens.map { Int32($0) }))
        let parameters = GenerateParameters(maxTokens: maxTokens, temperature: temperature)
        var text = ""
        var promptTokens = tokens.count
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
                        "id": id, "object": "text_completion", "created": created, "model": modelName,
                        "choices": [["index": 0, "text": piece, "finish_reason": NSNull()]],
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
            "id": id, "object": "text_completion", "created": created, "model": modelName,
            "choices": [["index": 0, "text": stream ? "" : text, "finish_reason": finish]],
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
    case ("POST", "/v1/completions"):
        guard let request = (try? JSONSerialization.jsonObject(with: body)) as? [String: Any] else {
            respond(fd, 400, ["error": ["message": "the body is not JSON"]])
            return
        }
        generating.wait()
        let done = DispatchSemaphore(value: 0)
        Task.detached {
            await complete(fd, request)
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

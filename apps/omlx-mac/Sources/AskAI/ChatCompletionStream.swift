// Streaming client for the server's OpenAI-compatible
// `/v1/chat/completions`. `/v1` does not accept the admin session cookie,
// so every request carries the main API key as a Bearer token.

import Foundation

/// A non-image file sent to `/v1/chat/completions` as an OpenAI `type: "file"` part.
struct ChatFileAttachment: Codable, Equatable, Sendable {
    let filename: String
    let mimeType: String
    /// Raw base64-encoded file bytes.
    let fileData: String
}

struct ChatMessage: Codable, Equatable, Sendable {
    enum Role: String, Codable, Sendable { case system, user, assistant, tool }
    let role: Role
    let content: String
    /// `data:` image URLs, sent as image parts before the text.
    var imageURLs: [String] = []
    /// Non-image attachments sent as OpenAI `type: "file"` parts.
    var files: [ChatFileAttachment] = []
    /// Calls made by an assistant message, whose content may be empty.
    var toolCalls: [ChatToolCall] = []
    /// The call a tool message answers.
    var toolCallID: String?
}

/// A function call the model asked for, with its arguments as JSON text.
struct ChatToolCall: Codable, Equatable, Sendable {
    var id: String
    var name: String
    var arguments: String
}

/// Arbitrary JSON value for tool parameter schemas and MCP payloads.
enum JSONValue: Codable, Equatable, Sendable {
    case null
    case bool(Bool)
    case int(Int)
    case double(Double)
    case string(String)
    case array([JSONValue])
    case object([String: JSONValue])

    init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        if container.decodeNil() {
            self = .null
        } else if let bool = try? container.decode(Bool.self) {
            self = .bool(bool)
        } else if let int = try? container.decode(Int.self) {
            self = .int(int)
        } else if let double = try? container.decode(Double.self) {
            self = .double(double)
        } else if let string = try? container.decode(String.self) {
            self = .string(string)
        } else if let array = try? container.decode([JSONValue].self) {
            self = .array(array)
        } else if let object = try? container.decode([String: JSONValue].self) {
            self = .object(object)
        } else {
            throw DecodingError.dataCorruptedError(
                in: container,
                debugDescription: "Unsupported JSON value"
            )
        }
    }

    func encode(to encoder: Encoder) throws {
        var container = encoder.singleValueContainer()
        switch self {
        case .null:
            try container.encodeNil()
        case .bool(let value):
            try container.encode(value)
        case .int(let value):
            try container.encode(value)
        case .double(let value):
            try container.encode(value)
        case .string(let value):
            try container.encode(value)
        case .array(let value):
            try container.encode(value)
        case .object(let value):
            try container.encode(value)
        }
    }

    /// Foundation representation for JSONSerialization (e.g. Realtime `session.update`).
    var foundationObject: Any {
        switch self {
        case .null: NSNull()
        case .bool(let value): value
        case .int(let value): value
        case .double(let value): value
        case .string(let value): value
        case .array(let value): value.map(\.foundationObject)
        case .object(let value): value.mapValues(\.foundationObject)
        }
    }
}

/// A function the model may call, with an arbitrary JSON Schema parameter object.
struct ChatTool: Equatable, Sendable {
    struct Argument: Equatable, Sendable {
        let name: String
        let description: String
    }

    let name: String
    let description: String
    /// JSON Schema object for the function's parameters.
    var parameters: [String: JSONValue]

    /// Convenience initializer for built-in tools whose arguments are all required strings.
    init(name: String, description: String, arguments: [Argument] = []) {
        self.name = name
        self.description = description
        let properties: [String: JSONValue] = Dictionary(uniqueKeysWithValues: arguments.map {
            ($0.name, .object([
                "type": .string("string"),
                "description": .string($0.description),
            ]))
        })
        self.parameters = [
            "type": .string("object"),
            "properties": .object(properties),
            "required": .array(arguments.map { .string($0.name) }),
        ]
    }

    /// Initializer for tools with an arbitrary JSON Schema parameter object (e.g. MCP tools).
    init(name: String, description: String, parameters: [String: JSONValue]) {
        self.name = name
        self.description = description
        self.parameters = parameters.isEmpty
            ? ["type": .string("object"), "properties": .object([:])]
            : parameters
    }
}

/// One streamed piece of a tool call. The first piece of a call carries its
/// id and name; later pieces with the same index add to its arguments.
struct ChatToolCallDelta: Equatable, Sendable {
    let index: Int
    var id: String?
    var name: String?
    var arguments: String?
}

enum ChatStreamEvent: Equatable, Sendable {
    case content(String)
    case reasoning(String)
    case toolCall(ChatToolCallDelta)
}

/// Streams one chat completion; tests script the replies through it.
protocol ChatStreaming: Sendable {
    func stream(_ body: ChatCompletionBody) -> AsyncThrowingStream<ChatStreamEvent, Error>
}

enum ChatStreamError: LocalizedError, Equatable {
    case server(String)
    case http(status: Int, message: String?)
    case invalidResponse

    var errorDescription: String? {
        switch self {
        case .server(let message):
            return message
        case .http(let status, let message):
            return message ?? HTTPURLResponse.localizedString(forStatusCode: status)
        case .invalidResponse:
            return String(localized: "askai.error.invalid_response",
                          defaultValue: "The server sent a response Ask AI could not read.",
                          comment: "Error when the chat stream response is not HTTP")
        }
    }
}

/// OpenAI-compatible `response_format` payload for `/v1/chat/completions`.
enum ChatResponseFormat: Encodable, Equatable, Sendable {
    case jsonObject
    case jsonSchema(name: String, schema: [String: JSONValue], strict: Bool)

    private enum CodingKeys: String, CodingKey {
        case type
        case jsonSchema
    }

    private struct JSONSchemaPayload: Encodable {
        let name: String
        let schema: [String: JSONValue]
        let strict: Bool
    }

    func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        switch self {
        case .jsonObject:
            try container.encode("json_object", forKey: .type)
        case let .jsonSchema(name, schema, strict):
            try container.encode("json_schema", forKey: .type)
            try container.encode(
                JSONSchemaPayload(name: name, schema: schema, strict: strict),
                forKey: .jsonSchema
            )
        }
    }
}

struct ChatCompletionBody: Encodable {
    /// Plain string content, or OpenAI content parts when images or files are attached.
    struct Message: Encodable {
        let role: String
        let content: String
        let imageURLs: [String]
        var files: [ChatFileAttachment] = []
        var toolCalls: [ChatToolCall] = []
        var toolCallID: String?

        private enum CodingKeys: String, CodingKey { case role, content, toolCalls, toolCallId }

        private struct Call: Encodable {
            struct Function: Encodable {
                let name: String
                let arguments: String
            }
            let id: String
            let type = "function"
            let function: Function
        }

        private struct Part: Encodable {
            struct ImageURL: Encodable { let url: String }
            struct File: Encodable {
                let filename: String
                let mimeType: String
                let fileData: String
            }
            let type: String
            var text: String?
            var imageUrl: ImageURL?
            var file: File?
        }

        func encode(to encoder: Encoder) throws {
            var container = encoder.container(keyedBy: CodingKeys.self)
            try container.encode(role, forKey: .role)
            if !toolCalls.isEmpty {
                try container.encode(toolCalls.map {
                    Call(id: $0.id, function: .init(name: $0.name, arguments: $0.arguments))
                }, forKey: .toolCalls)
            }
            try container.encodeIfPresent(toolCallID, forKey: .toolCallId)
            guard !imageURLs.isEmpty || !files.isEmpty else {
                try container.encode(content, forKey: .content)
                return
            }
            var parts = imageURLs.map { Part(type: "image_url", imageUrl: .init(url: $0)) }
            parts += files.map {
                Part(type: "file", file: .init(filename: $0.filename, mimeType: $0.mimeType, fileData: $0.fileData))
            }
            if !content.isEmpty {
                parts.append(Part(type: "text", text: content))
            }
            try container.encode(parts, forKey: .content)
        }
    }

    struct TemplateKwargs: Encodable {
        let enableThinking: Bool
    }

    /// OpenAI function tool with an arbitrary JSON Schema parameter object.
    struct Tool: Encodable {
        struct Function: Encodable {
            let name: String
            let description: String
            let parameters: [String: JSONValue]
        }
        let type = "function"
        let function: Function

        init(_ tool: ChatTool) {
            function = Function(
                name: tool.name,
                description: tool.description,
                parameters: tool.parameters
            )
        }
    }

    let model: String
    let messages: [Message]
    let stream = true
    let chatTemplateKwargs: TemplateKwargs?
    let gpuPowerLimitW: Int?
    let tools: [Tool]?
    let temperature: Double?
    let topP: Double?
    let maxTokens: Int?
    let responseFormat: ChatResponseFormat?

    /// Thinking off sends `enable_thinking: false`. Thinking on sends nothing,
    /// so the model's own setting applies. The server ignores the value for
    /// models whose template forces it.
    init(
        model: String,
        messages: [ChatMessage],
        allowThinking: Bool,
        gpuPowerLimitW: Int? = nil,
        tools: [ChatTool] = [],
        temperature: Double? = nil,
        topP: Double? = nil,
        maxTokens: Int? = nil,
        responseFormat: ChatResponseFormat? = nil
    ) {
        self.model = model
        self.messages = messages.map {
            Message(role: $0.role.rawValue, content: $0.content, imageURLs: $0.imageURLs,
                    files: $0.files, toolCalls: $0.toolCalls, toolCallID: $0.toolCallID)
        }
        self.chatTemplateKwargs = allowThinking ? nil : TemplateKwargs(enableThinking: false)
        self.gpuPowerLimitW = gpuPowerLimitW
        self.tools = tools.isEmpty ? nil : tools.map(Tool.init)
        self.temperature = AskAISampling.clampedTemperature(temperature)
        self.topP = AskAISampling.clampedTopP(topP)
        self.maxTokens = AskAISampling.clampedMaxTokens(maxTokens)
        self.responseFormat = responseFormat
    }

    func encoded() throws -> Data {
        let encoder = JSONEncoder()
        encoder.keyEncodingStrategy = .convertToSnakeCase
        return try encoder.encode(self)
    }
}

/// One SSE line of the chat stream.
enum ChatStreamLine: Equatable {
    case ignore
    case delta(content: String, reasoning: String)
    case toolCalls([ChatToolCallDelta])
    case done

    private struct Chunk: Decodable {
        struct Choice: Decodable {
            struct Delta: Decodable {
                struct ToolCall: Decodable {
                    struct Function: Decodable {
                        let name: String?
                        let arguments: String?
                    }
                    let index: Int?
                    let id: String?
                    let function: Function?
                }
                let content: String?
                let reasoningContent: String?
                let toolCalls: [ToolCall]?
            }
            let delta: Delta?
        }
        struct ErrorBody: Decodable {
            let message: String?
        }
        let choices: [Choice]?
        let error: ErrorBody?
    }

    static func parse(_ rawLine: String) throws -> ChatStreamLine {
        let line = rawLine.hasSuffix("\r") ? String(rawLine.dropLast()) : rawLine
        guard line.hasPrefix("data:") else { return .ignore }
        let payload = line.dropFirst(5).trimmingCharacters(in: .whitespaces)
        if payload == "[DONE]" { return .done }
        guard !payload.isEmpty else { return .ignore }

        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        guard let chunk = try? decoder.decode(Chunk.self, from: Data(payload.utf8)) else {
            return .ignore
        }
        if let error = chunk.error {
            throw ChatStreamError.server(error.message ?? "Unknown server error")
        }
        let delta = chunk.choices?.first?.delta
        if let calls = delta?.toolCalls, !calls.isEmpty {
            return .toolCalls(calls.enumerated().map { position, call in
                ChatToolCallDelta(index: call.index ?? position, id: call.id,
                                  name: call.function?.name, arguments: call.function?.arguments)
            })
        }
        let content = delta?.content ?? ""
        let reasoning = delta?.reasoningContent ?? ""
        if content.isEmpty && reasoning.isEmpty { return .ignore }
        return .delta(content: content, reasoning: reasoning)
    }

    /// Pulls `error.message` out of an OpenAI-style error body.
    static func errorMessage(fromBody data: Data) -> String? {
        struct Body: Decodable {
            struct Inner: Decodable { let message: String? }
            let error: Inner?
            let detail: String?
        }
        guard let body = try? JSONDecoder().decode(Body.self, from: data) else { return nil }
        return body.error?.message ?? body.detail
    }
}

struct ChatCompletionClient: ChatStreaming {
    let url: URL
    let apiKey: String?

    // The response headers arrive only after the server has loaded the
    // model, which can take minutes, so the default 60 s timeout is too short.
    private static let session: URLSession = {
        let cfg = URLSessionConfiguration.ephemeral
        cfg.timeoutIntervalForRequest = 600
        cfg.requestCachePolicy = .reloadIgnoringLocalCacheData
        cfg.urlCache = nil
        return URLSession(configuration: cfg)
    }()

    func stream(_ body: ChatCompletionBody) -> AsyncThrowingStream<ChatStreamEvent, Error> {
        let request: URLRequest
        do {
            request = try makeRequest(body)
        } catch {
            return AsyncThrowingStream { $0.finish(throwing: error) }
        }
        return AsyncThrowingStream { continuation in
            let task = Task {
                do {
                    let (bytes, response) = try await Self.session.bytes(for: request)
                    guard let http = response as? HTTPURLResponse else {
                        throw ChatStreamError.invalidResponse
                    }
                    guard http.statusCode == 200 else {
                        var data = Data()
                        for try await byte in bytes {
                            data.append(byte)
                            if data.count >= 8192 { break }
                        }
                        throw ChatStreamError.http(
                            status: http.statusCode,
                            message: ChatStreamLine.errorMessage(fromBody: data)
                        )
                    }
                    for try await line in bytes.lines {
                        switch try ChatStreamLine.parse(line) {
                        case .ignore:
                            continue
                        case .done:
                            continuation.finish()
                            return
                        case let .delta(content, reasoning):
                            if !reasoning.isEmpty { continuation.yield(.reasoning(reasoning)) }
                            if !content.isEmpty { continuation.yield(.content(content)) }
                        case .toolCalls(let calls):
                            for call in calls { continuation.yield(.toolCall(call)) }
                        }
                    }
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }

    private func makeRequest(_ body: ChatCompletionBody) throws -> URLRequest {
        var req = URLRequest(url: url)
        req.httpMethod = "POST"
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.setValue("text/event-stream", forHTTPHeaderField: "Accept")
        if let apiKey, !apiKey.isEmpty {
            req.setValue("Bearer \(apiKey)", forHTTPHeaderField: "Authorization")
        }
        req.httpBody = try body.encoded()
        return req
    }
}

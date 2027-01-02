// Ask AI preferences: the feature switch, global hotkey, default request
// profile, and slash-command presets. Stored as JSON under Application
// Support because nothing here belongs to the server's settings.json.

import Foundation
import Observation

/// Sampling parameter bounds and formatting helpers for Ask AI chat requests.
enum AskAISampling {
    static let temperatureRange: ClosedRange<Double> = 0.0...2.0
    static let topPRange: ClosedRange<Double> = 0.0...1.0
    static let minMaxTokens = 1

    static func clampedTemperature(_ value: Double?) -> Double? {
        guard let value, value.isFinite else { return nil }
        return min(max(value, temperatureRange.lowerBound), temperatureRange.upperBound)
    }

    static func clampedTopP(_ value: Double?) -> Double? {
        guard let value, value.isFinite else { return nil }
        return min(max(value, topPRange.lowerBound), topPRange.upperBound)
    }

    static func clampedMaxTokens(_ value: Int?) -> Int? {
        guard let value else { return nil }
        return max(value, minMaxTokens)
    }

    static func formatDecimal(_ value: Double) -> String {
        let rounded = (value * 100).rounded() / 100
        if rounded == rounded.rounded() {
            return String(format: "%.1f", rounded)
        }
        return String(format: "%g", rounded)
    }
}

/// Output format mode for `/v1/chat/completions` `response_format`.
enum AskAIResponseFormatMode: String, Codable, Equatable, Sendable, CaseIterable {
    case text
    case jsonObject = "json_object"
    case jsonSchema = "json_schema"
}

/// Structured output configuration matching Web Chat's `response_format` options.
struct AskAIStructuredOutput: Codable, Equatable, Sendable {
    static let defaultSchemaName = "response"

    struct Template: Identifiable, Equatable, Sendable {
        let key: String
        let label: String
        let name: String
        let schemaText: String

        var id: String { key }
    }

    enum ValidationError: Error, Equatable, Sendable {
        case empty
        case notObject
        case invalidJSON(String)

        var message: String {
            switch self {
            case .empty:
                return String(
                    localized: "askai.structured_output.error.empty",
                    defaultValue: "Enter a JSON Schema object.",
                    comment: "Validation error when JSON Schema mode has an empty schema"
                )
            case .notObject:
                return String(
                    localized: "askai.structured_output.error.not_object",
                    defaultValue: "JSON Schema must be a JSON object (starting with {).",
                    comment: "Validation error when the root JSON Schema value is not an object"
                )
            case .invalidJSON(let detail):
                return String(
                    localized: "askai.structured_output.error.invalid_json",
                    defaultValue: "Invalid JSON: \(detail)",
                    comment: "Validation error when the JSON Schema text cannot be parsed"
                )
            }
        }
    }

    var mode: AskAIResponseFormatMode = .text
    var schemaName: String = AskAIStructuredOutput.defaultSchemaName
    var schemaText: String = ""
    var strict: Bool = true

    init(
        mode: AskAIResponseFormatMode = .text,
        schemaName: String = AskAIStructuredOutput.defaultSchemaName,
        schemaText: String = "",
        strict: Bool = true
    ) {
        self.mode = mode
        self.schemaName = schemaName
        self.schemaText = schemaText
        self.strict = strict
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let fallback = AskAIStructuredOutput()
        mode = c.lenient(AskAIResponseFormatMode.self, .mode) ?? fallback.mode
        schemaName = c.lenient(String.self, .schemaName) ?? fallback.schemaName
        schemaText = c.lenient(String.self, .schemaText) ?? fallback.schemaText
        strict = c.lenient(Bool.self, .strict) ?? fallback.strict
    }

    var isActive: Bool { mode != .text }

    var resolvedSchemaName: String {
        let trimmed = schemaName.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.isEmpty ? Self.defaultSchemaName : trimmed
    }

    func validateSchema() -> Result<[String: JSONValue], ValidationError> {
        let trimmed = schemaText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return .failure(.empty) }
        let decoded: JSONValue
        do {
            decoded = try JSONDecoder().decode(JSONValue.self, from: Data(trimmed.utf8))
        } catch {
            return .failure(.invalidJSON(error.localizedDescription))
        }
        guard case .object(let schema) = decoded else {
            return .failure(.notObject)
        }
        return .success(schema)
    }

    var validationError: ValidationError? {
        guard mode == .jsonSchema else { return nil }
        if case .failure(let error) = validateSchema() {
            return error
        }
        return nil
    }

    var isValid: Bool { validationError == nil }

    /// Converts to the `/v1/chat/completions` payload, or `nil` for `text` or an invalid schema.
    func chatResponseFormat() -> ChatResponseFormat? {
        switch mode {
        case .text:
            return nil
        case .jsonObject:
            return .jsonObject
        case .jsonSchema:
            guard case .success(let schema) = validateSchema() else { return nil }
            return .jsonSchema(name: resolvedSchemaName, schema: schema, strict: strict)
        }
    }

    /// Starter templates matching GoMLX Web Chat (`chat.html`).
    static var starterTemplates: [Template] {
        [
            Template(
                key: "key_value",
                label: String(
                    localized: "askai.structured_output.template.key_value",
                    defaultValue: "Key-Value Summary",
                    comment: "Starter JSON Schema template label for key-value extraction"
                ),
                name: "key_value_extraction",
                schemaText: """
                {
                  "type": "object",
                  "properties": {
                    "title": { "type": "string" },
                    "summary": { "type": "string" },
                    "key_points": {
                      "type": "array",
                      "items": { "type": "string" }
                    }
                  },
                  "required": ["title", "summary", "key_points"],
                  "additionalProperties": false
                }
                """
            ),
            Template(
                key: "classification",
                label: String(
                    localized: "askai.structured_output.template.classification",
                    defaultValue: "Classification",
                    comment: "Starter JSON Schema template label for classification"
                ),
                name: "classification",
                schemaText: """
                {
                  "type": "object",
                  "properties": {
                    "category": { "type": "string" },
                    "confidence": { "type": "number" },
                    "reasoning": { "type": "string" }
                  },
                  "required": ["category", "confidence", "reasoning"],
                  "additionalProperties": false
                }
                """
            ),
            Template(
                key: "entity_list",
                label: String(
                    localized: "askai.structured_output.template.entity_list",
                    defaultValue: "Entity List",
                    comment: "Starter JSON Schema template label for entity list extraction"
                ),
                name: "entity_list",
                schemaText: """
                {
                  "type": "object",
                  "properties": {
                    "entities": {
                      "type": "array",
                      "items": {
                        "type": "object",
                        "properties": {
                          "name": { "type": "string" },
                          "type": { "type": "string" }
                        },
                        "required": ["name", "type"],
                        "additionalProperties": false
                      }
                    }
                  },
                  "required": ["entities"],
                  "additionalProperties": false
                }
                """
            ),
        ]
    }

    /// Applies a starter template, updating `schemaName` only when it is still a default/template name.
    mutating func applyTemplate(_ template: Template) {
        schemaText = template.schemaText
        let currentName = schemaName.trimmingCharacters(in: .whitespacesAndNewlines)
        let templateNames = Set(["", Self.defaultSchemaName] + Self.starterTemplates.map(\.name))
        if templateNames.contains(currentName) {
            schemaName = template.name
        }
    }
}

/// Model, prompt, and output options used for one conversation.
struct AskAIProfile: Codable, Equatable, Sendable {
    var model: String
    var systemPrompt: String
    var allowThinking: Bool
    var autoCopy: Bool
    var tools = AskAIToolPrefs()
    var temperature: Double? = nil
    var topP: Double? = nil
    var maxTokens: Int? = nil
    var structuredOutput = AskAIStructuredOutput()

    init(
        model: String,
        systemPrompt: String,
        allowThinking: Bool,
        autoCopy: Bool,
        tools: AskAIToolPrefs = AskAIToolPrefs(),
        temperature: Double? = nil,
        topP: Double? = nil,
        maxTokens: Int? = nil,
        structuredOutput: AskAIStructuredOutput = AskAIStructuredOutput()
    ) {
        self.model = model
        self.systemPrompt = systemPrompt
        self.allowThinking = allowThinking
        self.autoCopy = autoCopy
        self.tools = tools
        self.temperature = AskAISampling.clampedTemperature(temperature)
        self.topP = AskAISampling.clampedTopP(topP)
        self.maxTokens = AskAISampling.clampedMaxTokens(maxTokens)
        self.structuredOutput = structuredOutput
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        model = c.lenient(String.self, .model) ?? ""
        systemPrompt = c.lenient(String.self, .systemPrompt) ?? ""
        allowThinking = c.lenient(Bool.self, .allowThinking) ?? false
        autoCopy = c.lenient(Bool.self, .autoCopy) ?? false
        tools = c.lenient(AskAIToolPrefs.self, .tools) ?? AskAIToolPrefs()
        temperature = AskAISampling.clampedTemperature(c.lenient(Double.self, .temperature))
        topP = AskAISampling.clampedTopP(c.lenient(Double.self, .topP))
        maxTokens = AskAISampling.clampedMaxTokens(c.lenient(Int.self, .maxTokens))
        structuredOutput = c.lenient(AskAIStructuredOutput.self, .structuredOutput) ?? AskAIStructuredOutput()
    }
}

/// Tools the model may call while it answers. Off until tool calling is on.
struct AskAIToolPrefs: Codable, Equatable, Sendable {
    var enabled = false
    var webSearch = true
    var readLinks = true
    var screenCapture = false
    var mcpTools = true

    init() {}

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let fallback = AskAIToolPrefs()
        enabled = c.lenient(Bool.self, .enabled) ?? fallback.enabled
        webSearch = c.lenient(Bool.self, .webSearch) ?? fallback.webSearch
        readLinks = c.lenient(Bool.self, .readLinks) ?? fallback.readLinks
        screenCapture = c.lenient(Bool.self, .screenCapture) ?? fallback.screenCapture
        mcpTools = c.lenient(Bool.self, .mcpTools) ?? fallback.mcpTools
    }
}

struct AskAIPreset: Codable, Equatable, Identifiable, Sendable {
    var id: UUID
    /// Command name without the leading slash.
    var command: String
    var model: String
    var systemPrompt: String
    var allowThinking: Bool
    var autoCopy: Bool
    var tools: AskAIToolPrefs
    var temperature: Double?
    var topP: Double?
    var maxTokens: Int?
    var structuredOutput: AskAIStructuredOutput

    init(
        id: UUID = UUID(),
        command: String = "",
        model: String = "",
        systemPrompt: String = "",
        allowThinking: Bool = false,
        autoCopy: Bool = false,
        tools: AskAIToolPrefs = AskAIToolPrefs(),
        temperature: Double? = nil,
        topP: Double? = nil,
        maxTokens: Int? = nil,
        structuredOutput: AskAIStructuredOutput = AskAIStructuredOutput()
    ) {
        self.id = id
        self.command = command
        self.model = model
        self.systemPrompt = systemPrompt
        self.allowThinking = allowThinking
        self.autoCopy = autoCopy
        self.tools = tools
        self.temperature = AskAISampling.clampedTemperature(temperature)
        self.topP = AskAISampling.clampedTopP(topP)
        self.maxTokens = AskAISampling.clampedMaxTokens(maxTokens)
        self.structuredOutput = structuredOutput
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        id = c.lenient(UUID.self, .id) ?? UUID()
        command = c.lenient(String.self, .command) ?? ""
        model = c.lenient(String.self, .model) ?? ""
        systemPrompt = c.lenient(String.self, .systemPrompt) ?? ""
        allowThinking = c.lenient(Bool.self, .allowThinking) ?? false
        autoCopy = c.lenient(Bool.self, .autoCopy) ?? false
        tools = c.lenient(AskAIToolPrefs.self, .tools) ?? AskAIToolPrefs()
        temperature = AskAISampling.clampedTemperature(c.lenient(Double.self, .temperature))
        topP = AskAISampling.clampedTopP(c.lenient(Double.self, .topP))
        maxTokens = AskAISampling.clampedMaxTokens(c.lenient(Int.self, .maxTokens))
        structuredOutput = c.lenient(AskAIStructuredOutput.self, .structuredOutput) ?? AskAIStructuredOutput()
    }

    var profile: AskAIProfile {
        AskAIProfile(
            model: model,
            systemPrompt: systemPrompt,
            allowThinking: allowThinking,
            autoCopy: autoCopy,
            tools: tools,
            temperature: temperature,
            topP: topP,
            maxTokens: maxTokens,
            structuredOutput: structuredOutput
        )
    }

    /// Concise badges shown on preset rows when sampling or structured output is configured.
    var parameterBadges: [String] {
        var badges: [String] = []
        if let temperature {
            badges.append("T \(AskAISampling.formatDecimal(temperature))")
        }
        if let topP {
            badges.append("top_p \(AskAISampling.formatDecimal(topP))")
        }
        if let maxTokens {
            badges.append("max \(maxTokens)")
        }
        switch structuredOutput.mode {
        case .text:
            break
        case .jsonObject:
            badges.append("JSON")
        case .jsonSchema:
            badges.append("Schema")
        }
        return badges
    }

    /// First non-blank line of the prompt, capped for one-line previews.
    /// Prompts can run to thousands of lines, so this never scans past it.
    var promptPreview: String {
        let start = systemPrompt.drop(while: \.isWhitespace)
        return String(start.prefix { !$0.isNewline }.prefix(120))
    }
}

/// Top-left corner of the Ask AI panel in screen points.
struct AskAIPanelPosition: Codable, Equatable, Sendable {
    var x: Double
    var y: Double
}

/// Ask AI voice mode: a spoken conversation with a voice model over /v1/realtime.
struct TalkPrefs: Codable, Equatable, Sendable {
    /// The voice models bring their own speaking style, so the general
    /// prompt only adds what they cannot know.
    static let defaultPrompt = "Current date and time: {weekday}, {datetime} ({timezone})."

    var enabled = false
    var hotKey = HotKeyCombo.optionShiftSpace
    var model = ""
    /// Sent with every voice model, after the model prompt.
    var systemPrompt = TalkPrefs.defaultPrompt
    /// Model prompts the user edited, by model id. A model without one uses
    /// the default the server reports for it.
    var modelPrompts: [String: String] = [:]
    /// Empty uses the model's default voice.
    var voice = ""
    /// Reply playback rate; pitch stays the same.
    var speechSpeed = 1.0
    /// System-wide GPU power cap for the whole conversation.
    var gpuPowerLimitEnabled = false
    var gpuPowerLimitWatts = 10
    /// Tools the voice model may call, when its backend can call tools.
    var tools = AskAIToolPrefs()

    init() {}

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let fallback = TalkPrefs()
        enabled = c.lenient(Bool.self, .enabled) ?? fallback.enabled
        hotKey = c.lenient(HotKeyCombo.self, .hotKey) ?? fallback.hotKey
        model = c.lenient(String.self, .model) ?? fallback.model
        systemPrompt = c.lenient(String.self, .systemPrompt) ?? fallback.systemPrompt
        modelPrompts = c.lenient([String: String].self, .modelPrompts) ?? fallback.modelPrompts
        voice = c.lenient(String.self, .voice) ?? fallback.voice
        speechSpeed = c.lenient(Double.self, .speechSpeed).map(TalkPrefs.clampedSpeed) ?? fallback.speechSpeed
        gpuPowerLimitEnabled = c.lenient(Bool.self, .gpuPowerLimitEnabled) ?? fallback.gpuPowerLimitEnabled
        gpuPowerLimitWatts = c.lenient(Int.self, .gpuPowerLimitWatts) ?? fallback.gpuPowerLimitWatts
        tools = c.lenient(AskAIToolPrefs.self, .tools) ?? fallback.tools
    }

    var requestGPUPowerLimit: Int? {
        AskAIPrefs.requestGPUPowerLimit(enabled: gpuPowerLimitEnabled, watts: gpuPowerLimitWatts)
    }

    /// The session instructions: the model prompt, then the general prompt.
    /// `modelDefault` is the prompt the server opened the session with.
    func instructions(modelDefault: String, context: PromptContext) -> String {
        [modelPrompts[model] ?? modelDefault, systemPrompt]
            .map { PromptPlaceholders.fill($0, context: context).trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
            .joined(separator: "\n\n")
    }

    static let speechSpeeds = [0.8, 0.9, 1.0, 1.1, 1.25, 1.5]

    static func clampedSpeed(_ speed: Double) -> Double {
        min(max(speed, 0.5), 2.0)
    }
}

enum AskAIServerMode: String, Codable, Equatable, Sendable, CaseIterable {
    case thisMac
    case remote
}

/// Where Ask AI sends its requests: the server this app runs, or another oMLX server.
struct AskAIEndpoint: Equatable, Sendable {
    /// Port a bare remote address uses: oMLX's default, or 443 for `https`.
    static let defaultPort = 8000
    static let defaultSecurePort = 443

    var scheme: String
    var host: String
    var port: Int
    var apiKey: String?
    var isRemote: Bool

    init(local config: AppConfig) {
        scheme = "http"
        host = config.host
        port = config.port
        apiKey = config.apiKey
        isRemote = false
    }

    /// Parses `host`, `host:port`, or `http(s)://host[:port]`. Nil when the
    /// text is empty or not an address this app can reach.
    init?(remoteAddress: String, apiKey: String?) {
        let trimmed = remoteAddress.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return nil }
        let text = trimmed.contains("://") ? trimmed : "http://" + trimmed
        guard let parts = URLComponents(string: text),
              let scheme = parts.scheme?.lowercased(), scheme == "http" || scheme == "https",
              // Foundation keeps the brackets of an IPv6 literal; the app stores bare hosts.
              let host = parts.host?.trimmingCharacters(in: CharacterSet(charactersIn: "[]")), !host.isEmpty,
              parts.path.isEmpty || parts.path == "/"
        else { return nil }
        self.scheme = scheme
        self.host = host
        self.port = parts.port ?? (scheme == "https" ? Self.defaultSecurePort : Self.defaultPort)
        let key = apiKey?.trimmingCharacters(in: .whitespacesAndNewlines)
        self.apiKey = (key?.isEmpty ?? true) ? nil : key
        self.isRemote = true
    }

    func httpURL(path: String) -> URL? {
        AppConfig.httpURL(host: host, port: port, path: path, scheme: scheme)
    }

    func webSocketURL(path: String, query: [URLQueryItem] = []) -> URL? {
        AppConfig.webSocketURL(host: host, port: port, path: path, query: query, scheme: scheme)
    }

    /// The model list of a remote server. `/v1/models/status` also accepts
    /// sub keys; the admin model list accepts only the main key.
    func remoteModels() async throws -> [ModelDTO] {
        guard let url = httpURL(path: "/v1/models/status") else { throw OMLXClientError.invalidURL }
        var request = URLRequest(url: url, timeoutInterval: 15)
        if let apiKey { request.setValue("Bearer \(apiKey)", forHTTPHeaderField: "Authorization") }
        let (data, response) = try await URLSession.shared.data(for: request)
        guard let http = response as? HTTPURLResponse else { throw OMLXClientError.invalidResponse }
        if http.statusCode == 401, apiKey == nil { throw OMLXClientError.unauthenticated }
        guard 200..<300 ~= http.statusCode else {
            throw OMLXClientError.http(status: http.statusCode, body: String(data: data, encoding: .utf8))
        }
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        return try decoder.decode(ListModelsResponse.self, from: data).models
    }
}

struct AskAIPrefs: Codable, Equatable, Sendable {
    /// Sentinel value for `newConversationAfter` meaning never reset automatically.
    static let neverResetInterval: TimeInterval = -1
    static let defaultPanelWidth: Double = 680
    static let defaultPrompt = """
        You are Ask AI, a quick assistant the user opens over any app on their Mac.
        Current date and time: {weekday}, {datetime} ({timezone}). The app in front: {app}.

        In user messages, "I/me/my" refer to the user and "you/your" refer to you; keep that perspective in your replies.
        Put the answer first and keep it short. Add detail only when it helps or the user asks for it.
        Use Markdown lists, tables, or code blocks only when they make the answer clearer.
        Reply in the language the user writes in unless they ask otherwise.
        If the request is unclear and none of your tools can settle it, ask one short question.
        """

    var enabled = false
    var hotKey = HotKeyCombo.optionSpace
    var defaultModel = ""
    var defaultSystemPrompt = AskAIPrefs.defaultPrompt
    var defaultAllowThinking = false
    var defaultAutoCopy = false
    var defaultTools = AskAIToolPrefs()
    var defaultTemperature: Double? = nil
    var defaultTopP: Double? = nil
    var defaultMaxTokens: Int? = nil
    var defaultStructuredOutput = AskAIStructuredOutput()
    /// Idle time after which reopening the panel starts a new conversation.
    var newConversationAfter: TimeInterval = 300
    var presets: [AskAIPreset] = []
    /// Set after the user drags the panel; nil uses the default spot.
    var panelPosition: AskAIPanelPosition?
    var panelWidth = AskAIPrefs.defaultPanelWidth
    /// System-wide GPU power cap while Ask AI answers. The server applies the
    /// lower of this and the model's own limit.
    var gpuPowerLimitEnabled = false
    var gpuPowerLimitWatts = 10
    var talk = TalkPrefs()
    /// False in settings saved before prompts had a default; their empty
    /// prompts get the default once, and a prompt cleared later stays empty.
    var promptDefaultsApplied = true
    /// Return sends and Shift-Return inserts the newline. Command-Return
    /// sends either way.
    var sendOnEnter = false
    var serverMode = AskAIServerMode.thisMac
    /// What the user typed for the other server: `host`, `host:port`, or
    /// `http(s)://host[:port]`. Its API key lives in the Keychain, not here.
    var remoteAddress = ""

    init() {}

    /// A bad or missing field falls back on its own, so one stale value
    /// never resets the presets and prompts around it.
    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let fallback = AskAIPrefs()
        enabled = c.lenient(Bool.self, .enabled) ?? fallback.enabled
        hotKey = c.lenient(HotKeyCombo.self, .hotKey) ?? fallback.hotKey
        defaultModel = c.lenient(String.self, .defaultModel) ?? fallback.defaultModel
        defaultSystemPrompt = c.lenient(String.self, .defaultSystemPrompt) ?? fallback.defaultSystemPrompt
        defaultAllowThinking = c.lenient(Bool.self, .defaultAllowThinking) ?? fallback.defaultAllowThinking
        defaultAutoCopy = c.lenient(Bool.self, .defaultAutoCopy) ?? fallback.defaultAutoCopy
        defaultTools = c.lenient(AskAIToolPrefs.self, .defaultTools) ?? fallback.defaultTools
        defaultTemperature = AskAISampling.clampedTemperature(c.lenient(Double.self, .defaultTemperature))
        defaultTopP = AskAISampling.clampedTopP(c.lenient(Double.self, .defaultTopP))
        defaultMaxTokens = AskAISampling.clampedMaxTokens(c.lenient(Int.self, .defaultMaxTokens))
        defaultStructuredOutput = c.lenient(AskAIStructuredOutput.self, .defaultStructuredOutput) ?? fallback.defaultStructuredOutput
        newConversationAfter = c.lenient(TimeInterval.self, .newConversationAfter)
            ?? fallback.newConversationAfter
        presets = c.lenient([Lossy<AskAIPreset>].self, .presets)?.compactMap(\.value) ?? fallback.presets
        panelPosition = c.lenient(AskAIPanelPosition.self, .panelPosition)
        panelWidth = c.lenient(Double.self, .panelWidth) ?? fallback.panelWidth
        gpuPowerLimitEnabled = c.lenient(Bool.self, .gpuPowerLimitEnabled) ?? fallback.gpuPowerLimitEnabled
        gpuPowerLimitWatts = c.lenient(Int.self, .gpuPowerLimitWatts) ?? fallback.gpuPowerLimitWatts
        talk = c.lenient(TalkPrefs.self, .talk) ?? fallback.talk
        sendOnEnter = c.lenient(Bool.self, .sendOnEnter) ?? fallback.sendOnEnter
        serverMode = c.lenient(AskAIServerMode.self, .serverMode) ?? fallback.serverMode
        remoteAddress = c.lenient(String.self, .remoteAddress) ?? fallback.remoteAddress
        promptDefaultsApplied = c.lenient(Bool.self, .promptDefaultsApplied) ?? false
        if !promptDefaultsApplied {
            if defaultSystemPrompt.isEmpty { defaultSystemPrompt = Self.defaultPrompt }
            if talk.systemPrompt.isEmpty { talk.systemPrompt = TalkPrefs.defaultPrompt }
            promptDefaultsApplied = true
        }
    }

    var requestGPUPowerLimit: Int? {
        Self.requestGPUPowerLimit(enabled: gpuPowerLimitEnabled, watts: gpuPowerLimitWatts)
    }

    /// The `gpu_power_limit_w` to send, clamped to what the server accepts.
    static func requestGPUPowerLimit(enabled: Bool, watts: Int) -> Int? {
        enabled ? min(max(watts, 2), 1000) : nil
    }

    var defaultProfile: AskAIProfile {
        AskAIProfile(
            model: defaultModel,
            systemPrompt: defaultSystemPrompt,
            allowThinking: defaultAllowThinking,
            autoCopy: defaultAutoCopy,
            tools: defaultTools,
            temperature: defaultTemperature,
            topP: defaultTopP,
            maxTokens: defaultMaxTokens,
            structuredOutput: defaultStructuredOutput
        )
    }

    /// The server Ask AI should use, or nil when "another server" is chosen
    /// but its address is empty or invalid. `remoteKey` is the Keychain value.
    func endpoint(local config: AppConfig, remoteKey: String?) -> AskAIEndpoint? {
        switch serverMode {
        case .thisMac: AskAIEndpoint(local: config)
        case .remote: AskAIEndpoint(remoteAddress: remoteAddress, apiKey: remoteKey)
        }
    }

    /// `endpoint(local:remoteKey:)`, reading the remote key from the Keychain
    /// only when another server is chosen.
    func currentEndpoint(local config: AppConfig) -> AskAIEndpoint? {
        endpoint(local: config, remoteKey: serverMode == .remote ? Keychain.read(.askAIRemoteKey) : nil)
    }
}

/// Decodes one array element, or nil when that element is malformed.
private struct Lossy<Value: Decodable>: Decodable {
    let value: Value?

    init(from decoder: Decoder) throws {
        value = try? Value(from: decoder)
    }
}

private extension KeyedDecodingContainer {
    /// The value for `key`, or nil when it is missing or has the wrong shape.
    func lenient<T: Decodable>(_ type: T.Type, _ key: Key) -> T? {
        (try? decodeIfPresent(type, forKey: key)) ?? nil
    }
}

// MARK: - Slash commands

/// What the panel should do with the typed text.
enum AskAIInput: Equatable {
    case plain(String)
    case preset(AskAIPreset, body: String)
    case unknownCommand(String)

    /// A leading `/name` token selects a preset. Text such as `/usr/bin ...`
    /// is plain because `/` is not a valid command character.
    static func parse(_ text: String, presets: [AskAIPreset]) -> AskAIInput {
        guard let (command, body) = splitCommand(text) else {
            return .plain(text.trimmingCharacters(in: .whitespacesAndNewlines))
        }
        if let preset = presets.first(where: { $0.command == command }) {
            return .preset(preset, body: body)
        }
        return .unknownCommand(command)
    }

    /// Presets matching a command that is still being typed (no space yet).
    static func suggestions(for text: String, presets: [AskAIPreset]) -> [AskAIPreset] {
        guard text.hasPrefix("/"), !text.contains(where: \.isWhitespace) else { return [] }
        let typed = text.dropFirst().lowercased()
        guard typed.allSatisfy(isCommandCharacter) else { return [] }
        return presets
            .filter { $0.command.hasPrefix(typed) }
            .sorted { $0.command < $1.command }
    }

    private static func splitCommand(_ text: String) -> (String, String)? {
        guard text.hasPrefix("/") else { return nil }
        let afterSlash = text.dropFirst()
        let token = afterSlash.prefix { !$0.isWhitespace }
        guard !token.isEmpty, token.allSatisfy(isCommandCharacter) else { return nil }
        let body = afterSlash.dropFirst(token.count)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        return (String(token).lowercased(), body)
    }

    /// Letters and digits of any script (e.g. `/번역`, `/翻訳`), `-`, and `_`.
    static func isCommandCharacter(_ ch: Character) -> Bool {
        ch.isLetter || ch.isNumber || ch == "-" || ch == "_"
    }
}

enum AskAIPresetValidation: Equatable {
    case emptyCommand
    case invalidCommand
    case duplicateCommand
    case missingModel
    case invalidSchema(AskAIStructuredOutput.ValidationError)

    static func check(_ preset: AskAIPreset, among presets: [AskAIPreset]) -> AskAIPresetValidation? {
        let command = preset.command
        if command.isEmpty { return .emptyCommand }
        guard let first = command.first, first.isLetter || first.isNumber,
              command.allSatisfy(AskAIInput.isCommandCharacter),
              command == command.lowercased()
        else { return .invalidCommand }
        if presets.contains(where: { $0.id != preset.id && $0.command == command }) {
            return .duplicateCommand
        }
        if preset.model.isEmpty { return .missingModel }
        if let schemaError = preset.structuredOutput.validationError {
            return .invalidSchema(schemaError)
        }
        return nil
    }

    var message: String {
        switch self {
        case .emptyCommand:
            return String(localized: "askai.preset.error.empty_command",
                          defaultValue: "Enter a command name.",
                          comment: "Validation error when a preset has no command name")
        case .invalidCommand:
            return String(localized: "askai.preset.error.invalid_command",
                          defaultValue: "Use letters, digits, - and _ only, in lowercase and without spaces.",
                          comment: "Validation error for a preset command with invalid characters")
        case .duplicateCommand:
            return String(localized: "askai.preset.error.duplicate_command",
                          defaultValue: "Another preset already uses this command.",
                          comment: "Validation error when two presets share a command")
        case .missingModel:
            return String(localized: "askai.preset.error.missing_model",
                          defaultValue: "Choose a model.",
                          comment: "Validation error when a preset has no model")
        case .invalidSchema(let error):
            return error.message
        }
    }
}

// MARK: - Store

@MainActor
@Observable
final class AskAIStore {
    var prefs: AskAIPrefs {
        didSet {
            guard prefs != oldValue else { return }
            scheduleSave()
            onChange?(oldValue, prefs)
        }
    }

    /// Called after every effective change, before the debounced save.
    @ObservationIgnored var onChange: ((AskAIPrefs, AskAIPrefs) -> Void)?

    @ObservationIgnored private let url: URL
    @ObservationIgnored private var saveTask: Task<Void, Never>?

    init(url: URL = AppConfig.appSupportURL().appending(path: "ask-ai.json", directoryHint: .notDirectory)) {
        self.url = url
        if let prefs = Self.read(from: url) {
            self.prefs = prefs
        } else {
            Self.backUpUnreadable(url)
            self.prefs = AskAIPrefs()
        }
    }

    /// Writes pending changes now. Called on termination.
    func flush() {
        guard saveTask != nil else { return }
        saveTask?.cancel()
        saveTask = nil
        write()
    }

    // Prompt editors bind straight to prefs, so coalesce keystrokes.
    private func scheduleSave() {
        saveTask?.cancel()
        saveTask = Task { [weak self] in
            try? await Task.sleep(for: .milliseconds(400))
            guard !Task.isCancelled, let self else { return }
            self.saveTask = nil
            self.write()
        }
    }

    private func write() {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        guard let data = try? encoder.encode(prefs) else { return }
        try? FileManager.default.createDirectory(
            at: url.deletingLastPathComponent(), withIntermediateDirectories: true
        )
        try? data.write(to: url, options: [.atomic])
    }

    private static func read(from url: URL) -> AskAIPrefs? {
        guard let data = try? Data(contentsOf: url) else { return nil }
        return try? JSONDecoder().decode(AskAIPrefs.self, from: data)
    }

    // The next save writes defaults over the file, so keep a copy of a file
    // that exists but is not valid JSON.
    private static func backUpUnreadable(_ url: URL) {
        let fm = FileManager.default
        guard fm.fileExists(atPath: url.path) else { return }
        let backup = url.appendingPathExtension("bak")
        try? fm.removeItem(at: backup)
        try? fm.copyItem(at: url, to: backup)
    }
}

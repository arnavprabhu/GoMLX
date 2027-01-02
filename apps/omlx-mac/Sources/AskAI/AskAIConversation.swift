// One Ask AI conversation: the profile it runs with, its turns, and the
// streaming task for the newest answer. The conversation lives on the
// controller, so an answer keeps streaming while the panel is hidden.

import Foundation
import Observation

@MainActor
@Observable
final class AskAIConversation {
    struct Turn: Identifiable, Equatable {
        let id: UUID
        var question: String
        var images: [AskAIImage]
        var files: [AskAIFile]
        /// Everything the model wrote, across tool rounds.
        var answer: String
        var reasoning: String
        var error: String?
        var isStreaming: Bool
        var wasStopped: Bool
        /// Tools used for this answer, in call order.
        var activities: [AskAIToolActivity]
        /// Calls and results of finished tool rounds. They are resent with
        /// the turn, so follow-up questions keep what the tools returned.
        var exchanges: [ChatMessage]
        /// Where the text after the last tool round starts in `answer`.
        var replyStart: Int

        init(
            id: UUID = UUID(),
            question: String,
            images: [AskAIImage] = [],
            files: [AskAIFile] = [],
            answer: String = "",
            reasoning: String = "",
            error: String? = nil,
            isStreaming: Bool = true,
            wasStopped: Bool = false,
            activities: [AskAIToolActivity] = [],
            exchanges: [ChatMessage] = [],
            replyStart: Int = 0
        ) {
            self.id = id
            self.question = question
            self.images = images
            self.files = files
            self.answer = answer
            self.reasoning = reasoning
            self.error = error
            self.isStreaming = isStreaming
            self.wasStopped = wasStopped
            self.activities = activities
            self.exchanges = exchanges
            self.replyStart = replyStart
        }

        /// The final answer, without text written before tool calls.
        var reply: String { String(answer.dropFirst(replyStart)) }
    }

    /// Per-turn observable model so 20 Hz streaming updates only invalidate
    /// the active turn's streaming tail rather than historical turns or the
    /// outer transcript list.
    @MainActor
    @Observable
    final class TurnRow: Identifiable {
        let id: UUID
        var question: String
        var images: [AskAIImage]
        var files: [AskAIFile]
        var answer: String
        var reasoning: String
        var error: String?
        var isStreaming: Bool
        var wasStopped: Bool
        var activities: [AskAIToolActivity]
        var exchanges: [ChatMessage]
        var replyStart: Int
        /// Flips once from `false` to `true` when the first answer character arrives,
        /// avoiding observation of `answer` in `TurnView` on every 50 ms flush.
        private(set) var hasAnswer: Bool
        /// Immutable completed Markdown blocks emitted during streaming.
        private(set) var completedMarkdownBlocks: [AskAIMarkdownBlock]
        /// Mutable trailing Markdown block updated on 50 ms flushes.
        private(set) var activeMarkdownTail: String
        /// Canonical full-document Markdown set once when streaming ends or stops.
        private(set) var canonicalMarkdown: String?

        @ObservationIgnored private var markdownStream: AskAIMarkdownBlockStream

        init(
            id: UUID = UUID(),
            question: String,
            images: [AskAIImage] = [],
            files: [AskAIFile] = [],
            answer: String = "",
            reasoning: String = "",
            error: String? = nil,
            isStreaming: Bool = true,
            wasStopped: Bool = false,
            activities: [AskAIToolActivity] = [],
            exchanges: [ChatMessage] = [],
            replyStart: Int = 0
        ) {
            self.id = id
            self.question = question
            self.images = images
            self.files = files
            self.answer = answer
            self.reasoning = reasoning
            self.error = error
            self.isStreaming = isStreaming
            self.wasStopped = wasStopped
            self.activities = activities
            self.exchanges = exchanges
            self.replyStart = replyStart
            self.hasAnswer = !answer.isEmpty
            if isStreaming {
                var stream = AskAIMarkdownBlockStream()
                if !answer.isEmpty {
                    stream.append(answer)
                }
                self.markdownStream = stream
                self.completedMarkdownBlocks = stream.completedBlocks
                self.activeMarkdownTail = stream.activeTail
                self.canonicalMarkdown = nil
            } else {
                let stream = AskAIMarkdownBlockStream(finalizedText: answer)
                self.markdownStream = stream
                self.completedMarkdownBlocks = []
                self.activeMarkdownTail = ""
                self.canonicalMarkdown = stream.canonicalDocument
            }
        }

        var reply: String { String(answer.dropFirst(replyStart)) }

        var snapshot: Turn {
            Turn(
                id: id,
                question: question,
                images: images,
                files: files,
                answer: answer,
                reasoning: reasoning,
                error: error,
                isStreaming: isStreaming,
                wasStopped: wasStopped,
                activities: activities,
                exchanges: exchanges,
                replyStart: replyStart
            )
        }

        func appendAnswer(_ delta: String) {
            guard !delta.isEmpty else { return }
            answer += delta
            if !hasAnswer {
                hasAnswer = true
            }
            let result = markdownStream.append(delta)
            if !result.newCompletedBlocks.isEmpty {
                completedMarkdownBlocks.append(contentsOf: result.newCompletedBlocks)
            }
            if activeMarkdownTail != markdownStream.activeTail {
                activeMarkdownTail = markdownStream.activeTail
            }
        }

        func finalizeMarkdown() {
            markdownStream.finalize(fullText: answer)
            canonicalMarkdown = markdownStream.canonicalDocument
            if !completedMarkdownBlocks.isEmpty {
                completedMarkdownBlocks = []
            }
            if !activeMarkdownTail.isEmpty {
                activeMarkdownTail = ""
            }
        }

        func resetForRerun(question: String) {
            self.question = question
            self.answer = ""
            self.reasoning = ""
            self.error = nil
            self.isStreaming = true
            self.wasStopped = false
            self.activities = []
            self.exchanges = []
            self.replyStart = 0
            self.hasAnswer = false
            self.markdownStream.reset()
            self.completedMarkdownBlocks = []
            self.activeMarkdownTail = ""
            self.canonicalMarkdown = nil
        }

        func endActivities() {
            for i in activities.indices {
                activities[i].isRunning = false
            }
        }
    }

    /// Tool rounds per question. One more round without tools makes the
    /// model answer with what it has.
    static let maxToolRounds = 4

    private(set) var id = UUID()
    private(set) var createdAt = Date()
    private(set) var turnRows: [TurnRow] = []
    private(set) var isStreaming = false
    private(set) var profile: AskAIProfile?
    /// Preset command that started the conversation, nil for the default profile.
    private(set) var command: String?
    private(set) var lastActivity = Date.distantPast
    /// Set when an automatic copy lands; the panel shows a short notice.
    private(set) var autoCopiedTurnID: UUID?

    /// Value-type snapshot of turns for callers, persistence, and tests.
    var turns: [Turn] { turnRows.map(\.snapshot) }

    /// Notified when a turn is sent, finished, stopped, or regenerated so the
    /// controller can persist the updated thread.
    @ObservationIgnored var onChange: (() -> Void)?
    @ObservationIgnored private var streamTask: Task<Void, Never>?
    @ObservationIgnored private var generation = 0
    /// The profile's prompt before its placeholders were filled, to tell an
    /// edited prompt from the same prompt at a later time.
    @ObservationIgnored private var promptTemplate = ""

    var isEmpty: Bool { turnRows.isEmpty }

    var lastAnswer: String? {
        turnRows.last(where: { !$0.reply.isEmpty })?.reply
    }

    func begin(profile: AskAIProfile, command: String?, context: PromptContext = PromptContext()) {
        reset()
        id = UUID()
        createdAt = Date()
        promptTemplate = profile.systemPrompt
        self.profile = Self.filled(profile, context: context)
        self.command = command
    }

    /// Applies settings changed during the conversation to the next turn. An
    /// unchanged prompt keeps its filled text, so the prefix cache still matches.
    func updateProfile(_ profile: AskAIProfile, context: PromptContext = PromptContext()) {
        guard let current = self.profile else { return }
        var next = profile
        if profile.systemPrompt == promptTemplate {
            next.systemPrompt = current.systemPrompt
        } else {
            promptTemplate = profile.systemPrompt
            next = Self.filled(profile, context: context)
        }
        self.profile = next
    }

    /// Switches the target model for the active conversation without resetting
    /// the filled system prompt.
    func updateModel(_ model: String) {
        guard var current = self.profile, !model.isEmpty, current.model != model else { return }
        current.model = model
        self.profile = current
        onChange?()
    }

    private static func filled(_ profile: AskAIProfile, context: PromptContext) -> AskAIProfile {
        var context = context
        context.model = profile.model
        var out = profile
        out.systemPrompt = PromptPlaceholders.fill(profile.systemPrompt, context: context)
        return out
    }

    func reset() {
        cancelStream()
        id = UUID()
        createdAt = Date()
        turnRows = []
        isStreaming = false
        profile = nil
        command = nil
        autoCopiedTurnID = nil
    }

    /// Creates a codable snapshot of this conversation for disk persistence.
    func snapshot() -> AskAIHistoryThread? {
        guard let profile, !turns.isEmpty else { return nil }
        let savedTurns = turns.map { turn in
            AskAIHistoryTurn(
                id: turn.id,
                question: turn.question,
                images: turn.images.map { AskAIHistoryImage(id: $0.id, jpegData: $0.jpegData) },
                files: turn.files,
                answer: turn.answer,
                reasoning: turn.reasoning,
                error: turn.error,
                wasStopped: turn.wasStopped,
                activities: turn.activities.map {
                    var copy = $0
                    copy.isRunning = false
                    return copy
                },
                exchanges: turn.exchanges,
                replyStart: turn.replyStart
            )
        }
        return AskAIHistoryThread(
            id: id,
            title: AskAIHistoryThread.derivedTitle(from: turns),
            createdAt: createdAt,
            updatedAt: max(createdAt, lastActivity),
            profile: profile,
            command: command,
            turns: savedTurns
        )
    }

    /// Captures the active conversation with its already-hydrated images and
    /// files in memory so an undone deletion can restore it immediately.
    func hydratedSnapshot() -> AskAIHydratedThread? {
        guard let thread = snapshot() else { return nil }
        let hydratedTurns = turns.map { turn in
            AskAIHydratedTurn(
                id: turn.id,
                question: turn.question,
                images: turn.images,
                files: turn.files,
                answer: turn.answer,
                reasoning: turn.reasoning,
                error: turn.error,
                wasStopped: turn.wasStopped,
                activities: turn.activities.map {
                    var copy = $0
                    copy.isRunning = false
                    return copy
                },
                exchanges: turn.exchanges,
                replyStart: turn.replyStart
            )
        }
        return AskAIHydratedThread(thread: thread, turns: hydratedTurns)
    }

    /// Restores a previously saved thread whose attachments were hydrated off the main actor.
    func restore(from hydrated: AskAIHydratedThread) {
        let thread = hydrated.thread
        cancelStream()
        id = thread.id
        createdAt = thread.createdAt
        profile = thread.profile
        command = thread.command
        promptTemplate = thread.profile.systemPrompt
        lastActivity = thread.updatedAt
        autoCopiedTurnID = nil
        isStreaming = false
        turnRows = hydrated.turns.map { saved in
            TurnRow(
                id: saved.id,
                question: saved.question,
                images: saved.images,
                files: saved.files,
                answer: saved.answer,
                reasoning: saved.reasoning,
                error: saved.error,
                isStreaming: false,
                wasStopped: saved.wasStopped,
                activities: saved.activities,
                exchanges: saved.exchanges,
                replyStart: saved.replyStart
            )
        }
    }

    /// Prior answered turns plus the new question, after the system prompt.
    /// Earlier images and files are resent so follow-up questions can refer to them.
    static func messages(
        profile: AskAIProfile,
        history: [Turn],
        question: String,
        images: [AskAIImage] = [],
        files: [AskAIFile] = []
    ) -> [ChatMessage] {
        var out: [ChatMessage] = []
        let system = profile.systemPrompt.trimmingCharacters(in: .whitespacesAndNewlines)
        if !system.isEmpty {
            out.append(ChatMessage(role: .system, content: system))
        }
        for turn in history where turn.error == nil && !turn.reply.isEmpty {
            out.append(ChatMessage(role: .user, content: turn.question,
                                   imageURLs: turn.images.map(\.dataURL),
                                   files: turn.files.map(\.chatAttachment)))
            out += turn.exchanges
            out.append(ChatMessage(role: .assistant, content: turn.reply))
        }
        out.append(ChatMessage(role: .user, content: question,
                               imageURLs: images.map(\.dataURL),
                               files: files.map(\.chatAttachment)))
        return out
    }

    /// Returns false when there is no profile or an answer is still streaming.
    /// Tools are offered only with a runner to run their calls.
    @discardableResult
    func send(_ question: String, images: [AskAIImage] = [], files: [AskAIFile] = [],
              gpuPowerLimitW: Int? = nil,
              tools: [ChatTool] = [], using client: any ChatStreaming,
              runner: (any AskAIToolRunning)? = nil) -> Bool {
        guard let profile, !isStreaming else { return false }
        let base = Self.messages(profile: profile, history: turns, question: question,
                                 images: images, files: files)
        let turn = TurnRow(question: question, images: images, files: files)
        turnRows.append(turn)
        isStreaming = true
        autoCopiedTurnID = nil
        lastActivity = Date()
        startStreaming(turnID: turn.id, base: base, profile: profile,
                       gpuPowerLimitW: gpuPowerLimitW, tools: tools,
                       using: client, runner: runner)
        onChange?()
        return true
    }

    /// Removes a failed turn and resends its original question, images, and files.
    /// Returns false when there is no profile, a turn is streaming, or the
    /// target turn is missing or did not fail.
    @discardableResult
    func retry(
        _ turnID: UUID,
        gpuPowerLimitW: Int? = nil,
        tools: [ChatTool] = [],
        using client: any ChatStreaming,
        runner: (any AskAIToolRunning)? = nil
    ) -> Bool {
        guard profile != nil, !isStreaming,
              let index = turnRows.firstIndex(where: { $0.id == turnID }),
              turnRows[index].error != nil
        else { return false }
        let failedTurn = turnRows.remove(at: index)
        return send(
            failedTurn.question,
            images: failedTurn.images,
            files: failedTurn.files,
            gpuPowerLimitW: gpuPowerLimitW,
            tools: tools,
            using: client,
            runner: runner
        )
    }

    /// Replaces a completed or stopped turn's answer with a fresh streamed reply
    /// using the conversation's current profile/model and the turn's attachments.
    /// Truncates any turns after `turnID` before streaming.
    @discardableResult
    func regenerate(
        _ turnID: UUID,
        gpuPowerLimitW: Int? = nil,
        tools: [ChatTool] = [],
        using client: any ChatStreaming,
        runner: (any AskAIToolRunning)? = nil
    ) -> Bool {
        guard let profile, !isStreaming,
              let index = turnRows.firstIndex(where: { $0.id == turnID }),
              !turnRows[index].isStreaming,
              turnRows[index].error == nil
        else { return false }
        rerunTurn(
            at: index,
            question: turnRows[index].question,
            profile: profile,
            gpuPowerLimitW: gpuPowerLimitW,
            tools: tools,
            using: client,
            runner: runner
        )
        return true
    }

    /// Updates a non-streaming turn's question, truncates any turns after it,
    /// and streams a fresh reply while preserving the turn's images and files.
    @discardableResult
    func edit(
        _ turnID: UUID,
        question: String,
        gpuPowerLimitW: Int? = nil,
        tools: [ChatTool] = [],
        using client: any ChatStreaming,
        runner: (any AskAIToolRunning)? = nil
    ) -> Bool {
        guard let profile, !isStreaming,
              let index = turnRows.firstIndex(where: { $0.id == turnID }),
              !turnRows[index].isStreaming
        else { return false }
        let trimmed = question.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty || !turnRows[index].images.isEmpty || !turnRows[index].files.isEmpty else {
            return false
        }
        rerunTurn(
            at: index,
            question: trimmed,
            profile: profile,
            gpuPowerLimitW: gpuPowerLimitW,
            tools: tools,
            using: client,
            runner: runner
        )
        return true
    }

    private func rerunTurn(
        at index: Int,
        question: String,
        profile: AskAIProfile,
        gpuPowerLimitW: Int?,
        tools: [ChatTool],
        using client: any ChatStreaming,
        runner: (any AskAIToolRunning)?
    ) {
        if index + 1 < turnRows.count {
            turnRows.removeSubrange((index + 1)...)
        }
        let target = turnRows[index]
        let priorTurns = turnRows[..<index].map(\.snapshot)
        let base = Self.messages(profile: profile, history: priorTurns, question: question,
                                 images: target.images, files: target.files)
        target.resetForRerun(question: question)
        isStreaming = true
        autoCopiedTurnID = nil
        lastActivity = Date()
        startStreaming(turnID: target.id, base: base, profile: profile,
                       gpuPowerLimitW: gpuPowerLimitW, tools: tools,
                       using: client, runner: runner)
        onChange?()
    }

    /// Streams chat completion rounds, including any tool calls. Sampling
    /// parameters and `response_format` are forwarded from `profile` only when
    /// configured; if a model rejects `response_format` alongside active
    /// `tools`, the server error surfaces cleanly via `ChatStreamError`.
    private func startStreaming(
        turnID: UUID,
        base: [ChatMessage],
        profile: AskAIProfile,
        gpuPowerLimitW: Int?,
        tools: [ChatTool],
        using client: any ChatStreaming,
        runner: (any AskAIToolRunning)?
    ) {
        generation += 1
        let gen = generation
        let tools = runner == nil ? [] : tools
        let responseFormat = profile.structuredOutput.chatResponseFormat()
        streamTask = Task { [weak self] in
            var exchanges: [ChatMessage] = []
            do {
                for round in 0...Self.maxToolRounds {
                    let body = ChatCompletionBody(
                        model: profile.model,
                        messages: base + exchanges,
                        allowThinking: profile.allowThinking,
                        gpuPowerLimitW: gpuPowerLimitW,
                        tools: round < Self.maxToolRounds ? tools : [],
                        temperature: profile.temperature,
                        topP: profile.topP,
                        maxTokens: profile.maxTokens,
                        responseFormat: responseFormat
                    )
                    guard let result = try await self?.streamRound(client.stream(body), turn: turnID,
                                                                   generation: gen),
                          !result.calls.isEmpty, let runner else { break }
                    guard let messages = await self?.runTools(
                        result.calls,
                        text: result.text,
                        offeredToolNames: Set(tools.map(\.name)),
                        runner: runner,
                        turn: turnID,
                        generation: gen
                    )
                    else { return }
                    exchanges += messages
                    self?.finishRound(exchanges, turn: turnID, generation: gen)
                }
                self?.finish(turnID, generation: gen, error: nil)
            } catch {
                self?.finish(turnID, generation: gen, error: error)
            }
        }
    }

    /// Streams one completion into the turn. Returns the text it wrote and
    /// the tool calls it asked for.
    private func streamRound(
        _ stream: AsyncThrowingStream<ChatStreamEvent, Error>, turn id: UUID, generation gen: Int
    ) async throws -> (text: String, calls: [ChatToolCall]) {
        var text = ""
        var content = ""
        var reasoning = ""
        var calls: [Int: ChatToolCall] = [:]
        var lastFlush = ContinuousClock.now
        do {
            for try await event in stream {
                switch event {
                case .content(let delta):
                    content += delta
                    text += delta
                case .reasoning(let delta):
                    reasoning += delta
                case .toolCall(let delta):
                    var call = calls[delta.index] ?? ChatToolCall(id: "", name: "", arguments: "")
                    if let callID = delta.id { call.id = callID }
                    if let name = delta.name { call.name = name }
                    call.arguments += delta.arguments ?? ""
                    calls[delta.index] = call
                }
                // Batch deltas at 20 Hz so only the active Markdown tail re-renders.
                if ContinuousClock.now - lastFlush >= .milliseconds(50) {
                    append(content, reasoning, to: id, generation: gen)
                    content = ""
                    reasoning = ""
                    lastFlush = .now
                }
            }
        } catch {
            append(content, reasoning, to: id, generation: gen)
            throw error
        }
        append(content, reasoning, to: id, generation: gen)
        let ordered = calls.sorted { $0.key < $1.key }.map { _, call in
            var call = call
            if call.id.isEmpty { call.id = "call_\(UUID().uuidString.prefix(8).lowercased())" }
            return call
        }
        return (text, ordered.filter { !$0.name.isEmpty })
    }

    /// Runs one round of calls and returns the messages that record it, or
    /// nil when the answer was stopped meanwhile.
    private func runTools(_ calls: [ChatToolCall], text: String, offeredToolNames: Set<String>,
                          runner: any AskAIToolRunning,
                          turn id: UUID, generation gen: Int) async -> [ChatMessage]? {
        var messages = [ChatMessage(role: .assistant, content: text, toolCalls: calls)]
        var images: [AskAIImage] = []
        for call in calls {
            guard gen == generation, let row = turnRows.first(where: { $0.id == id }) else { return nil }
            let slot = AskAITool.activity(for: call, offeredToolNames: offeredToolNames).map { activity in
                row.activities.append(activity)
                return row.activities.count - 1
            }
            let result = await runner.run(call)
            guard gen == generation, let row = turnRows.first(where: { $0.id == id }) else { return nil }
            if let slot {
                row.activities[slot].isRunning = false
                row.activities[slot].failed = result.failed
            }
            messages.append(ChatMessage(role: .tool, content: result.text, toolCallID: call.id))
            if let image = result.image { images.append(image) }
        }
        if !images.isEmpty {
            messages.append(ChatMessage(role: .user, content: "Screenshot from capture_screen.",
                                        imageURLs: images.map(\.dataURL)))
        }
        return messages
    }

    /// Keeps the finished rounds and starts the reply after the text
    /// written so far.
    private func finishRound(_ exchanges: [ChatMessage], turn id: UUID, generation gen: Int) {
        guard gen == generation, let row = turnRows.first(where: { $0.id == id }) else { return }
        row.exchanges = exchanges
        if !row.answer.isEmpty, !row.answer.hasSuffix("\n\n") {
            row.appendAnswer("\n\n")
        }
        row.replyStart = row.answer.count
        lastActivity = Date()
    }

    func stop() {
        guard let row = turnRows.last(where: \.isStreaming) else { return }
        cancelStream()
        row.finalizeMarkdown()
        row.isStreaming = false
        row.wasStopped = true
        row.endActivities()
        isStreaming = false
        lastActivity = Date()
        onChange?()
    }

    private func cancelStream() {
        generation += 1
        streamTask?.cancel()
        streamTask = nil
    }

    private func append(_ content: String, _ reasoning: String, to id: UUID, generation gen: Int) {
        guard gen == generation, !(content.isEmpty && reasoning.isEmpty),
              let row = turnRows.first(where: { $0.id == id }) else { return }
        if !content.isEmpty {
            row.appendAnswer(content)
        }
        if !reasoning.isEmpty {
            row.reasoning += reasoning
        }
    }

    private func finish(_ id: UUID, generation gen: Int, error: Error?) {
        guard gen == generation, let row = turnRows.first(where: { $0.id == id }) else { return }
        streamTask = nil
        row.finalizeMarkdown()
        row.isStreaming = false
        row.endActivities()
        isStreaming = false
        lastActivity = Date()
        if let error {
            row.error = Self.describe(error)
            onChange?()
            return
        }
        if profile?.autoCopy == true {
            let answer = row.reply.trimmingCharacters(in: .whitespacesAndNewlines)
            if !answer.isEmpty {
                Clipboard.copy(answer)
                autoCopiedTurnID = id
            }
        }
        onChange?()
    }

    private static func describe(_ error: Error) -> String {
        if let urlError = error as? URLError {
            switch urlError.code {
            case .cannotConnectToHost, .cannotFindHost, .networkConnectionLost, .notConnectedToInternet:
                return String(localized: "askai.error.server_unreachable",
                              defaultValue: "Can't reach the \(DistributionConfig.productName()) server. Make sure it is running.",
                              comment: "Error when the chat request cannot connect to the local server")
            case .timedOut:
                return String(localized: "askai.error.timed_out",
                              defaultValue: "The server took too long to respond.",
                              comment: "Error when the chat request times out")
            default:
                break
            }
        }
        if let streamError = error as? ChatStreamError, case .http(401, _) = streamError {
            return String(localized: "askai.error.unauthorized",
                          defaultValue: "The server rejected the API key. Check Security settings.",
                          comment: "Error when the chat request is rejected with HTTP 401")
        }
        return error.localizedDescription
    }
}

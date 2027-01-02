// Ask AI pure logic: SSE line parsing, slash-command parsing, request body
// shape, tolerant preference decoding, and Ask AI voice turn detection and
// realtime event decoding.

import AppKit
@preconcurrency import AVFoundation
import Carbon.HIToolbox
import Observation
import XCTest
@testable import oMLX

final class AskAITests: XCTestCase {

    func testStreamLineParsing() throws {
        XCTAssertEqual(
            try ChatStreamLine.parse(#"data: {"choices":[{"delta":{"content":"Hi"}}]}"#),
            .delta(content: "Hi", reasoning: "")
        )
        XCTAssertEqual(
            try ChatStreamLine.parse("data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"hmm\"}}]}\r"),
            .delta(content: "", reasoning: "hmm")
        )
        XCTAssertEqual(try ChatStreamLine.parse("data: [DONE]"), .done)
        // Role preamble, server keepalive chunk, and comment keepalive carry no text.
        XCTAssertEqual(try ChatStreamLine.parse(#"data: {"choices":[{"delta":{"role":"assistant"}}]}"#), .ignore)
        XCTAssertEqual(try ChatStreamLine.parse(#"data: {"choices":[{"delta":{"content":""}}]}"#), .ignore)
        XCTAssertEqual(try ChatStreamLine.parse(": keep-alive"), .ignore)
        XCTAssertThrowsError(try ChatStreamLine.parse(#"data: {"error":{"message":"boom","type":"x"}}"#)) {
            XCTAssertEqual($0 as? ChatStreamError, .server("boom"))
        }
        XCTAssertEqual(
            ChatStreamLine.errorMessage(fromBody: Data(#"{"error":{"message":"Model not found"}}"#.utf8)),
            "Model not found"
        )
        XCTAssertEqual(
            try ChatStreamLine.parse(#"data: {"choices":[{"delta":{"tool_calls":[{"index":1,"id":"c1","type":"function","function":{"name":"web_search","arguments":"{\"query\":"}}]}}]}"#),
            .toolCalls([ChatToolCallDelta(index: 1, id: "c1", name: "web_search", arguments: #"{"query":"#)])
        )
    }

    func testSlashCommandParsing() {
        let translate = AskAIPreset(command: "gemma-translate", model: "gemma-3-12b")
        let tldr = AskAIPreset(command: "tldr", model: "qwen")
        let presets = [translate, tldr]

        XCTAssertEqual(AskAIInput.parse("/gemma-translate 오늘 주간업무 보고 있습니다.", presets: presets),
                       .preset(translate, body: "오늘 주간업무 보고 있습니다."))
        XCTAssertEqual(AskAIInput.parse("/Gemma-Translate\nline two", presets: presets),
                       .preset(translate, body: "line two"))
        XCTAssertEqual(AskAIInput.parse("/tldr", presets: presets), .preset(tldr, body: ""))
        let korean = AskAIPreset(command: "번역", model: "gemma-3-12b")
        XCTAssertEqual(AskAIInput.parse("/번역 안녕하세요?", presets: [korean]), .preset(korean, body: "안녕하세요?"))
        XCTAssertEqual(AskAIInput.suggestions(for: "/번", presets: [korean]), [korean])
        XCTAssertEqual(AskAIInput.parse("/nope hi", presets: presets), .unknownCommand("nope"))
        // A path is a question, not a command.
        XCTAssertEqual(AskAIInput.parse("/usr/bin is what?", presets: presets), .plain("/usr/bin is what?"))
        XCTAssertEqual(AskAIInput.parse("  hello ", presets: presets), .plain("hello"))

        XCTAssertEqual(AskAIInput.suggestions(for: "/", presets: presets), [translate, tldr])
        XCTAssertEqual(AskAIInput.suggestions(for: "/gem", presets: presets), [translate])
        XCTAssertEqual(AskAIInput.suggestions(for: "/gemma-translate ", presets: presets), [])
        XCTAssertEqual(AskAIInput.suggestions(for: "hi", presets: presets), [])
    }

    @MainActor
    func testRequestBodyOrdersSystemHistoryAndQuestion() throws {
        var answered = AskAIConversation.Turn(question: "q1")
        answered.answer = "a1"
        var failed = AskAIConversation.Turn(question: "q2")
        failed.error = "boom"
        let profile = AskAIProfile(model: "m", systemPrompt: " Be brief. ", allowThinking: false, autoCopy: false)
        let messages = AskAIConversation.messages(profile: profile, history: [answered, failed], question: "q3")
        XCTAssertEqual(messages.map(\.role), [.system, .user, .assistant, .user])
        XCTAssertEqual(messages.map(\.content), ["Be brief.", "q1", "a1", "q3"])

        let off = try JSONSerialization.jsonObject(
            with: ChatCompletionBody(model: "m", messages: messages, allowThinking: false).encoded()
        ) as! [String: Any]
        XCTAssertEqual(off["stream"] as? Bool, true)
        XCTAssertEqual((off["chat_template_kwargs"] as? [String: Bool])?["enable_thinking"], false)

        let on = try JSONSerialization.jsonObject(
            with: ChatCompletionBody(model: "m", messages: messages, allowThinking: true).encoded()
        ) as! [String: Any]
        XCTAssertNil(on["chat_template_kwargs"])
        XCTAssertNil(on["gpu_power_limit_w"])

        let capped = try JSONSerialization.jsonObject(
            with: ChatCompletionBody(model: "m", messages: messages, allowThinking: true,
                                     gpuPowerLimitW: 10).encoded()
        ) as! [String: Any]
        XCTAssertEqual(capped["gpu_power_limit_w"] as? Int, 10)

        let withImage = ChatMessage(role: .user, content: "What is this?", imageURLs: ["data:image/jpeg;base64,AAAA"])
        let body = try JSONSerialization.jsonObject(
            with: ChatCompletionBody(model: "vlm", messages: [withImage], allowThinking: false).encoded()
        ) as! [String: Any]
        let parts = (body["messages"] as! [[String: Any]])[0]["content"] as! [[String: Any]]
        XCTAssertEqual(parts.map { $0["type"] as? String }, ["image_url", "text"])
        XCTAssertEqual((parts[0]["image_url"] as? [String: String])?["url"], "data:image/jpeg;base64,AAAA")
        XCTAssertEqual(parts[1]["text"] as? String, "What is this?")
        XCTAssertNil(body["tools"])

        let call = ChatToolCall(id: "c1", name: "web_search", arguments: #"{"query":"mlx"}"#)
        let toolBody = try JSONSerialization.jsonObject(with: ChatCompletionBody(
            model: "m",
            messages: [ChatMessage(role: .assistant, content: "", toolCalls: [call]),
                       ChatMessage(role: .tool, content: #"{"ok":true}"#, toolCallID: "c1")],
            allowThinking: false, tools: [AskAITool.webSearch]
        ).encoded()) as! [String: Any]
        let sent = toolBody["messages"] as! [[String: Any]]
        let sentCall = (sent[0]["tool_calls"] as! [[String: Any]])[0]
        XCTAssertEqual(sentCall["id"] as? String, "c1")
        XCTAssertEqual(sentCall["type"] as? String, "function")
        XCTAssertEqual((sentCall["function"] as? [String: String])?["arguments"], #"{"query":"mlx"}"#)
        XCTAssertEqual(sent[1]["tool_call_id"] as? String, "c1")
        let function = (toolBody["tools"] as! [[String: Any]])[0]["function"] as! [String: Any]
        let parameters = function["parameters"] as! [String: Any]
        XCTAssertEqual(function["name"] as? String, "web_search")
        XCTAssertEqual(parameters["required"] as? [String], ["query"])
    }

    @MainActor
    func testConversationRunsToolCallsAndKeepsThemForFollowUps() async throws {
        let chat = ScriptedChat([
            [.content("Let me check."),
             .toolCall(ChatToolCallDelta(index: 0, id: "c1", name: "web_search", arguments: #"{"query":"#)),
             .toolCall(ChatToolCallDelta(index: 0, arguments: #""mlx"}"#))],
            [.content("Answer.")],
            [.content("Follow-up answer.")],
        ])
        let profile = AskAIProfile(model: "m", systemPrompt: "", allowThinking: false, autoCopy: false)
        let conversation = AskAIConversation()
        conversation.begin(profile: profile, command: nil)
        XCTAssertTrue(conversation.send("q1", tools: [AskAITool.webSearch], using: chat, runner: StubToolRunner()))
        try await waitUntilDone(conversation)

        let turn = try XCTUnwrap(conversation.turns.first)
        XCTAssertNil(turn.error)
        XCTAssertEqual(turn.activities, [AskAIToolActivity(kind: .search, detail: "mlx", isRunning: false)])
        XCTAssertEqual(turn.answer, "Let me check.\n\nAnswer.")
        XCTAssertEqual(turn.reply, "Answer.")
        let second = chat.bodies[1]["messages"] as! [[String: Any]]
        XCTAssertEqual(second.map { $0["role"] as? String }, ["user", "assistant", "tool"])
        XCTAssertEqual(second[1]["content"] as? String, "Let me check.")
        XCTAssertEqual(second[2]["tool_call_id"] as? String, "c1")

        // The follow-up resends the calls and results, then the final reply.
        XCTAssertTrue(conversation.send("q2", tools: [AskAITool.webSearch], using: chat, runner: StubToolRunner()))
        try await waitUntilDone(conversation)
        let third = chat.bodies[2]["messages"] as! [[String: Any]]
        XCTAssertEqual(third.map { $0["role"] as? String }, ["user", "assistant", "tool", "assistant", "user"])
        XCTAssertEqual(third[3]["content"] as? String, "Answer.")
    }

    @MainActor
    func testToolRoundsEndWithARoundWithoutTools() async throws {
        let chat = ScriptedChat([
            [.toolCall(ChatToolCallDelta(index: 0, id: "c", name: "web_search", arguments: "{}"))],
        ])
        let conversation = AskAIConversation()
        conversation.begin(profile: AskAIProfile(model: "m", systemPrompt: "", allowThinking: false,
                                                 autoCopy: false), command: nil)
        conversation.send("q", tools: [AskAITool.webSearch], using: chat, runner: StubToolRunner())
        try await waitUntilDone(conversation)
        XCTAssertEqual(chat.bodies.count, AskAIConversation.maxToolRounds + 1)
        XCTAssertNotNil(chat.bodies[AskAIConversation.maxToolRounds - 1]["tools"])
        XCTAssertNil(chat.bodies[AskAIConversation.maxToolRounds]["tools"])
    }

    func testToolPrefsDecodeAndScreenCaptureNeedsVision() throws {
        let json = #"{"defaultTools":{"enabled":true,"screenCapture":true,"readLinks":"no"}}"#
        let prefs = try JSONDecoder().decode(AskAIPrefs.self, from: Data(json.utf8))
        XCTAssertEqual(prefs.defaultProfile.tools,
                       { var t = AskAIToolPrefs(); t.enabled = true; t.screenCapture = true; return t }())
        XCTAssertEqual(AskAITool.tools(for: prefs.defaultTools, vision: false).map(\.name),
                       ["web_search", "fetch_url"])
        XCTAssertEqual(AskAITool.tools(for: prefs.defaultTools, vision: true).map(\.name),
                       ["web_search", "fetch_url", "capture_screen"])
        XCTAssertEqual(AskAITool.tools(for: AskAIToolPrefs(), vision: true), [])
    }

    func testPrefsDecodeFillsMissingKeys() throws {
        let json = #"{"enabled":true,"presets":[{"command":"tldr","model":"qwen"}]}"#
        let prefs = try JSONDecoder().decode(AskAIPrefs.self, from: Data(json.utf8))
        XCTAssertTrue(prefs.enabled)
        XCTAssertEqual(prefs.hotKey, .optionSpace)
        XCTAssertEqual(prefs.newConversationAfter, 300)
        XCTAssertNil(prefs.panelPosition)
        XCTAssertEqual(prefs.panelWidth, AskAIPrefs.defaultPanelWidth)
        XCTAssertEqual(prefs.presets.first?.command, "tldr")
        XCTAssertEqual(prefs.presets.first?.allowThinking, false)
        XCTAssertFalse(prefs.gpuPowerLimitEnabled)
        XCTAssertFalse(prefs.sendOnEnter)
        XCTAssertNil(prefs.requestGPUPowerLimit)
        XCTAssertEqual(prefs.talk, TalkPrefs())
    }

    func testSavedPrefsWithoutAServerChoiceUseThisMac() throws {
        // Settings saved before "another server" existed must keep talking to this Mac.
        let old = try JSONDecoder().decode(AskAIPrefs.self, from: Data(#"{"enabled":true}"#.utf8))
        XCTAssertEqual(old.serverMode, .thisMac)

        var chosen = AskAIPrefs()
        chosen.serverMode = .remote
        chosen.remoteAddress = "studio.local:8000"
        let roundTrip = try JSONDecoder().decode(AskAIPrefs.self, from: JSONEncoder().encode(chosen))
        XCTAssertEqual(roundTrip.serverMode, .remote)
        XCTAssertEqual(roundTrip.remoteAddress, "studio.local:8000")
    }

    func testRemoteAddressParsing() throws {
        func parse(_ text: String) -> AskAIEndpoint? {
            AskAIEndpoint(remoteAddress: text, apiKey: nil)
        }
        let bare = try XCTUnwrap(parse("studio.local"))
        XCTAssertEqual([bare.scheme, bare.host], ["http", "studio.local"])
        XCTAssertEqual(bare.port, AskAIEndpoint.defaultPort)

        let withPort = try XCTUnwrap(parse("  studio.local:9000/ "))
        XCTAssertEqual([withPort.scheme, withPort.host], ["http", "studio.local"])
        XCTAssertEqual(withPort.port, 9000)

        // https without a port is the TLS default, not oMLX's 8000, and the voice socket uses wss.
        let secure = try XCTUnwrap(parse("https://omlx.example.com"))
        XCTAssertEqual(secure.port, AskAIEndpoint.defaultSecurePort)
        XCTAssertEqual(secure.webSocketURL(path: "/v1/realtime")?.absoluteString,
                       "wss://omlx.example.com:443/v1/realtime")

        let ipv6 = try XCTUnwrap(parse("[::1]:8000"))
        XCTAssertEqual(ipv6.host, "::1")
        XCTAssertEqual(ipv6.httpURL(path: "/v1/models")?.absoluteString, "http://[::1]:8000/v1/models")

        // Nothing that cannot be reached as an oMLX server: no address, another protocol, or a path.
        for text in ["", "   ", "ftp://studio.local", "http://studio.local/v1", "http://"] {
            XCTAssertNil(parse(text), "\(text) should not parse")
        }

        // A blank key means no key.
        XCTAssertNil(AskAIEndpoint(remoteAddress: "studio.local", apiKey: "  ")?.apiKey)
        XCTAssertEqual(AskAIEndpoint(remoteAddress: "studio.local", apiKey: " sk-x \n")?.apiKey, "sk-x")
    }

    func testEndpointFollowsTheServerChoice() throws {
        let local = AppConfig(bindAddress: "0.0.0.0", port: 8123, apiKey: "local-key",
                              basePath: "/tmp/omlx-test", modelDir: "/tmp/omlx-test/models",
                              hfEndpoint: "")
        var prefs = AskAIPrefs()

        // This Mac: the app's own server and key, whatever the remote fields hold.
        prefs.remoteAddress = "studio.local"
        let here = try XCTUnwrap(prefs.endpoint(local: local, remoteKey: "remote-key"))
        XCTAssertFalse(here.isRemote)
        XCTAssertEqual(here.apiKey, "local-key")
        XCTAssertEqual(here.httpURL(path: "/v1/chat/completions")?.absoluteString,
                       "http://127.0.0.1:8123/v1/chat/completions")

        // Another server: its address and its own key; the local key must not leak to it.
        prefs.serverMode = .remote
        let there = try XCTUnwrap(prefs.endpoint(local: local, remoteKey: "remote-key"))
        XCTAssertTrue(there.isRemote)
        XCTAssertEqual(there.apiKey, "remote-key")
        XCTAssertEqual(there.httpURL(path: "/v1/web/search")?.absoluteString,
                       "http://studio.local:8000/v1/web/search")
        XCTAssertEqual(there.webSocketURL(path: "/v1/realtime")?.absoluteString,
                       "ws://studio.local:8000/v1/realtime")

        // No address yet: nothing to send to, rather than falling back to this Mac.
        prefs.remoteAddress = ""
        XCTAssertNil(prefs.endpoint(local: local, remoteKey: "remote-key"))
    }

    func testGPUPowerLimitIsClampedToTheServerRange() throws {
        let json = #"{"gpuPowerLimitEnabled":true,"gpuPowerLimitWatts":1}"#
        var prefs = try JSONDecoder().decode(AskAIPrefs.self, from: Data(json.utf8))
        XCTAssertEqual(prefs.requestGPUPowerLimit, 2)
        prefs.gpuPowerLimitWatts = 12
        XCTAssertEqual(prefs.requestGPUPowerLimit, 12)
        prefs.gpuPowerLimitEnabled = false
        XCTAssertNil(prefs.requestGPUPowerLimit)
    }

    func testPrefsDecodeKeepsGoodFieldsWhenOthersAreMalformed() throws {
        let json = #"""
        {"enabled":true,"hotKey":{"keyCode":49},"panelPosition":"left","gpuPowerLimitWatts":"ten",
         "sendOnEnter":true,
         "presets":[{"id":"not-a-uuid","command":"tldr","model":"qwen"},{"command":7},
                    {"command":"번역","model":"gemma"}],
         "talk":{"enabled":true,"hotKey":7,"model":"lfm3","voice":["ethan"],"speechSpeed":9}}
        """#
        let prefs = try JSONDecoder().decode(AskAIPrefs.self, from: Data(json.utf8))
        XCTAssertTrue(prefs.enabled)
        XCTAssertEqual(prefs.hotKey, .optionSpace)
        XCTAssertNil(prefs.panelPosition)
        XCTAssertEqual(prefs.gpuPowerLimitWatts, 10)
        XCTAssertTrue(prefs.sendOnEnter)
        XCTAssertEqual(prefs.presets.map(\.command), ["tldr", "", "번역"])
        XCTAssertTrue(prefs.talk.enabled)
        XCTAssertEqual(prefs.talk.hotKey, .optionShiftSpace)
        XCTAssertEqual(prefs.talk.model, "lfm3")
        XCTAssertEqual(prefs.talk.voice, "")
        XCTAssertEqual(prefs.talk.speechSpeed, 2.0)
    }

    @MainActor
    func testStoreBacksUpUnreadableFile() throws {
        let dir = FileManager.default.temporaryDirectory
            .appending(path: "AskAITests-\(UUID().uuidString)", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let url = dir.appending(path: "ask-ai.json", directoryHint: .notDirectory)
        try Data("{broken".utf8).write(to: url)

        let store = AskAIStore(url: url)
        XCTAssertFalse(store.prefs.enabled)
        XCTAssertEqual(try Data(contentsOf: url.appendingPathExtension("bak")), Data("{broken".utf8))
    }

    func testHotKeyRejectsEditingShortcuts() {
        func combo(_ flags: NSEvent.ModifierFlags, _ key: Int, _ chars: String) -> HotKeyCombo? {
            let event = NSEvent.keyEvent(
                with: .keyDown, location: .zero, modifierFlags: flags, timestamp: 0,
                windowNumber: 0, context: nil, characters: chars,
                charactersIgnoringModifiers: chars, isARepeat: false, keyCode: UInt16(key)
            )
            return event.flatMap(HotKeyCombo.init(event:))
        }
        XCTAssertNil(combo(.command, kVK_ANSI_V, "v"))
        XCTAssertNil(combo([.command, .shift], kVK_ANSI_Z, "z"))
        XCTAssertNil(combo([], kVK_ANSI_A, "a"))
        XCTAssertEqual(combo(.command, kVK_Space, " ")?.displayString, "⌘Space")
        XCTAssertEqual(combo([.option, .command], kVK_ANSI_K, "k")?.displayString, "⌥⌘K")
        XCTAssertEqual(combo([], kVK_F5, "")?.displayString, "F5")
    }

    func testPromptPreviewSkipsBlankLinesAndCaps() {
        let long = String(repeating: "x", count: 500)
        let preset = AskAIPreset(systemPrompt: "\n\n  # Role\n" + long)
        XCTAssertEqual(preset.promptPreview, "# Role")
        XCTAssertEqual(AskAIPreset(systemPrompt: long + "\nmore").promptPreview.count, 120)
    }

    func testPresetValidation() {
        let existing = AskAIPreset(command: "tldr", model: "m")
        func check(_ command: String, model: String = "m") -> AskAIPresetValidation? {
            AskAIPresetValidation.check(AskAIPreset(command: command, model: model), among: [existing])
        }
        XCTAssertNil(check("gemma-translate_2"))
        XCTAssertNil(check("번역"))
        XCTAssertNil(check("翻訳"))
        XCTAssertEqual(check(""), .emptyCommand)
        XCTAssertEqual(check("Bad"), .invalidCommand)
        XCTAssertEqual(check("-x"), .invalidCommand)
        XCTAssertEqual(check("a b"), .invalidCommand)
        XCTAssertEqual(check("tldr"), .duplicateCommand)
        XCTAssertEqual(check("new", model: ""), .missingModel)
    }

    func testVoiceActivityDetectorTurns() {
        func feed(_ vad: inout VoiceActivityDetector, _ level: Double, frames: Int,
                  replying: Bool = false) -> [VoiceActivityDetector.Event] {
            (0..<frames).compactMap { _ in vad.process(level: level, assistantSpeaking: replying) }
        }
        var vad = VoiceActivityDetector()
        XCTAssertEqual(feed(&vad, -70, frames: 200), [])
        // A 100 ms click starts speech but is too short to be a turn.
        XCTAssertEqual(feed(&vad, -30, frames: 5), [.speechStarted])
        XCTAssertEqual(feed(&vad, -70, frames: 40), [.discarded])
        // 400 ms of speech ends the turn after the end silence.
        let silenceFrames = VoiceActivityDetector.endSilenceMs / VoiceActivityDetector.frameMs
        XCTAssertEqual(feed(&vad, -30, frames: 20), [.speechStarted])
        XCTAssertEqual(feed(&vad, -70, frames: silenceFrames - 1), [])
        XCTAssertEqual(feed(&vad, -70, frames: 1), [.speechEnded])

        // Over the reply, a level that starts a turn in silence does not interrupt.
        var noisy = VoiceActivityDetector()
        _ = feed(&noisy, -50, frames: 200)
        var silent = noisy
        XCTAssertEqual(feed(&silent, -36, frames: 3), [.speechStarted])
        XCTAssertEqual(feed(&noisy, -36, frames: 15, replying: true), [])
        XCTAssertEqual(feed(&noisy, -20, frames: 9, replying: true), [])
        XCTAssertEqual(feed(&noisy, -20, frames: 1, replying: true), [.interrupted])
    }

    func testRealtimeEventDecoding() {
        func decode(_ json: String) -> RealtimeVoiceEvent? { RealtimeVoiceEvent.decode(json) }
        XCTAssertEqual(decode(#"{"type":"session.created","session":{}}"#),
                       .sessionCreated(instructions: "", capabilities: RealtimeVoiceCapabilities()))
        XCTAssertEqual(
            decode(#"{"type":"session.created","session":{"instructions":"Speak briefly.","capabilities":{"input_image":true,"tools":true}}}"#),
            .sessionCreated(instructions: "Speak briefly.",
                            capabilities: RealtimeVoiceCapabilities(inputImage: true, tools: true))
        )
        XCTAssertEqual(
            decode(#"{"type":"response.function_call_arguments.done","response_id":"resp_1","call_id":"call_1","name":"web_search","arguments":"{\"query\":\"mlx\"}"}"#),
            .functionCall(callID: "call_1", name: "web_search", arguments: #"{"query":"mlx"}"#, responseID: "resp_1")
        )
        // The function call item itself is not a reply to play.
        XCTAssertNil(decode(#"{"type":"response.output_item.added","item":{"id":"item_2","type":"function_call"}}"#))
        XCTAssertEqual(decode(#"{"type":"response.output_item.added","response_id":"resp_1","item":{"id":"item_1"}}"#),
                       .responseStarted(itemID: "item_1", responseID: "resp_1"))
        XCTAssertEqual(decode(#"{"type":"response.output_audio.delta","item_id":"item_1","delta":"AAEC"}"#),
                       .audio(itemID: "item_1", pcm: Data([0, 1, 2])))
        XCTAssertEqual(decode(#"{"type":"response.output_audio_transcript.delta","item_id":"item_1","delta":"Hi"}"#),
                       .transcript(itemID: "item_1", text: "Hi"))
        XCTAssertEqual(decode(#"{"type":"response.done","response":{"status":"cancelled","output":[{"id":"item_1"}]}}"#),
                       .responseDone(itemID: "item_1", status: "cancelled"))
        XCTAssertEqual(decode(#"{"type":"error","error":{"code":"session_limit","message":"busy"}}"#),
                       .error(code: "session_limit", message: "busy"))
        XCTAssertNil(decode(#"{"type":"response.created","response":{}}"#))
        XCTAssertNil(decode("not json"))
    }

    func testMicrophoneTapBlockRunsOnAnAudioThread() throws {
        let format = try XCTUnwrap(AVAudioFormat(standardFormatWithSampleRate: 48000, channels: 1))
        let frames = expectation(description: "20 ms frames at 24 kHz")
        frames.expectedFulfillmentCount = 5
        frames.assertForOverFulfill = false
        let tap = try XCTUnwrap(MicrophoneTap(input: format) { data, _ in
            if data.count == MicrophoneTap.frameSamples * 2 { frames.fulfill() }
        })
        // 200 ms in; resampler latency holds back part of the first call.
        let buffer = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 9600))
        buffer.frameLength = 9600
        nonisolated(unsafe) let block = VoiceAudioEngine.tapBlock(for: tap)
        DispatchQueue.global().async { block(buffer, AVAudioTime(sampleTime: 0, atRate: 48000)) }
        wait(for: [frames], timeout: 5)
    }

    func testReplyPacingSizesTheNextStartBuffer() {
        XCTAssertNil(ReplyPacing().startBuffer(sampleRate: 24000, speed: 1))
        // Faster than real time keeps the shortest start.
        var fast = ReplyPacing()
        for step in 0..<10 { fast.add(seconds: 0.08, at: Double(step) * 0.04, speed: 1) }
        XCTAssertEqual(fast.startBuffer(sampleRate: 24000, speed: 1), ReplyPacing.minimumStartBuffer)
        // Each 0.5 s chunk lands 0.25 s after the audio before it ran out.
        var slow = ReplyPacing()
        slow.add(seconds: 0.25, at: 0, speed: 1)
        for step in 1...3 { slow.add(seconds: 0.5, at: Double(step) * 0.5, speed: 1) }
        XCTAssertEqual(slow.startBuffer(sampleRate: 24000, speed: 1), 7500)
        // Faster playback needs more lead, bounded by the cap.
        XCTAssertEqual(slow.startBuffer(sampleRate: 24000, speed: 4), ReplyPacing.maximumStartBuffer)
    }

    func testCaptionFollowsPlayback() {
        func caption(_ text: String, played: Double, received: Double, done: Bool = true) -> String {
            TalkAIController.caption(text, played: played, received: received, done: done,
                                     secondsPerChar: TalkAIController.defaultSecondsPerChar(text))
        }
        let text = "The capital of France is Paris."
        XCTAssertEqual(caption(text, played: 0, received: 3), "")
        // A third of the audio shows a third of the text, finishing the word.
        XCTAssertEqual(caption(text, played: 1, received: 3), "The capital")
        XCTAssertEqual(caption(text, played: 3, received: 3), text)
        // Before the reply is done, text that arrived early waits for its estimated speech time.
        XCTAssertEqual(caption(text, played: 0.3, received: 0.5, done: false), "The capital")
        XCTAssertEqual(caption("프랑스의 수도는 파리입니다", played: 1.5, received: 4), "프랑스의 수도는")
        XCTAssertEqual(caption("フランスの首都はパリです", played: 1, received: 4), "フラン")
    }

    func testCaptionLinesBreakAtSentenceEnds() {
        func lines(_ text: String) -> [String] { TalkAIController.captionLines(text) }
        XCTAssertEqual(lines("Hi there.\nHow are you? I'm fine"), ["Hi there.", "How are you?", "I'm fine"])
        XCTAssertEqual(lines("Well... it costs 3.5 dollars."), ["Well... it costs 3.5 dollars."])
        XCTAssertEqual(lines("One. Two. Three. Four"), ["Two.", "Three.", "Four"])
        XCTAssertEqual(lines("He said \"Wow!\" Then left."), ["He said \"Wow!\"", "Then left."])
        XCTAssertEqual(lines("안녕하세요.반가워요"), ["안녕하세요.반가워요"])
        XCTAssertEqual(lines("こんにちは。元気？うん"), ["こんにちは。", "元気？", "うん"])
    }

    func testForcedTurnEndTakesTheSoundAsBackground() {
        var vad = VoiceActivityDetector()
        for _ in 0..<200 { _ = vad.process(level: -70, assistantSpeaking: false) }
        // A fan starts while the user talks, so the turn never ends on its own.
        var events: [VoiceActivityDetector.Event] = []
        for _ in 0..<100 { vad.process(level: -35, assistantSpeaking: false).map { events.append($0) } }
        XCTAssertEqual(events, [.speechStarted])
        vad.forceEnd()
        XCTAssertFalse(vad.isSpeaking)
        // The same fan over the reply does not interrupt it.
        for _ in 0..<100 { XCTAssertNil(vad.process(level: -35, assistantSpeaking: true)) }

        // Space pressed by mistake mid-sentence: the pauses between words keep the floor low.
        var talking = VoiceActivityDetector()
        for _ in 0..<200 { _ = talking.process(level: -70, assistantSpeaking: false) }
        for frame in 0..<100 { _ = talking.process(level: frame % 25 < 15 ? -25 : -70, assistantSpeaking: false) }
        XCTAssertTrue(talking.isSpeaking)
        talking.forceEnd()
        XCTAssertLessThan(talking.noiseFloor, -60)
        let next = (0..<3).compactMap { _ in talking.process(level: -30, assistantSpeaking: false) }
        XCTAssertEqual(next, [.speechStarted])
    }

    func testReplyEchoDoesNotRaiseTheNoiseFloor() {
        var vad = VoiceActivityDetector()
        for _ in 0..<200 { _ = vad.process(level: -70, assistantSpeaking: false) }
        // Five seconds of leftover echo under the interrupt threshold.
        for _ in 0..<250 { XCTAssertNil(vad.process(level: -50, assistantSpeaking: true)) }
        XCTAssertLessThan(vad.noiseFloor, -65)
        // Quiet speech right after the reply still opens a turn.
        let next = (0..<3).compactMap { _ in vad.process(level: -42, assistantSpeaking: false) }
        XCTAssertEqual(next, [.speechStarted])
    }

    func testPromptPlaceholdersFill() throws {
        var reads = 0
        var context = PromptContext()
        context.now = try XCTUnwrap(ISO8601DateFormatter().date(from: "2026-10-30T05:05:09Z"))
        context.timeZone = try XCTUnwrap(TimeZone(identifier: "Asia/Seoul"))
        context.language = "ko-KR"
        context.app = "Safari"
        context.model = "qwen"
        context.readClipboard = { reads += 1; return String(repeating: "x", count: 5000) }

        let filled = PromptPlaceholders.fill(
            #"{weekday}, {datetime} ({timezone}) {date} {time} {language} {app} {model} {"a": 1} {unknown}"#,
            context: context)
        XCTAssertEqual(filled, #"Friday, 2026-10-30 14:05:09 (Asia/Seoul (UTC+09:00)) 2026-10-30 14:05:09 Korean (ko-KR) Safari qwen {"a": 1} {unknown}"#)
        XCTAssertEqual(reads, 0)
        XCTAssertEqual(PromptPlaceholders.fill("{clipboard}", context: context).count, PromptPlaceholders.clipboardLimit)
        XCTAssertEqual(reads, 1)
    }

    @MainActor
    func testConversationFillsThePromptOnce() throws {
        var first = PromptContext()
        first.now = Date(timeIntervalSince1970: 0)
        first.timeZone = try XCTUnwrap(TimeZone(identifier: "UTC"))
        var later = first
        later.now = Date(timeIntervalSince1970: 3600)
        let profile = AskAIProfile(model: "m", systemPrompt: "Now {time}", allowThinking: false, autoCopy: false)

        let conversation = AskAIConversation()
        conversation.begin(profile: profile, command: nil, context: first)
        XCTAssertEqual(conversation.profile?.systemPrompt, "Now 00:00:00")
        // A follow-up keeps the prompt text, so the server's prefix cache matches.
        conversation.updateProfile(profile, context: later)
        XCTAssertEqual(conversation.profile?.systemPrompt, "Now 00:00:00")
        var edited = profile
        edited.systemPrompt = "At {time}"
        conversation.updateProfile(edited, context: later)
        XCTAssertEqual(conversation.profile?.systemPrompt, "At 01:00:00")
    }

    func testVoiceInstructionsPutTheModelPromptFirst() throws {
        let json = #"""
        {"model":"omni","systemPrompt":"Today is {weekday}.","modelPrompts":{"lfm":"Be calm."},
         "gpuPowerLimitEnabled":true,"gpuPowerLimitWatts":1,"tools":{"enabled":true}}
        """#
        var talk = try JSONDecoder().decode(TalkPrefs.self, from: Data(json.utf8))
        var context = PromptContext()
        context.now = Date(timeIntervalSince1970: 0)
        context.timeZone = try XCTUnwrap(TimeZone(identifier: "UTC"))
        XCTAssertEqual(talk.instructions(modelDefault: "Speak briefly.", context: context),
                       "Speak briefly.\n\nToday is Thursday.")
        // An edited model prompt replaces the server's default for that model only.
        talk.model = "lfm"
        XCTAssertEqual(talk.instructions(modelDefault: "", context: context), "Be calm.\n\nToday is Thursday.")
        talk.modelPrompts["lfm"] = ""
        talk.systemPrompt = ""
        XCTAssertEqual(talk.instructions(modelDefault: "Speak briefly.", context: context), "")
        XCTAssertEqual(talk.requestGPUPowerLimit, 2)
        XCTAssertTrue(talk.tools.enabled)

        let tools = AskAITool.realtimeTools([AskAITool.webSearch, AskAITool.captureScreen])
        XCTAssertEqual(tools.map { $0["name"] as? String }, ["web_search", "capture_screen"])
        let search = try XCTUnwrap(tools[0]["parameters"] as? [String: Any])
        XCTAssertEqual(search["required"] as? [String], ["query"])
        XCTAssertEqual((tools[1]["parameters"] as? [String: Any])?["required"] as? [String], [])
    }

    func testEmptyPromptsGetTheDefaultOnce() throws {
        let old = #"{"defaultSystemPrompt":"","talk":{"systemPrompt":""}}"#
        let migrated = try JSONDecoder().decode(AskAIPrefs.self, from: Data(old.utf8))
        XCTAssertEqual(migrated.defaultSystemPrompt, AskAIPrefs.defaultPrompt)
        XCTAssertEqual(migrated.talk.systemPrompt, TalkPrefs.defaultPrompt)
        // Cleared after the default arrived: stays empty.
        let cleared = #"{"defaultSystemPrompt":"","talk":{"systemPrompt":""},"promptDefaultsApplied":true}"#
        let kept = try JSONDecoder().decode(AskAIPrefs.self, from: Data(cleared.utf8))
        XCTAssertEqual(kept.defaultSystemPrompt, "")
        XCTAssertEqual(kept.talk.systemPrompt, "")
    }

    @MainActor
    func testRetryRemovesFailedTurnAndResendsQuestionAndImages() async throws {
        let chat = FailingOnceChat(
            error: ChatStreamError.server("Server overloaded — please retry"),
            reply: [.content("Recovered answer.")]
        )
        let profile = AskAIProfile(model: "vlm", systemPrompt: "", allowThinking: false, autoCopy: false)
        let conversation = AskAIConversation()
        conversation.begin(profile: profile, command: nil)

        // Create a tiny valid 1x1 JPEG image for attachment roundtrip.
        let rep = try XCTUnwrap(NSBitmapImageRep(
            bitmapDataPlanes: nil,
            pixelsWide: 2,
            pixelsHigh: 2,
            bitsPerSample: 8,
            samplesPerPixel: 4,
            hasAlpha: true,
            isPlanar: false,
            colorSpaceName: .deviceRGB,
            bytesPerRow: 0,
            bitsPerPixel: 0
        ))
        let pngData = try XCTUnwrap(rep.representation(using: .png, properties: [:]))
        let madeImage = await AskAIImage.make(from: .data(pngData))
        let image = try XCTUnwrap(madeImage)

        XCTAssertTrue(conversation.send("Describe this image", images: [image], using: chat))
        try await waitUntilDone(conversation)

        let failedTurn = try XCTUnwrap(conversation.turns.first)
        XCTAssertNotNil(failedTurn.error)
        XCTAssertEqual(failedTurn.question, "Describe this image")
        XCTAssertEqual(failedTurn.images, [image])

        // Retrying removes the failed turn and resends the exact prompt + image.
        XCTAssertTrue(conversation.retry(failedTurn.id, using: chat))
        try await waitUntilDone(conversation)

        XCTAssertEqual(conversation.turns.count, 1)
        let retried = try XCTUnwrap(conversation.turns.first)
        XCTAssertNotEqual(retried.id, failedTurn.id)
        XCTAssertNil(retried.error)
        XCTAssertEqual(retried.question, "Describe this image")
        XCTAssertEqual(retried.images, [image])
        XCTAssertEqual(retried.reply, "Recovered answer.")
        XCTAssertEqual(chat.bodies.count, 2)

        // Retrying a succeeded turn returns false and leaves turns untouched.
        XCTAssertFalse(conversation.retry(retried.id, using: chat))
        XCTAssertEqual(conversation.turns.count, 1)
    }

    func testChatCompletionBodyEncodesFileParts() throws {
        let file = AskAIFile(
            filename: "architecture.pdf",
            mimeType: "application/pdf",
            data: Data("pdf-bytes".utf8)
        )
        let msg = ChatMessage(
            role: .user,
            content: "Summarize this report",
            files: [file.chatAttachment]
        )
        let body = try JSONSerialization.jsonObject(
            with: ChatCompletionBody(model: "qwen", messages: [msg], allowThinking: false).encoded()
        ) as! [String: Any]
        let parts = (body["messages"] as! [[String: Any]])[0]["content"] as! [[String: Any]]
        XCTAssertEqual(parts.map { $0["type"] as? String }, ["file", "text"])
        let filePart = try XCTUnwrap(parts[0]["file"] as? [String: String])
        XCTAssertEqual(filePart["filename"], "architecture.pdf")
        XCTAssertEqual(filePart["mime_type"], "application/pdf")
        XCTAssertEqual(filePart["file_data"], Data("pdf-bytes".utf8).base64EncodedString())
        XCTAssertEqual(parts[1]["text"] as? String, "Summarize this report")
    }

    func testAskAIFileValidationAndSizeCap() throws {
        let dir = FileManager.default.temporaryDirectory
            .appending(path: "AskAIFileTests-\(UUID().uuidString)", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let swiftURL = dir.appending(path: "AskAIConversation.swift", directoryHint: .notDirectory)
        try Data("struct Demo {}".utf8).write(to: swiftURL)
        XCTAssertTrue(AskAIFile.isSupported(url: swiftURL))
        XCTAssertEqual(AskAIFile.kind(for: swiftURL.lastPathComponent), .code)

        let pdfURL = dir.appending(path: "architecture.pdf", directoryHint: .notDirectory)
        try Data("%PDF-1.4".utf8).write(to: pdfURL)
        XCTAssertTrue(AskAIFile.isSupported(url: pdfURL))
        XCTAssertEqual(AskAIFile.kind(for: pdfURL.lastPathComponent), .document)
        XCTAssertEqual(AskAIFile.mimeType(for: pdfURL), "application/pdf")

        let xlsxURL = dir.appending(path: "sheet.xlsx", directoryHint: .notDirectory)
        try Data("xlsx".utf8).write(to: xlsxURL)
        XCTAssertFalse(AskAIFile.isSupported(url: xlsxURL))

        let loaded = try AskAIFile.loadSync(from: swiftURL, maxBytes: 1024).get()
        XCTAssertEqual(loaded.filename, "AskAIConversation.swift")
        XCTAssertEqual(loaded.byteCount, "struct Demo {}".utf8.count)

        let tooLarge = AskAIFile.loadSync(from: swiftURL, maxBytes: 4)
        XCTAssertEqual(tooLarge, .failure(.tooLarge(filename: "AskAIConversation.swift", maxMB: 1)))
    }

    @MainActor
    func testConversationRegenerateReplacesCompletedAndStoppedTurnsWithNewModel() async throws {
        let chat = ScriptedChat([
            [.content("First answer.")],
            [.content("Regenerated with stronger model.")],
        ])
        let profile = AskAIProfile(model: "small-model", systemPrompt: "", allowThinking: false, autoCopy: false)
        let conversation = AskAIConversation()
        conversation.begin(profile: profile, command: nil)

        let file = AskAIFile(filename: "notes.md", mimeType: "text/markdown", data: Data("# Notes".utf8))
        XCTAssertTrue(conversation.send("Summarize", files: [file], using: chat))
        try await waitUntilDone(conversation)

        let turnID = try XCTUnwrap(conversation.turns.first?.id)
        XCTAssertEqual(conversation.turns.first?.reply, "First answer.")
        XCTAssertEqual(chat.bodies[0]["model"] as? String, "small-model")

        // Switch model inline and regenerate the completed turn.
        conversation.updateModel("large-model")
        XCTAssertTrue(conversation.regenerate(turnID, using: chat))
        try await waitUntilDone(conversation)

        XCTAssertEqual(conversation.turns.count, 1)
        let updated = try XCTUnwrap(conversation.turns.first)
        XCTAssertEqual(updated.id, turnID)
        XCTAssertEqual(updated.reply, "Regenerated with stronger model.")
        XCTAssertEqual(updated.files, [file])
        XCTAssertEqual(chat.bodies[1]["model"] as? String, "large-model")

        let sentMessages = chat.bodies[1]["messages"] as! [[String: Any]]
        let parts = sentMessages[0]["content"] as! [[String: Any]]
        XCTAssertEqual(parts.map { $0["type"] as? String }, ["file", "text"])
    }

    @MainActor
    func testHistoryStorePersistsRestoresAndIdleResetArchives() async throws {
        let dir = FileManager.default.temporaryDirectory
            .appending(path: "AskAIHistoryTests-\(UUID().uuidString)", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let prefsURL = dir.appending(path: "ask-ai.json", directoryHint: .notDirectory)
        let historyURL = dir.appending(path: "ask-ai-history.json", directoryHint: .notDirectory)
        let store = AskAIStore(url: prefsURL)
        store.prefs.newConversationAfter = 300
        let historyStore = AskAIHistoryStore(url: historyURL)
        let controller = AskAIController(store: store, historyStore: historyStore)

        let chat = ScriptedChat([[.content("Prefix cache uses 256-token blocks.")]])
        let profile = AskAIProfile(model: "Qwen3-30B-A3B-4bit", systemPrompt: "", allowThinking: false, autoCopy: false)
        controller.conversation.begin(profile: profile, command: nil)
        XCTAssertTrue(controller.conversation.send("Explain caching", using: chat))
        try await waitUntilDone(controller.conversation)

        let threadID = controller.conversation.id
        // Idle timeout resets active panel but preserves thread in history.
        controller.applyIdleResetIfNeeded(now: Date().addingTimeInterval(600))
        XCTAssertTrue(controller.conversation.isEmpty)
        XCTAssertEqual(historyStore.threads.count, 1)
        XCTAssertEqual(historyStore.threads.first?.id, threadID)
        XCTAssertEqual(historyStore.threads.first?.title, "Explain caching")

        // Flush and reload from disk to verify persistence across app restarts.
        historyStore.flush()
        let reloaded = AskAIHistoryStore(url: historyURL)
        XCTAssertFalse(reloaded.hasLoaded)
        XCTAssertTrue(reloaded.threads.isEmpty)
        await reloaded.loadIfNeeded()
        XCTAssertTrue(reloaded.hasLoaded)
        XCTAssertEqual(reloaded.threads.count, 1)
        XCTAssertEqual(reloaded.threads.first?.turns.first?.answer, "Prefix cache uses 256-token blocks.")

        // Selecting a thread restores its full transcript.
        controller.selectHistoryThread(threadID)
        XCTAssertEqual(controller.conversation.id, threadID)
        XCTAssertEqual(controller.conversation.turns.first?.reply, "Prefix cache uses 256-token blocks.")

        // With "Never" selected, idle time does not reset the active conversation.
        store.prefs.newConversationAfter = AskAIPrefs.neverResetInterval
        controller.applyIdleResetIfNeeded(now: Date().addingTimeInterval(3600))
        XCTAssertFalse(controller.conversation.isEmpty)
        XCTAssertEqual(controller.conversation.id, threadID)

        // Deleting removes the thread from history.
        controller.deleteHistoryThread(threadID)
        XCTAssertTrue(historyStore.threads.isEmpty)
    }

    @MainActor
    func testHistoryStoreMigratesLegacyJSONAndBacksUpUnreadableFile() async throws {
        let dir = FileManager.default.temporaryDirectory
            .appending(path: "AskAIHistoryMigration-\(UUID().uuidString)", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let historyURL = dir.appending(path: "ask-ai-history.json", directoryHint: .notDirectory)
        let image = try await makeTestAskAIImage()
        let fileData = Data(repeating: 0x42, count: 4096)
        let file = AskAIFile(filename: "quarterly-report.pdf", mimeType: "application/pdf", data: fileData)
        let profile = AskAIProfile(model: "Qwen3-VL-32B", systemPrompt: "", allowThinking: false, autoCopy: false)
        let threadID = UUID()
        let legacyThread = AskAIHistoryThread(
            id: threadID,
            title: "Legacy report review",
            createdAt: Date().addingTimeInterval(-120),
            updatedAt: Date().addingTimeInterval(-60),
            profile: profile,
            command: nil,
            turns: [
                AskAIHistoryTurn(
                    id: UUID(),
                    question: "Summarize the attached chart",
                    images: [AskAIHistoryImage(id: image.id, jpegData: image.jpegData)],
                    files: [file],
                    answer: "Revenue grew 24% year over year."
                ),
            ]
        )

        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        encoder.dateEncodingStrategy = .iso8601
        try encoder.encode([legacyThread]).write(to: historyURL, options: [.atomic])

        // Init must be lazy and perform zero disk I/O.
        let store = AskAIHistoryStore(url: historyURL)
        XCTAssertFalse(store.hasLoaded)
        XCTAssertTrue(store.threads.isEmpty)
        XCTAssertTrue(FileManager.default.fileExists(atPath: historyURL.path))

        await store.loadIfNeeded()
        XCTAssertTrue(store.hasLoaded)
        XCTAssertEqual(store.threads.count, 1)
        XCTAssertFalse(FileManager.default.fileExists(atPath: historyURL.path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: historyURL.appendingPathExtension("migrated").path))

        // Search parity works across title, modelName, question, answer, and filename without loading blobs.
        let summary = try XCTUnwrap(store.threads.first)
        XCTAssertTrue(summary.matches(query: "Legacy report"))
        XCTAssertTrue(summary.matches(query: "Qwen3-VL"))
        XCTAssertTrue(summary.matches(query: "attached chart"))
        XCTAssertTrue(summary.matches(query: "Revenue grew"))
        XCTAssertTrue(summary.matches(query: "quarterly-report.pdf"))
        XCTAssertFalse(summary.matches(query: "nonexistent-token"))
        XCTAssertEqual(summary.turns.first?.files.first?.data.count, 0)
        XCTAssertEqual(summary.turns.first?.images.first?.jpegData.count, 0)

        // Raw binary blobs exist on disk without base64 inflation.
        let imageBlobURL = store.persistence.blobsDirectoryURL.appending(path: "\(image.id.uuidString).jpg", directoryHint: .notDirectory)
        let fileBlobURL = store.persistence.blobsDirectoryURL.appending(path: "\(file.id.uuidString).bin", directoryHint: .notDirectory)
        XCTAssertEqual(try Data(contentsOf: imageBlobURL), image.jpegData)
        XCTAssertEqual(try Data(contentsOf: fileBlobURL), fileData)

        // Thread JSON is compact and omits inline base64 payloads.
        let threadFileURL = store.persistence.threadsDirectoryURL.appending(path: "\(threadID.uuidString).json", directoryHint: .notDirectory)
        let threadJSON = try String(contentsOf: threadFileURL, encoding: .utf8)
        XCTAssertFalse(threadJSON.contains("\n  "))
        XCTAssertFalse(threadJSON.contains(fileData.base64EncodedString()))

        // Hydration loads raw bytes and decodes thumbnails off @MainActor.
        let hydratedResult = await store.loadHydratedThread(id: threadID)
        let hydrated = try XCTUnwrap(hydratedResult)
        XCTAssertEqual(hydrated.turns.first?.files, [file])
        XCTAssertEqual(hydrated.turns.first?.images.first?.id, image.id)
        XCTAssertEqual(hydrated.turns.first?.images.first?.jpegData, image.jpegData)
        XCTAssertGreaterThan(hydrated.turns.first?.images.first?.thumbnail.width ?? 0, 0)

        // Unreadable legacy file is backed up to .bak.
        let badDir = dir.appending(path: "corrupt", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: badDir, withIntermediateDirectories: true)
        let badURL = badDir.appending(path: "ask-ai-history.json", directoryHint: .notDirectory)
        let corruptBytes = Data("{ not valid json".utf8)
        try corruptBytes.write(to: badURL, options: [.atomic])
        let badStore = AskAIHistoryStore(url: badURL)
        await badStore.loadIfNeeded()
        XCTAssertTrue(badStore.threads.isEmpty)
        XCTAssertEqual(try Data(contentsOf: badURL.appendingPathExtension("bak")), corruptBytes)
    }

    @MainActor
    func testHistoryStorePerThreadSaveReloadWithImagesAndFiles() async throws {
        let dir = FileManager.default.temporaryDirectory
            .appending(path: "AskAIHistoryAttachments-\(UUID().uuidString)", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let prefsURL = dir.appending(path: "ask-ai.json", directoryHint: .notDirectory)
        let historyURL = dir.appending(path: "ask-ai-history.json", directoryHint: .notDirectory)
        let store = AskAIStore(url: prefsURL)
        store.prefs.newConversationAfter = 300
        let historyStore = AskAIHistoryStore(url: historyURL)
        let controller = AskAIController(store: store, historyStore: historyStore)

        let image = try await makeTestAskAIImage()
        let file = AskAIFile(filename: "spec.md", mimeType: "text/markdown", data: Data("# Spec\nDetails".utf8))
        let chat = ScriptedChat([[.content("Looks good.")]])
        let profile = AskAIProfile(model: "vision-model", systemPrompt: "", allowThinking: false, autoCopy: false)

        controller.conversation.begin(profile: profile, command: nil)
        XCTAssertTrue(controller.conversation.send("Review both", images: [image], files: [file], using: chat))
        try await waitUntilDone(controller.conversation)

        let threadID = controller.conversation.id
        await historyStore.flushAsync()

        let reloadedStore = AskAIHistoryStore(url: historyURL)
        let reloadedController = AskAIController(store: store, historyStore: reloadedStore)
        await reloadedController.restoreHistoryThread(threadID)

        XCTAssertEqual(reloadedController.conversation.id, threadID)
        let restoredTurn = try XCTUnwrap(reloadedController.conversation.turns.first)
        XCTAssertEqual(restoredTurn.reply, "Looks good.")
        XCTAssertEqual(restoredTurn.files, [file])
        XCTAssertEqual(restoredTurn.images.count, 1)
        XCTAssertEqual(restoredTurn.images.first?.id, image.id)
        XCTAssertEqual(restoredTurn.images.first?.jpegData, image.jpegData)
        XCTAssertGreaterThan(restoredTurn.images.first?.thumbnail.width ?? 0, 0)
    }

    @MainActor
    func testHistoryStoreEvictionAndDeleteGarbageCollectOrphanBlobs() async throws {
        let dir = FileManager.default.temporaryDirectory
            .appending(path: "AskAIHistoryGC-\(UUID().uuidString)", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let historyURL = dir.appending(path: "ask-ai-history.json", directoryHint: .notDirectory)
        let historyStore = AskAIHistoryStore(url: historyURL)
        let profile = AskAIProfile(model: "qwen", systemPrompt: "", allowThinking: false, autoCopy: false)
        let baseDate = Date().addingTimeInterval(-10_000)

        var created: [(threadID: UUID, imageID: UUID, fileID: UUID)] = []
        for i in 0..<(AskAIHistoryStore.maxThreads + 1) {
            let threadID = UUID()
            let imageID = UUID()
            let fileID = UUID()
            let date = baseDate.addingTimeInterval(TimeInterval(i * 10))
            let thread = AskAIHistoryThread(
                id: threadID,
                title: "Thread \(i)",
                createdAt: date,
                updatedAt: date,
                profile: profile,
                command: nil,
                turns: [
                    AskAIHistoryTurn(
                        id: UUID(),
                        question: "Question \(i)",
                        images: [AskAIHistoryImage(id: imageID, jpegData: Data("img-\(i)".utf8))],
                        files: [AskAIFile(id: fileID, filename: "doc-\(i).txt", mimeType: "text/plain", data: Data("file-\(i)".utf8))],
                        answer: "Answer \(i)"
                    ),
                ]
            )
            historyStore.upsert(thread)
            created.append((threadID, imageID, fileID))
        }
        await historyStore.flushAsync()

        let fm = FileManager.default
        let blobsDir = historyStore.persistence.blobsDirectoryURL
        let threadsDir = historyStore.persistence.threadsDirectoryURL

        // Thread 0 was evicted once count exceeded maxThreads = 50.
        XCTAssertEqual(historyStore.threads.count, AskAIHistoryStore.maxThreads)
        let evicted = created[0]
        XCTAssertFalse(fm.fileExists(atPath: threadsDir.appending(path: "\(evicted.threadID.uuidString).json", directoryHint: .notDirectory).path))
        XCTAssertFalse(fm.fileExists(atPath: blobsDir.appending(path: "\(evicted.imageID.uuidString).jpg", directoryHint: .notDirectory).path))
        XCTAssertFalse(fm.fileExists(atPath: blobsDir.appending(path: "\(evicted.fileID.uuidString).bin", directoryHint: .notDirectory).path))

        // Surviving thread 1 still has its thread file and blobs.
        let survivor = created[1]
        XCTAssertTrue(fm.fileExists(atPath: threadsDir.appending(path: "\(survivor.threadID.uuidString).json", directoryHint: .notDirectory).path))
        XCTAssertTrue(fm.fileExists(atPath: blobsDir.appending(path: "\(survivor.imageID.uuidString).jpg", directoryHint: .notDirectory).path))
        XCTAssertTrue(fm.fileExists(atPath: blobsDir.appending(path: "\(survivor.fileID.uuidString).bin", directoryHint: .notDirectory).path))

        // Explicit delete removes the thread file and garbage-collects its blobs.
        historyStore.delete(survivor.threadID)
        await historyStore.flushAsync()
        XCTAssertFalse(fm.fileExists(atPath: threadsDir.appending(path: "\(survivor.threadID.uuidString).json", directoryHint: .notDirectory).path))
        XCTAssertFalse(fm.fileExists(atPath: blobsDir.appending(path: "\(survivor.imageID.uuidString).jpg", directoryHint: .notDirectory).path))
        XCTAssertFalse(fm.fileExists(atPath: blobsDir.appending(path: "\(survivor.fileID.uuidString).bin", directoryHint: .notDirectory).path))

        // Other surviving threads remain untouched.
        let kept = created[2]
        XCTAssertTrue(fm.fileExists(atPath: threadsDir.appending(path: "\(kept.threadID.uuidString).json", directoryHint: .notDirectory).path))
        XCTAssertTrue(fm.fileExists(atPath: blobsDir.appending(path: "\(kept.imageID.uuidString).jpg", directoryHint: .notDirectory).path))
        XCTAssertTrue(fm.fileExists(atPath: blobsDir.appending(path: "\(kept.fileID.uuidString).bin", directoryHint: .notDirectory).path))
    }

    @MainActor
    func testHistoryStoreLazyLoadDoesNotOverwriteUserStartedConversation() async throws {
        let dir = FileManager.default.temporaryDirectory
            .appending(path: "AskAIHistoryRace-\(UUID().uuidString)", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let prefsURL = dir.appending(path: "ask-ai.json", directoryHint: .notDirectory)
        let historyURL = dir.appending(path: "ask-ai-history.json", directoryHint: .notDirectory)
        let store = AskAIStore(url: prefsURL)
        store.prefs.newConversationAfter = 300
        let profile = AskAIProfile(model: "qwen", systemPrompt: "", allowThinking: false, autoCopy: false)

        // Persist an existing recent thread on disk.
        let seedStore = AskAIHistoryStore(url: historyURL)
        let oldThreadID = UUID()
        seedStore.upsert(AskAIHistoryThread(
            id: oldThreadID,
            title: "Earlier thread",
            createdAt: Date().addingTimeInterval(-30),
            updatedAt: Date().addingTimeInterval(-20),
            profile: profile,
            command: nil,
            turns: [AskAIHistoryTurn(id: UUID(), question: "Old question", answer: "Old answer")]
        ))
        await seedStore.flushAsync()

        // Relaunch with lazy store, then user immediately sends a new prompt before load completes.
        let reloadedStore = AskAIHistoryStore(url: historyURL)
        let controller = AskAIController(store: store, historyStore: reloadedStore)
        let chat = ScriptedChat([[.content("Fresh answer.")]])
        controller.conversation.begin(profile: profile, command: nil)
        XCTAssertTrue(controller.conversation.send("New prompt", using: chat))
        let newThreadID = controller.conversation.id
        try await waitUntilDone(controller.conversation)

        await controller.loadHistoryIfNeeded(restoreLatest: true)

        // The user's active conversation must not be overwritten, and both threads must be preserved.
        XCTAssertEqual(controller.conversation.id, newThreadID)
        XCTAssertEqual(controller.conversation.turns.first?.question, "New prompt")
        XCTAssertEqual(Set(reloadedStore.threads.map(\.id)), Set([newThreadID, oldThreadID]))
    }

    @MainActor
    func testHistoryStoreIncrementalSaveDoesNotRewriteUntouchedThreadsOrBlobs() async throws {
        let dir = FileManager.default.temporaryDirectory
            .appending(path: "AskAIHistoryIncremental-\(UUID().uuidString)", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let historyURL = dir.appending(path: "ask-ai-history.json", directoryHint: .notDirectory)
        let historyStore = AskAIHistoryStore(url: historyURL)
        let profile = AskAIProfile(model: "qwen", systemPrompt: "", allowThinking: false, autoCopy: false)
        let baseDate = Date().addingTimeInterval(-5000)

        var threads: [AskAIHistoryThread] = []
        for i in 0..<AskAIHistoryStore.maxThreads {
            let date = baseDate.addingTimeInterval(TimeInterval(i * 10))
            let file = AskAIFile(
                filename: "attachment-\(i).bin",
                mimeType: "application/octet-stream",
                data: Data(repeating: UInt8(i % 251), count: 64 * 1024)
            )
            let thread = AskAIHistoryThread(
                id: UUID(),
                title: "Thread \(i)",
                createdAt: date,
                updatedAt: date,
                profile: profile,
                command: nil,
                turns: [AskAIHistoryTurn(id: UUID(), question: "Q \(i)", files: [file], answer: "A \(i)")]
            )
            threads.append(thread)
            historyStore.upsert(thread)
        }
        await historyStore.flushAsync()

        // Reloading store init must do zero disk I/O.
        let reloaded = AskAIHistoryStore(url: historyURL)
        XCTAssertFalse(reloaded.hasLoaded)
        XCTAssertTrue(reloaded.threads.isEmpty)
        await reloaded.loadIfNeeded()
        XCTAssertEqual(reloaded.threads.count, AskAIHistoryStore.maxThreads)

        // Capture inodes of all 49 untouched thread files and all 50 existing blob files.
        let fm = FileManager.default
        let threadsDir = reloaded.persistence.threadsDirectoryURL
        let blobsDir = reloaded.persistence.blobsDirectoryURL

        func inode(of url: URL) throws -> UInt64 {
            let attrs = try fm.attributesOfItem(atPath: url.path)
            return try XCTUnwrap(attrs[.systemFileNumber] as? NSNumber).uint64Value
        }

        let targetThread = threads[0]
        var untouchedThreadInodes: [UUID: UInt64] = [:]
        var existingBlobInodes: [UUID: UInt64] = [:]
        for thread in threads {
            if thread.id != targetThread.id {
                untouchedThreadInodes[thread.id] = try inode(of: threadsDir.appending(path: "\(thread.id.uuidString).json", directoryHint: .notDirectory))
            }
            let fileID = try XCTUnwrap(thread.turns.first?.files.first?.id)
            existingBlobInodes[fileID] = try inode(of: blobsDir.appending(path: "\(fileID.uuidString).bin", directoryHint: .notDirectory))
        }

        // Update only thread 0 (keeping its existing file attachment and adding a second turn).
        var updatedTarget = targetThread
        updatedTarget.updatedAt = Date()
        updatedTarget.turns.append(AskAIHistoryTurn(id: UUID(), question: "Follow-up", answer: "Follow-up answer"))
        reloaded.upsert(updatedTarget)
        await reloaded.flushAsync()

        // Untouched thread files and all existing blob files (including thread 0's blob) must not be rewritten.
        for (id, expectedInode) in untouchedThreadInodes {
            let currentInode = try inode(of: threadsDir.appending(path: "\(id.uuidString).json", directoryHint: .notDirectory))
            XCTAssertEqual(currentInode, expectedInode, "Untouched thread file \(id) was unexpectedly rewritten")
        }
        for (fileID, expectedInode) in existingBlobInodes {
            let currentInode = try inode(of: blobsDir.appending(path: "\(fileID.uuidString).bin", directoryHint: .notDirectory))
            XCTAssertEqual(currentInode, expectedInode, "Existing blob file \(fileID) was unexpectedly rewritten")
        }

        // Updated thread reloads with both turns and its original file bytes intact.
        let hydratedResult = await reloaded.loadHydratedThread(id: targetThread.id)
        let hydrated = try XCTUnwrap(hydratedResult)
        XCTAssertEqual(hydrated.turns.count, 2)
        XCTAssertEqual(hydrated.turns[1].answer, "Follow-up answer")
        XCTAssertEqual(hydrated.turns[0].files, targetThread.turns[0].files)
    }

    @MainActor
    private func makeTestAskAIImage() async throws -> AskAIImage {
        let rep = try XCTUnwrap(NSBitmapImageRep(
            bitmapDataPlanes: nil,
            pixelsWide: 8,
            pixelsHigh: 8,
            bitsPerSample: 8,
            samplesPerPixel: 4,
            hasAlpha: true,
            isPlanar: false,
            colorSpaceName: .deviceRGB,
            bytesPerRow: 0,
            bitsPerPixel: 0
        ))
        let pngData = try XCTUnwrap(rep.representation(using: .png, properties: [:]))
        let image = await AskAIImage.make(from: .data(pngData))
        return try XCTUnwrap(image)
    }

    func testPartitionModelsAndPreferredVisionModel() {
        let models = [
            makeTestModel("z-available", loaded: false, modelType: "llm"),
            makeTestModel("a-loaded", loaded: true, modelType: "llm"),
            makeTestModel("b-vlm-unloaded", loaded: false, modelType: "vlm"),
            makeTestModel("c-vlm-loaded", loaded: true, modelType: "vlm"),
            makeTestModel("embed-model", loaded: true, modelType: "embedding"),
            makeTestModel("markitdown", loaded: true, modelType: "llm", virtual: true),
        ]

        let (loaded, available) = AskAIController.partitionModels(models)
        XCTAssertEqual(loaded.map(\.id), ["a-loaded", "c-vlm-loaded"])
        XCTAssertEqual(available.map(\.id), ["b-vlm-unloaded", "z-available"])
        XCTAssertEqual(AskAIController.preferredVisionModel(in: models)?.id, "c-vlm-loaded")

        let onlyUnloadedVLM = [
            makeTestModel("a-loaded", loaded: true, modelType: "llm"),
            makeTestModel("b-vlm-unloaded", loaded: false, modelType: "vlm"),
        ]
        XCTAssertEqual(AskAIController.preferredVisionModel(in: onlyUnloadedVLM)?.id, "b-vlm-unloaded")
        XCTAssertNil(AskAIController.preferredVisionModel(in: [makeTestModel("text-only", loaded: true, modelType: "llm")]))
    }

    @MainActor
    func testSessionModelOverrideAppliesToPlainPromptsAndResetsOnNewConversation() async {
        let dir = FileManager.default.temporaryDirectory
            .appending(path: "AskAITests-\(UUID().uuidString)", directoryHint: .isDirectory)
        defer { try? FileManager.default.removeItem(at: dir) }
        let store = AskAIStore(url: dir.appending(path: "ask-ai.json", directoryHint: .notDirectory))
        store.prefs.defaultModel = "default-llm"
        store.prefs.presets = [AskAIPreset(command: "tldr", model: "preset-llm")]

        let controller = AskAIController(store: store)
        controller.applyFetchedModels([
            makeTestModel("default-llm", loaded: true, modelType: "llm"),
            makeTestModel("session-llm", loaded: true, modelType: "llm"),
            makeTestModel("vision-vlm", loaded: true, modelType: "vlm"),
        ])

        XCTAssertEqual(controller.pendingTarget?.model, "default-llm")

        // Picking a session model overrides plain prompts without changing defaultModel.
        controller.selectSessionModel("session-llm")
        XCTAssertEqual(controller.sessionModelOverride, "session-llm")
        XCTAssertEqual(store.prefs.defaultModel, "default-llm")
        XCTAssertEqual(controller.pendingTarget?.model, "session-llm")

        // Slash presets still take precedence over the session override.
        controller.draft = "/tldr summarize this"
        XCTAssertEqual(controller.pendingTarget?.command, "tldr")
        XCTAssertEqual(controller.pendingTarget?.model, "preset-llm")
        controller.draft = "plain follow-up"
        XCTAssertEqual(controller.pendingTarget?.model, "session-llm")

        // Image refusal on a text-only model suggests an available vision model.
        let refusal = await controller.imageRefusal(model: "session-llm")
        XCTAssertEqual(refusal?.suggestedVisionModel, "vision-vlm")
        XCTAssertEqual(refusal?.offersSettings, false)

        // Inline vision switch updates sessionModelOverride and clears notice.
        controller.switchToVisionModel("vision-vlm")
        XCTAssertEqual(controller.sessionModelOverride, "vision-vlm")
        XCTAssertEqual(controller.pendingTarget?.model, "vision-vlm")
        XCTAssertEqual(store.prefs.defaultModel, "default-llm")
        XCTAssertNil(controller.notice)
        let vlmRefusal = await controller.imageRefusal(model: "vision-vlm")
        XCTAssertNil(vlmRefusal)

        // Starting a new conversation resets sessionModelOverride back to nil.
        controller.handle(.newConversation)
        XCTAssertNil(controller.sessionModelOverride)
        XCTAssertEqual(controller.pendingTarget?.model, "default-llm")
    }

    func testChatCompletionBodyAndRealtimeToolsPreserveNestedJSONSchemas() throws {
        let schema: [String: JSONValue] = [
            "type": .string("object"),
            "additionalProperties": .bool(false),
            "properties": .object([
                "path": .object(["type": .string("string"), "description": .string("Root directory")]),
                "limit": .object(["type": .string("integer"), "minimum": .int(1)]),
                "threshold": .object(["type": .string("number"), "default": .double(0.75)]),
                "recursive": .object(["type": .string("boolean")]),
                "tags": .object([
                    "type": .string("array"),
                    "items": .object(["type": .string("string")]),
                ]),
                "filter": .object([
                    "type": .string("object"),
                    "properties": .object([
                        "maxDepth": .object(["type": .string("integer")]),
                        "includeHidden": .object(["type": .string("boolean")]),
                    ]),
                ]),
            ]),
            "required": .array([.string("path")]),
        ]
        let mcpTool = ChatTool(
            name: "filesystem__search",
            description: "Search files with filters.",
            parameters: schema
        )

        let body = try JSONSerialization.jsonObject(
            with: ChatCompletionBody(
                model: "m",
                messages: [ChatMessage(role: .user, content: "Find swift files")],
                allowThinking: false,
                tools: [mcpTool]
            ).encoded()
        ) as! [String: Any]

        let sentTools = try XCTUnwrap(body["tools"] as? [[String: Any]])
        XCTAssertEqual(sentTools.count, 1)
        let fn = try XCTUnwrap(sentTools[0]["function"] as? [String: Any])
        XCTAssertEqual(fn["name"] as? String, "filesystem__search")
        let params = try XCTUnwrap(fn["parameters"] as? [String: Any])
        XCTAssertEqual(params["type"] as? String, "object")
        XCTAssertEqual(params["additionalProperties"] as? Bool, false)
        // Only "path" is required; optional fields must not be forced into required.
        XCTAssertEqual(params["required"] as? [String], ["path"])

        let props = try XCTUnwrap(params["properties"] as? [String: [String: Any]])
        XCTAssertEqual(props["limit"]?["type"] as? String, "integer")
        XCTAssertEqual(props["limit"]?["minimum"] as? Int, 1)
        XCTAssertEqual(props["threshold"]?["type"] as? String, "number")
        XCTAssertEqual(props["recursive"]?["type"] as? String, "boolean")
        XCTAssertEqual(props["tags"]?["type"] as? String, "array")
        XCTAssertEqual((props["tags"]?["items"] as? [String: Any])?["type"] as? String, "string")

        let filterProps = try XCTUnwrap(props["filter"]?["properties"] as? [String: [String: Any]])
        XCTAssertEqual(filterProps["maxDepth"]?["type"] as? String, "integer")
        XCTAssertEqual(filterProps["includeHidden"]?["type"] as? String, "boolean")

        // Realtime tools preserve the same nested schema.
        let rtTools = AskAITool.realtimeTools([mcpTool])
        let rtParams = try XCTUnwrap(rtTools.first?["parameters"] as? [String: Any])
        XCTAssertEqual(rtParams["required"] as? [String], ["path"])
        let rtProps = try XCTUnwrap(rtParams["properties"] as? [String: [String: Any]])
        XCTAssertEqual(rtProps["recursive"]?["type"] as? String, "boolean")
    }

    func testToolPrefsLegacyDecodeDefaultsMCPToolsToTrue() throws {
        let legacyJSON = #"{"enabled":true,"webSearch":false,"readLinks":true,"screenCapture":true}"#
        let decoded = try JSONDecoder().decode(AskAIToolPrefs.self, from: Data(legacyJSON.utf8))
        XCTAssertTrue(decoded.enabled)
        XCTAssertFalse(decoded.webSearch)
        XCTAssertTrue(decoded.readLinks)
        XCTAssertTrue(decoded.screenCapture)
        XCTAssertTrue(decoded.mcpTools)

        let explicitOffJSON = #"{"enabled":true,"mcpTools":false}"#
        let explicitOff = try JSONDecoder().decode(AskAIToolPrefs.self, from: Data(explicitOffJSON.utf8))
        XCTAssertFalse(explicitOff.mcpTools)

        let malformedJSON = #"{"enabled":true,"mcpTools":"yes"}"#
        let malformed = try JSONDecoder().decode(AskAIToolPrefs.self, from: Data(malformedJSON.utf8))
        XCTAssertTrue(malformed.mcpTools)
    }

    func testBuiltInToolsOverrideMCPToolsOnNameCollision() {
        var prefs = AskAIToolPrefs()
        prefs.enabled = true
        prefs.webSearch = true
        prefs.readLinks = true
        prefs.screenCapture = true
        prefs.mcpTools = true

        let collidingWebSearch = ChatTool(name: "web_search", description: "MCP web search", parameters: [:])
        let collidingFetchURL = ChatTool(name: "fetch_url", description: "MCP fetch", parameters: [:])
        let collidingCapture = ChatTool(name: "capture_screen", description: "MCP capture", parameters: [:])
        let customMCP = ChatTool(name: "filesystem__read_file", description: "Read file", parameters: [:])
        let duplicateMCP = ChatTool(name: "filesystem__read_file", description: "Duplicate", parameters: [:])

        let merged = AskAITool.tools(
            for: prefs,
            vision: true,
            mcpTools: [collidingWebSearch, collidingFetchURL, collidingCapture, customMCP, duplicateMCP]
        )
        XCTAssertEqual(
            merged.map(\.name),
            ["web_search", "fetch_url", "capture_screen", "filesystem__read_file"]
        )
        XCTAssertEqual(merged[0], AskAITool.webSearch)
        XCTAssertEqual(merged[1], AskAITool.fetchURL)
        XCTAssertEqual(merged[2], AskAITool.captureScreen)
        XCTAssertEqual(merged[3].description, "Read file")

        // Turning mcpTools off omits MCP tools while keeping built-ins.
        prefs.mcpTools = false
        XCTAssertEqual(
            AskAITool.tools(for: prefs, vision: false, mcpTools: [customMCP]).map(\.name),
            ["web_search", "fetch_url"]
        )
    }

    func testMCPToolFetchAndExecution() async throws {
        MCPStubURLProtocol.reset()
        defer { MCPStubURLProtocol.reset() }

        let config = URLSessionConfiguration.ephemeral
        config.protocolClasses = [MCPStubURLProtocol.self]
        let session = URLSession(configuration: config)
        let endpoint = try XCTUnwrap(AskAIEndpoint(remoteAddress: "mcp.test:8000", apiKey: "secret-token"))

        // 1. Fetch /v1/mcp/tools with Bearer auth.
        MCPStubURLProtocol.setHandler { request in
            XCTAssertEqual(request.url?.path, "/v1/mcp/tools")
            XCTAssertEqual(request.value(forHTTPHeaderField: "Authorization"), "Bearer secret-token")
            let body = #"""
            {"tools":[{"name":"fs__read","description":"Read a file","server":"fs","parameters":{"type":"object","properties":{"path":{"type":"string"},"maxLines":{"type":"integer"}},"required":["path"]}}],"count":1}
            """#
            return (200, Data(body.utf8))
        }
        let fetchedResult = await AskAITool.fetchMCPTools(from: endpoint, session: session)
        let fetched = try XCTUnwrap(fetchedResult)
        XCTAssertEqual(fetched.count, 1)
        XCTAssertEqual(fetched[0].name, "fs__read")
        XCTAssertEqual(fetched[0].description, "Read a file")

        // 2. Empty MCP tool list is tolerated cleanly.
        MCPStubURLProtocol.setHandler { _ in (200, Data(#"{"tools":[],"count":0}"#.utf8)) }
        let emptyResult = await AskAITool.fetchMCPTools(from: endpoint, session: session)
        let empty = try XCTUnwrap(emptyResult)
        XCTAssertTrue(empty.isEmpty)

        // 3. Execute MCP tool: posts tool_name + parsed arguments and returns text content.
        let runner = AskAIToolRunner(endpoint: endpoint, mcpToolNames: ["fs__read"], session: session)
        MCPStubURLProtocol.setHandler { request in
            XCTAssertEqual(request.httpMethod, "POST")
            XCTAssertEqual(request.url?.path, "/v1/mcp/execute")
            XCTAssertEqual(request.value(forHTTPHeaderField: "Authorization"), "Bearer secret-token")
            let bodyData = MCPStubURLProtocol.readBody(from: request)
            let payload = try? JSONSerialization.jsonObject(with: bodyData) as? [String: Any]
            XCTAssertEqual(payload?["tool_name"] as? String, "fs__read")
            let args = payload?["arguments"] as? [String: Any]
            XCTAssertEqual(args?["path"] as? String, "/tmp/demo.txt")
            XCTAssertEqual(args?["maxLines"] as? Int, 20)
            let resp = #"{"tool_name":"fs__read","content":[{"type":"text","text":"line 1"},{"type":"text","text":"line 2"}],"is_error":false,"error_message":null}"#
            return (200, Data(resp.utf8))
        }
        let okResult = await runner.run(
            ChatToolCall(id: "c1", name: "fs__read", arguments: #"{"path":"/tmp/demo.txt","maxLines":20}"#)
        )
        XCTAssertFalse(okResult.failed)
        XCTAssertEqual(okResult.text, "line 1\nline 2")

        // 4. Object content is serialized cleanly as JSON text.
        MCPStubURLProtocol.setHandler { _ in
            (200, Data(#"{"tool_name":"fs__read","content":{"count":2,"ok":true},"is_error":false}"#.utf8))
        }
        let objResult = await runner.run(ChatToolCall(id: "c2", name: "fs__read", arguments: ""))
        XCTAssertFalse(objResult.failed)
        XCTAssertEqual(objResult.text, #"{"count":2,"ok":true}"#)

        // 5. is_error == true marks result as failed with structured error payload.
        MCPStubURLProtocol.setHandler { _ in
            (200, Data(#"{"tool_name":"fs__read","content":null,"is_error":true,"error_message":"Permission denied"}"#.utf8))
        }
        let isErrorResult = await runner.run(ChatToolCall(id: "c3", name: "fs__read", arguments: "{}"))
        XCTAssertTrue(isErrorResult.failed)
        XCTAssertTrue(isErrorResult.text.contains("Permission denied"))

        // 6. HTTP 503 marks result as failed and surfaces server detail.
        MCPStubURLProtocol.setHandler { _ in
            (503, Data(#"{"detail":"MCP not configured. Start server with --mcp-config"}"#.utf8))
        }
        let http503Result = await runner.run(ChatToolCall(id: "c4", name: "fs__read", arguments: "{}"))
        XCTAssertTrue(http503Result.failed)
        XCTAssertTrue(http503Result.text.contains("MCP not configured"))

        // 7. Malformed or non-object JSON arguments return invalid_arguments without crashing.
        let malformedResult = await runner.run(ChatToolCall(id: "c5", name: "fs__read", arguments: "{broken"))
        XCTAssertTrue(malformedResult.failed)
        XCTAssertTrue(malformedResult.text.contains("invalid_arguments"))

        let arrayArgsResult = await runner.run(ChatToolCall(id: "c6", name: "fs__read", arguments: "[1,2]"))
        XCTAssertTrue(arrayArgsResult.failed)
        XCTAssertTrue(arrayArgsResult.text.contains("invalid_arguments"))

        // 8. Unknown tool name is rejected with unknown_tool.
        let unknownResult = await runner.run(ChatToolCall(id: "c7", name: "not_offered", arguments: "{}"))
        XCTAssertTrue(unknownResult.failed)
        XCTAssertTrue(unknownResult.text.contains("unknown_tool"))
    }

    @MainActor
    func testConversationRecordsMCPToolActivityAndSkipsUnknownTools() async throws {
        let mcpTool = ChatTool(name: "git__status", description: "Git status", parameters: [:])
        let chat = ScriptedChat([
            [
                .toolCall(ChatToolCallDelta(index: 0, id: "c1", name: "git__status", arguments: "{}")),
                .toolCall(ChatToolCallDelta(index: 1, id: "c2", name: "unlisted_tool", arguments: "{}")),
            ],
            [.content("Clean working tree.")],
        ])
        let profile = AskAIProfile(model: "m", systemPrompt: "", allowThinking: false, autoCopy: false)
        let conversation = AskAIConversation()
        conversation.begin(profile: profile, command: nil)
        XCTAssertTrue(conversation.send("Repo status?", tools: [mcpTool], using: chat, runner: StubToolRunner()))
        try await waitUntilDone(conversation)

        let turn = try XCTUnwrap(conversation.turns.first)
        XCTAssertEqual(turn.activities, [AskAIToolActivity(kind: .mcp, detail: "git__status", isRunning: false)])
        XCTAssertEqual(turn.reply, "Clean working tree.")
    }

    func testChatCompletionBodyOmitsUnsetSamplingAndEncodesSamplingAndResponseFormat() throws {
        let messages = [ChatMessage(role: .user, content: "Extract entities")]

        // Unset sampling and `text` response_format must be omitted from the JSON body.
        let textFormat = AskAIStructuredOutput(mode: .text).chatResponseFormat()
        XCTAssertNil(textFormat)
        let defaultBody = try JSONSerialization.jsonObject(
            with: ChatCompletionBody(
                model: "qwen",
                messages: messages,
                allowThinking: true,
                responseFormat: textFormat
            ).encoded()
        ) as! [String: Any]
        XCTAssertNil(defaultBody["temperature"])
        XCTAssertNil(defaultBody["top_p"])
        XCTAssertNil(defaultBody["max_tokens"])
        XCTAssertNil(defaultBody["response_format"])

        // Configured sampling and json_object encode with exact snake_case keys.
        let jsonObjectBody = try JSONSerialization.jsonObject(
            with: ChatCompletionBody(
                model: "qwen",
                messages: messages,
                allowThinking: false,
                temperature: 0.2,
                topP: 0.9,
                maxTokens: 512,
                responseFormat: AskAIStructuredOutput(mode: .jsonObject).chatResponseFormat()
            ).encoded()
        ) as! [String: Any]
        XCTAssertEqual(jsonObjectBody["temperature"] as? Double, 0.2)
        XCTAssertEqual(jsonObjectBody["top_p"] as? Double, 0.9)
        XCTAssertEqual(jsonObjectBody["max_tokens"] as? Int, 512)
        let jsonObjFmt = try XCTUnwrap(jsonObjectBody["response_format"] as? [String: Any])
        XCTAssertEqual(jsonObjFmt["type"] as? String, "json_object")
        XCTAssertNil(jsonObjFmt["json_schema"])

        // Out-of-range sampling values are clamped.
        let clampedBody = try JSONSerialization.jsonObject(
            with: ChatCompletionBody(
                model: "qwen",
                messages: messages,
                allowThinking: true,
                temperature: 5.0,
                topP: -0.5,
                maxTokens: 0
            ).encoded()
        ) as! [String: Any]
        XCTAssertEqual(clampedBody["temperature"] as? Double, 2.0)
        XCTAssertEqual(clampedBody["top_p"] as? Double, 0.0)
        XCTAssertEqual(clampedBody["max_tokens"] as? Int, 1)

        // json_schema encodes name, strict, and nested JSON Schema object with preserved keys.
        let schemaOutput = AskAIStructuredOutput(
            mode: .jsonSchema,
            schemaName: "extract_result",
            schemaText: #"{"type":"object","properties":{"title":{"type":"string"}},"required":["title"],"additionalProperties":false}"#,
            strict: true
        )
        let schemaFormat = try XCTUnwrap(schemaOutput.chatResponseFormat())
        let schemaBody = try JSONSerialization.jsonObject(
            with: ChatCompletionBody(
                model: "qwen",
                messages: messages,
                allowThinking: true,
                temperature: 0.0,
                responseFormat: schemaFormat
            ).encoded()
        ) as! [String: Any]
        XCTAssertEqual(schemaBody["temperature"] as? Double, 0.0)
        let rf = try XCTUnwrap(schemaBody["response_format"] as? [String: Any])
        XCTAssertEqual(rf["type"] as? String, "json_schema")
        let js = try XCTUnwrap(rf["json_schema"] as? [String: Any])
        XCTAssertEqual(js["name"] as? String, "extract_result")
        XCTAssertEqual(js["strict"] as? Bool, true)
        let schema = try XCTUnwrap(js["schema"] as? [String: Any])
        XCTAssertEqual(schema["type"] as? String, "object")
        XCTAssertEqual(schema["additionalProperties"] as? Bool, false)
        XCTAssertEqual(schema["required"] as? [String], ["title"])
    }

    func testLegacySettingsPresetsAndHistoryDecodeWithUnsetSamplingAndTextFormat() throws {
        // Legacy AskAIPrefs and AskAIPreset without sampling or structuredOutput keys.
        let legacyPrefsJSON = #"""
        {
          "enabled": true,
          "defaultModel": "qwen-32b",
          "defaultSystemPrompt": "Be concise.",
          "defaultAllowThinking": true,
          "defaultAutoCopy": false,
          "presets": [
            {"command": "tldr", "model": "qwen-8b", "systemPrompt": "Summarize.", "allowThinking": false, "autoCopy": true}
          ]
        }
        """#
        let prefs = try JSONDecoder().decode(AskAIPrefs.self, from: Data(legacyPrefsJSON.utf8))
        XCTAssertEqual(prefs.defaultModel, "qwen-32b")
        XCTAssertNil(prefs.defaultTemperature)
        XCTAssertNil(prefs.defaultTopP)
        XCTAssertNil(prefs.defaultMaxTokens)
        XCTAssertEqual(prefs.defaultStructuredOutput, AskAIStructuredOutput())
        XCTAssertEqual(prefs.defaultProfile.structuredOutput.mode, .text)

        let preset = try XCTUnwrap(prefs.presets.first)
        XCTAssertEqual(preset.command, "tldr")
        XCTAssertEqual(preset.model, "qwen-8b")
        XCTAssertNil(preset.temperature)
        XCTAssertNil(preset.topP)
        XCTAssertNil(preset.maxTokens)
        XCTAssertEqual(preset.structuredOutput, AskAIStructuredOutput())
        XCTAssertTrue(preset.parameterBadges.isEmpty)

        // Malformed and out-of-range fields decode leniently without losing sibling fields.
        let malformedJSON = #"""
        {
          "enabled": true,
          "defaultTemperature": 9.5,
          "defaultTopP": "bad",
          "defaultMaxTokens": -10,
          "defaultStructuredOutput": {"mode": "unknown_mode", "strict": "yes"}
        }
        """#
        let malformed = try JSONDecoder().decode(AskAIPrefs.self, from: Data(malformedJSON.utf8))
        XCTAssertTrue(malformed.enabled)
        XCTAssertEqual(malformed.defaultTemperature, 2.0)
        XCTAssertNil(malformed.defaultTopP)
        XCTAssertEqual(malformed.defaultMaxTokens, 1)
        XCTAssertEqual(malformed.defaultStructuredOutput.mode, .text)
        XCTAssertTrue(malformed.defaultStructuredOutput.strict)

        // Legacy AskAIHistoryThread with an old AskAIProfile shape decodes cleanly.
        let threadID = UUID()
        let turnID = UUID()
        let legacyThreadJSON = """
        {
          "id": "\(threadID.uuidString)",
          "title": "Legacy thread",
          "createdAt": "2026-01-01T12:00:00Z",
          "updatedAt": "2026-01-01T12:05:00Z",
          "profile": {
            "model": "legacy-model",
            "systemPrompt": "Hi",
            "allowThinking": false,
            "autoCopy": false
          },
          "command": null,
          "turns": [
            {
              "id": "\(turnID.uuidString)",
              "question": "Hello",
              "images": [],
              "files": [],
              "answer": "World",
              "reasoning": "",
              "wasStopped": false,
              "activities": [],
              "exchanges": [],
              "replyStart": 0
            }
          ]
        }
        """
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        let thread = try decoder.decode(AskAIHistoryThread.self, from: Data(legacyThreadJSON.utf8))
        XCTAssertEqual(thread.id, threadID)
        XCTAssertEqual(thread.title, "Legacy thread")
        XCTAssertEqual(thread.profile.model, "legacy-model")
        XCTAssertNil(thread.profile.temperature)
        XCTAssertNil(thread.profile.topP)
        XCTAssertNil(thread.profile.maxTokens)
        XCTAssertEqual(thread.profile.structuredOutput, AskAIStructuredOutput())
        XCTAssertEqual(thread.turns.first?.answer, "World")
    }

    func testStructuredOutputValidationTemplatesAndPresetValidation() {
        // Starter templates are all valid JSON objects.
        for template in AskAIStructuredOutput.starterTemplates {
            var output = AskAIStructuredOutput(mode: .jsonSchema)
            output.applyTemplate(template)
            XCTAssertTrue(output.isValid, "Template \(template.key) should be valid")
            XCTAssertEqual(output.schemaName, template.name)
            XCTAssertNotNil(output.chatResponseFormat())
        }

        // Applying a template preserves a custom schema name.
        var customNamed = AskAIStructuredOutput(mode: .jsonSchema, schemaName: "my_custom_schema")
        customNamed.applyTemplate(AskAIStructuredOutput.starterTemplates[0])
        XCTAssertEqual(customNamed.schemaName, "my_custom_schema")

        // Validation rejects empty, malformed JSON, and non-object roots.
        XCTAssertEqual(AskAIStructuredOutput(mode: .jsonSchema, schemaText: "   ").validationError, .empty)
        XCTAssertEqual(AskAIStructuredOutput(mode: .jsonSchema, schemaText: "[1, 2]").validationError, .notObject)
        XCTAssertEqual(AskAIStructuredOutput(mode: .jsonSchema, schemaText: "\"text\"").validationError, .notObject)
        if case .invalidJSON = AskAIStructuredOutput(mode: .jsonSchema, schemaText: "{broken").validationError {
            // Expected.
        } else {
            XCTFail("Expected invalidJSON validation error")
        }

        // Preset validation blocks broken JSON schemas and allows valid ones.
        let brokenPreset = AskAIPreset(
            command: "extract",
            model: "qwen",
            temperature: 0.0,
            structuredOutput: AskAIStructuredOutput(mode: .jsonSchema, schemaText: "{broken")
        )
        if case .invalidSchema = AskAIPresetValidation.check(brokenPreset, among: []) {
            // Expected.
        } else {
            XCTFail("Expected preset validation to reject invalid schema")
        }

        let validPreset = AskAIPreset(
            command: "extract",
            model: "qwen",
            temperature: 0.0,
            topP: 0.9,
            maxTokens: 256,
            structuredOutput: AskAIStructuredOutput(
                mode: .jsonSchema,
                schemaName: "extract",
                schemaText: #"{"type":"object","properties":{"ok":{"type":"boolean"}}}"#,
                strict: true
            )
        )
        XCTAssertNil(AskAIPresetValidation.check(validPreset, among: []))
        XCTAssertEqual(validPreset.parameterBadges, ["T 0.0", "top_p 0.9", "max 256", "Schema"])
    }

    @MainActor
    func testControllerPresetSamplingSessionOverridesFollowUpRetryRegenerateAndReset() async throws {
        let dir = FileManager.default.temporaryDirectory
            .appending(path: "AskAITests-\(UUID().uuidString)", directoryHint: .isDirectory)
        defer { try? FileManager.default.removeItem(at: dir) }
        let store = AskAIStore(url: dir.appending(path: "ask-ai.json", directoryHint: .notDirectory))
        store.prefs.defaultModel = "default-llm"
        let extractPreset = AskAIPreset(
            command: "extract",
            model: "extract-llm",
            systemPrompt: "Extract fields.",
            temperature: 0.0,
            topP: 0.85,
            maxTokens: 256,
            structuredOutput: AskAIStructuredOutput(
                mode: .jsonSchema,
                schemaName: "extract_fields",
                schemaText: #"{"type":"object","properties":{"name":{"type":"string"}},"required":["name"]}"#,
                strict: true
            )
        )
        store.prefs.presets = [extractPreset]

        let chat = ScriptedChat([
            [.content(#"{"name":"Alice"}"#)],
            [.content(#"{"name":"Bob"}"#)],
            [.content(#"{"name":"Carol"}"#)],
        ])
        let controller = AskAIController(store: store)
        controller.endpointOverride = AskAIEndpoint(remoteAddress: "127.0.0.1:8000", apiKey: nil)
        controller.chatClientFactory = { _, _ in chat }

        // Popover presentation suppresses auto-hide, and Escape closes popover first.
        XCTAssertFalse(controller.suppressesAutoHide)
        controller.toggleParameters()
        XCTAssertTrue(controller.showsParameters)
        XCTAssertTrue(controller.suppressesAutoHide)
        controller.handle(.escape)
        XCTAssertFalse(controller.showsParameters)
        XCTAssertFalse(controller.suppressesAutoHide)

        // 1. `/extract` applies preset sampling and JSON Schema settings.
        controller.draft = "/extract Alice is here"
        controller.submit()
        try await waitUntilDone(controller.conversation)

        XCTAssertEqual(chat.bodies.count, 1)
        XCTAssertEqual(chat.bodies[0]["model"] as? String, "extract-llm")
        XCTAssertEqual(chat.bodies[0]["temperature"] as? Double, 0.0)
        XCTAssertEqual(chat.bodies[0]["top_p"] as? Double, 0.85)
        XCTAssertEqual(chat.bodies[0]["max_tokens"] as? Int, 256)
        let firstRF = try XCTUnwrap(chat.bodies[0]["response_format"] as? [String: Any])
        XCTAssertEqual(firstRF["type"] as? String, "json_schema")
        XCTAssertEqual((firstRF["json_schema"] as? [String: Any])?["name"] as? String, "extract_fields")

        // 2. Per-session overrides apply to follow-up without mutating saved preset/prefs.
        controller.setSessionTemperature(0.4)
        controller.setSessionMaxTokens(128)
        controller.setSessionStructuredOutput(AskAIStructuredOutput(mode: .jsonObject))
        XCTAssertTrue(controller.hasSessionParameterOverrides)
        XCTAssertEqual(store.prefs.presets[0].temperature, 0.0)

        controller.draft = "Now extract Bob"
        controller.submit()
        try await waitUntilDone(controller.conversation)

        XCTAssertEqual(chat.bodies.count, 2)
        XCTAssertEqual(chat.bodies[1]["temperature"] as? Double, 0.4)
        XCTAssertEqual(chat.bodies[1]["top_p"] as? Double, 0.85)
        XCTAssertEqual(chat.bodies[1]["max_tokens"] as? Int, 128)
        XCTAssertEqual((chat.bodies[1]["response_format"] as? [String: Any])?["type"] as? String, "json_object")

        // 3. Regenerate uses updated per-session overrides.
        controller.setSessionTemperature(0.7)
        let secondTurnID = try XCTUnwrap(controller.conversation.turns.last?.id)
        controller.regenerateTurn(secondTurnID)
        try await waitUntilDone(controller.conversation)

        XCTAssertEqual(chat.bodies.count, 3)
        XCTAssertEqual(chat.bodies[2]["temperature"] as? Double, 0.7)
        XCTAssertEqual(chat.bodies[2]["max_tokens"] as? Int, 128)

        // 4. Invalid JSON Schema blocks sending and surfaces a notice.
        controller.setSessionStructuredOutput(AskAIStructuredOutput(mode: .jsonSchema, schemaText: "{invalid"))
        controller.draft = "Blocked follow-up"
        controller.submit()
        XCTAssertEqual(chat.bodies.count, 3)
        XCTAssertNotNil(controller.notice)

        // 5. Retry after a failed turn applies per-session overrides.
        controller.setSessionStructuredOutput(AskAIStructuredOutput(mode: .jsonObject))
        let failingChat = FailingOnceChat(
            error: ChatStreamError.http(status: 400, message: "response_format cannot be combined with tools"),
            reply: [.content(#"{"retried":true}"#)]
        )
        controller.chatClientFactory = { _, _ in failingChat }
        controller.draft = "Trigger failure"
        controller.submit()
        try await waitUntilDone(controller.conversation)

        let failedTurn = try XCTUnwrap(controller.conversation.turns.last)
        XCTAssertEqual(failedTurn.error, "response_format cannot be combined with tools")

        controller.setSessionTemperature(0.1)
        controller.retryTurn(failedTurn.id)
        try await waitUntilDone(controller.conversation)

        XCTAssertEqual(failingChat.bodies.count, 2)
        XCTAssertEqual(failingChat.bodies[1]["temperature"] as? Double, 0.1)
        XCTAssertEqual((failingChat.bodies[1]["response_format"] as? [String: Any])?["type"] as? String, "json_object")

        // 6. Conversation reset clears per-session overrides.
        controller.handle(.newConversation)
        XCTAssertFalse(controller.hasSessionParameterOverrides)
        XCTAssertEqual(controller.sessionParameterOverrides, AskAISessionParameterOverrides())
    }

    @MainActor
    func testConversationEditTruncatesLaterTurnsAndPreservesAttachments() async throws {
        let chat = ScriptedChat([
            [.content("Answer 1.")],
            [.content("Answer 2.")],
            [.content("Answer 3.")],
            [.content("Updated answer 1.")],
            [.content("Attachment-only answer 1.")],
        ])
        let profile = AskAIProfile(model: "vlm", systemPrompt: "", allowThinking: false, autoCopy: false)
        let conversation = AskAIConversation()
        conversation.begin(profile: profile, command: nil)

        let image = try await makeTestAskAIImage()
        let file = AskAIFile(filename: "notes.md", mimeType: "text/markdown", data: Data("# Notes".utf8))

        XCTAssertTrue(conversation.send("First prompt", images: [image], files: [file], using: chat))
        try await waitUntilDone(conversation)
        XCTAssertTrue(conversation.send("Second prompt", using: chat))
        try await waitUntilDone(conversation)
        XCTAssertTrue(conversation.send("Third prompt", using: chat))
        try await waitUntilDone(conversation)
        XCTAssertEqual(conversation.turns.count, 3)

        let turn1ID = conversation.turns[0].id
        let turn2ID = conversation.turns[1].id

        // Empty text with no attachments is rejected without mutating turns.
        XCTAssertFalse(conversation.edit(turn2ID, question: "   \n  ", using: chat))
        XCTAssertEqual(conversation.turns.count, 3)
        XCTAssertEqual(conversation.turns[1].question, "Second prompt")

        // Editing turn 1 truncates turns 2 and 3 and preserves turn 1's image and file.
        XCTAssertTrue(conversation.edit(turn1ID, question: "  Refined prompt  ", using: chat))
        try await waitUntilDone(conversation)

        XCTAssertEqual(conversation.turns.count, 1)
        let edited = try XCTUnwrap(conversation.turns.first)
        XCTAssertEqual(edited.id, turn1ID)
        XCTAssertEqual(edited.question, "Refined prompt")
        XCTAssertEqual(edited.images, [image])
        XCTAssertEqual(edited.files, [file])
        XCTAssertEqual(edited.reply, "Updated answer 1.")

        let editedMessages = chat.bodies[3]["messages"] as! [[String: Any]]
        XCTAssertEqual(editedMessages.count, 1)
        let editedParts = editedMessages[0]["content"] as! [[String: Any]]
        XCTAssertEqual(editedParts.map { $0["type"] as? String }, ["image_url", "file", "text"])
        XCTAssertEqual(editedParts[2]["text"] as? String, "Refined prompt")

        // Editing a turn that has attachments allows clearing its text.
        XCTAssertTrue(conversation.edit(turn1ID, question: "   ", using: chat))
        try await waitUntilDone(conversation)
        XCTAssertEqual(conversation.turns.first?.question, "")
        XCTAssertEqual(conversation.turns.first?.images, [image])
        XCTAssertEqual(conversation.turns.first?.files, [file])
        XCTAssertEqual(conversation.turns.first?.reply, "Attachment-only answer 1.")
    }

    @MainActor
    func testConversationRegenerateTruncatesLaterTurns() async throws {
        let chat = ScriptedChat([
            [.content("Answer 1.")],
            [.content("Answer 2.")],
            [.content("Answer 3.")],
            [.content("Fresh answer 1.")],
        ])
        let profile = AskAIProfile(model: "m", systemPrompt: "", allowThinking: false, autoCopy: false)
        let conversation = AskAIConversation()
        conversation.begin(profile: profile, command: nil)

        XCTAssertTrue(conversation.send("Q1", using: chat))
        try await waitUntilDone(conversation)
        XCTAssertTrue(conversation.send("Q2", using: chat))
        try await waitUntilDone(conversation)
        XCTAssertTrue(conversation.send("Q3", using: chat))
        try await waitUntilDone(conversation)
        XCTAssertEqual(conversation.turns.count, 3)

        let turn1ID = conversation.turns[0].id
        XCTAssertTrue(conversation.regenerate(turn1ID, using: chat))
        try await waitUntilDone(conversation)

        XCTAssertEqual(conversation.turns.count, 1)
        XCTAssertEqual(conversation.turns[0].id, turn1ID)
        XCTAssertEqual(conversation.turns[0].question, "Q1")
        XCTAssertEqual(conversation.turns[0].reply, "Fresh answer 1.")

        let regenMessages = chat.bodies[3]["messages"] as! [[String: Any]]
        XCTAssertEqual(regenMessages.count, 1)
        XCTAssertEqual(regenMessages[0]["role"] as? String, "user")
        XCTAssertEqual(regenMessages[0]["content"] as? String, "Q1")
    }

    @MainActor
    func testEditingFirstTurnUpdatesHistoryTitleAndGarbageCollectsDroppedBlobs() async throws {
        let dir = FileManager.default.temporaryDirectory
            .appending(path: "AskAIEditHistoryGC-\(UUID().uuidString)", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let prefsURL = dir.appending(path: "ask-ai.json", directoryHint: .notDirectory)
        let historyURL = dir.appending(path: "ask-ai-history.json", directoryHint: .notDirectory)
        let store = AskAIStore(url: prefsURL)
        let historyStore = AskAIHistoryStore(url: historyURL)
        let controller = AskAIController(store: store, historyStore: historyStore)

        let image1 = try await makeTestAskAIImage()
        let file1 = AskAIFile(filename: "keep.txt", mimeType: "text/plain", data: Data("keep".utf8))
        let image2 = try await makeTestAskAIImage()
        let file2 = AskAIFile(filename: "drop.txt", mimeType: "text/plain", data: Data("drop".utf8))

        let chat = ScriptedChat([
            [.content("Reply 1.")],
            [.content("Reply 2.")],
            [.content("Updated reply 1.")],
        ])
        let profile = AskAIProfile(model: "vlm", systemPrompt: "", allowThinking: false, autoCopy: false)
        controller.conversation.begin(profile: profile, command: nil)

        XCTAssertTrue(controller.conversation.send("Original title", images: [image1], files: [file1], using: chat))
        try await waitUntilDone(controller.conversation)
        XCTAssertTrue(controller.conversation.send("Follow-up with blobs", images: [image2], files: [file2], using: chat))
        try await waitUntilDone(controller.conversation)
        await historyStore.flushAsync()

        let fm = FileManager.default
        let blobsDir = historyStore.persistence.blobsDirectoryURL
        let keepImagePath = blobsDir.appending(path: "\(image1.id.uuidString).jpg", directoryHint: .notDirectory).path
        let keepFilePath = blobsDir.appending(path: "\(file1.id.uuidString).bin", directoryHint: .notDirectory).path
        let dropImagePath = blobsDir.appending(path: "\(image2.id.uuidString).jpg", directoryHint: .notDirectory).path
        let dropFilePath = blobsDir.appending(path: "\(file2.id.uuidString).bin", directoryHint: .notDirectory).path

        XCTAssertEqual(historyStore.threads.first?.title, "Original title")
        XCTAssertTrue(fm.fileExists(atPath: keepImagePath))
        XCTAssertTrue(fm.fileExists(atPath: keepFilePath))
        XCTAssertTrue(fm.fileExists(atPath: dropImagePath))
        XCTAssertTrue(fm.fileExists(atPath: dropFilePath))

        let firstTurnID = try XCTUnwrap(controller.conversation.turns.first?.id)
        XCTAssertTrue(controller.conversation.edit(firstTurnID, question: "Updated title after edit", using: chat))
        try await waitUntilDone(controller.conversation)
        await historyStore.flushAsync()

        XCTAssertEqual(historyStore.threads.first?.title, "Updated title after edit")
        XCTAssertTrue(fm.fileExists(atPath: keepImagePath))
        XCTAssertTrue(fm.fileExists(atPath: keepFilePath))
        XCTAssertFalse(fm.fileExists(atPath: dropImagePath))
        XCTAssertFalse(fm.fileExists(atPath: dropFilePath))

        let reloaded = AskAIHistoryStore(url: historyURL)
        await reloaded.loadIfNeeded()
        XCTAssertEqual(reloaded.threads.first?.title, "Updated title after edit")
        XCTAssertEqual(reloaded.threads.first?.turns.count, 1)
    }

    @MainActor
    func testControllerInlineEditEscapeCancelsEdit() async throws {
        let dir = FileManager.default.temporaryDirectory
            .appending(path: "AskAIEditEscape-\(UUID().uuidString)", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let store = AskAIStore(url: dir.appending(path: "ask-ai.json", directoryHint: .notDirectory))
        let historyStore = AskAIHistoryStore(url: dir.appending(path: "ask-ai-history.json", directoryHint: .notDirectory))
        let controller = AskAIController(store: store, historyStore: historyStore)

        let chat = ScriptedChat([[.content("Answer.")]])
        let profile = AskAIProfile(model: "qwen", systemPrompt: "", allowThinking: false, autoCopy: false)
        controller.conversation.begin(profile: profile, command: nil)
        XCTAssertTrue(controller.conversation.send("Original question", using: chat))
        try await waitUntilDone(controller.conversation)

        let turnID = try XCTUnwrap(controller.conversation.turns.first?.id)
        controller.beginEditingTurn(turnID)
        XCTAssertTrue(controller.isEditingTurn)
        XCTAssertEqual(controller.editingTurnID, turnID)
        XCTAssertEqual(controller.editingText, "Original question")

        controller.editingText = "Modified draft"
        controller.handle(.escape)

        XCTAssertFalse(controller.isEditingTurn)
        XCTAssertNil(controller.editingTurnID)
        XCTAssertEqual(controller.editingText, "")
        XCTAssertEqual(controller.conversation.turns.first?.question, "Original question")
    }

    private func makeTestModel(
        _ id: String,
        displayName: String? = nil,
        loaded: Bool = false,
        isLoading: Bool = false,
        modelType: String? = "llm",
        virtual: Bool = false
    ) -> ModelDTO {
        ModelDTO(
            id: id,
            displayName: displayName,
            modelPath: nil,
            loaded: loaded,
            isLoading: isLoading,
            estimatedSize: 0,
            estimatedSizeFormatted: nil,
            actualSize: nil,
            actualSizeFormatted: nil,
            pinned: nil,
            isDefault: nil,
            isFavorite: nil,
            engineType: nil,
            modelType: modelType,
            configModelType: nil,
            modelContextLength: nil,
            thinkingDefault: nil,
            dflashCompatible: nil,
            dflashCompatibilityReason: nil,
            mtpCompatible: nil,
            mtpCompatibilityReason: nil,
            qwen4PleSsdOffloadSupported: nil,
            qwen4PleSsdOffloadForced: nil,
            qwen4PleResidentBytes: nil,
            qwen4PleMmapBytes: nil,
            virtual: virtual,
            settings: nil
        )
    }

    @MainActor
    func testModelOptionsUseAliasesAndPreserveSavedIDs() throws {
        let installed = [
            try decodeModel(id: "mlx-community/qwen4", settingsAlias: "mlx-qwen4"),
            try decodeModel(id: "unsloth/qwen4", topLevelAlias: "unsloth-qwen4"),
            try decodeModel(id: "org/empty", settingsAlias: ""),
            try decodeModel(id: "org/plain"),
        ].map(AskAIModelOption.init)

        let withInstalledSelection = AskAIScreen.modelOptions(installed, current: "mlx-community/qwen4")
        XCTAssertEqual(withInstalledSelection.dropFirst().map(\.0), [
            "mlx-community/qwen4",
            "unsloth/qwen4",
            "org/empty",
            "org/plain",
        ])
        XCTAssertEqual(withInstalledSelection.dropFirst().map(\.1), [
            "mlx-qwen4",
            "unsloth-qwen4",
            "org/empty",
            "org/plain",
        ])

        let unloaded = AskAIScreen.modelOptions(nil, current: "saved/model")
        XCTAssertEqual(unloaded.dropFirst().map(\.0), ["saved/model"])
        XCTAssertEqual(unloaded.dropFirst().map(\.1), ["saved/model"])

        let uninstalled = AskAIScreen.modelOptions(installed, current: "removed/model")
        XCTAssertEqual(uninstalled[1].0, "removed/model")
        XCTAssertEqual(
            uninstalled[1].1,
            String(localized: "askai.model.missing",
                   defaultValue: "\("removed/model") (not installed)")
        )
        XCTAssertEqual(uninstalled.count, installed.count + 2)

        XCTAssertEqual(AskAIScreen.displayName(for: "unsloth/qwen4", in: installed), "unsloth-qwen4")
        XCTAssertEqual(AskAIScreen.displayName(for: "removed/model", in: installed), "removed/model")
    }

    @MainActor
    func testControllerDisplayNameResolvesAliasWhileKeepingRawModelIDs() throws {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("AskAIAliasTests-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let store = AskAIStore(url: dir.appendingPathComponent("ask-ai.json"))
        store.prefs.defaultModel = "mlx-community/qwen4"
        store.prefs.presets = [
            AskAIPreset(command: "tldr", model: "unsloth/qwen4"),
            AskAIPreset(command: "plain", model: "org/plain"),
        ]
        let controller = AskAIController(store: store)

        XCTAssertEqual(controller.pendingTarget?.model, "mlx-community/qwen4")
        XCTAssertEqual(controller.displayName(for: "mlx-community/qwen4"), "mlx-community/qwen4")

        controller.updateModelMetadata(from: [
            try decodeModel(id: "mlx-community/qwen4", settingsAlias: "mlx-qwen4"),
            try decodeModel(id: "unsloth/qwen4", topLevelAlias: "unsloth-qwen4"),
            try decodeModel(id: "org/plain", settingsAlias: ""),
        ])

        let defaultTarget = try XCTUnwrap(controller.pendingTarget)
        XCTAssertNil(defaultTarget.command)
        XCTAssertEqual(defaultTarget.model, "mlx-community/qwen4")
        XCTAssertEqual(controller.displayName(for: defaultTarget.model), "mlx-qwen4")

        controller.draft = "/tldr summarize this"
        let presetTarget = try XCTUnwrap(controller.pendingTarget)
        XCTAssertEqual(presetTarget.command, "tldr")
        XCTAssertEqual(presetTarget.model, "unsloth/qwen4")
        XCTAssertEqual(controller.displayName(for: presetTarget.model), "unsloth-qwen4")

        XCTAssertEqual(controller.displayName(for: "org/plain"), "org/plain")
        XCTAssertEqual(controller.displayName(for: "uninstalled/model"), "uninstalled/model")

        controller.updateModelMetadata(from: [
            try decodeModel(id: "mlx-community/qwen4", settingsAlias: ""),
        ])
        XCTAssertEqual(controller.displayName(for: "mlx-community/qwen4"), "mlx-community/qwen4")
    }

    private func decodeModel(
        id: String,
        settingsAlias: String? = nil,
        topLevelAlias: String? = nil
    ) throws -> ModelDTO {
        var json: [String: Any] = [
            "id": id,
            "loaded": false,
            "is_loading": false,
            "estimated_size": 0,
        ]
        if let settingsAlias {
            json["settings"] = ["model_alias": settingsAlias]
        }
        if let topLevelAlias {
            json["model_alias"] = topLevelAlias
        }
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        return try decoder.decode(ModelDTO.self, from: JSONSerialization.data(withJSONObject: json))
    }

    @MainActor
    func testHistoryDeletionStagesUndoPreservesDiskAndRestoresOrderAndActiveConversation() async throws {
        let dir = FileManager.default.temporaryDirectory
            .appending(path: "AskAIHistoryUndo-\(UUID().uuidString)", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let prefsURL = dir.appending(path: "ask-ai.json", directoryHint: .notDirectory)
        let historyURL = dir.appending(path: "ask-ai-history.json", directoryHint: .notDirectory)
        let store = AskAIStore(url: prefsURL)
        let historyStore = AskAIHistoryStore(url: historyURL, undoGraceDuration: .seconds(6))
        let controller = AskAIController(store: store, historyStore: historyStore)

        let profile = AskAIProfile(model: "vision-model", systemPrompt: "", allowThinking: false, autoCopy: false)
        let baseDate = Date().addingTimeInterval(-300)

        let oldestID = UUID()
        historyStore.upsert(AskAIHistoryThread(
            id: oldestID,
            title: "Oldest thread",
            createdAt: baseDate,
            updatedAt: baseDate,
            profile: profile,
            command: nil,
            turns: [AskAIHistoryTurn(id: UUID(), question: "Oldest", answer: "Oldest answer")]
        ))

        let image = try await makeTestAskAIImage()
        let file = AskAIFile(filename: "notes.txt", mimeType: "text/plain", data: Data("important".utf8))
        let chat = ScriptedChat([[.content("Middle answer")]])
        controller.selectSessionModel("vision-model")
        controller.conversation.begin(profile: profile, command: nil)
        XCTAssertTrue(controller.conversation.send("Middle question", images: [image], files: [file], using: chat))
        try await waitUntilDone(controller.conversation)
        let middleID = controller.conversation.id

        let newestID = UUID()
        historyStore.upsert(AskAIHistoryThread(
            id: newestID,
            title: "Newest thread",
            createdAt: Date().addingTimeInterval(60),
            updatedAt: Date().addingTimeInterval(60),
            profile: profile,
            command: nil,
            turns: [AskAIHistoryTurn(id: UUID(), question: "Newest", answer: "Newest answer")]
        ))
        await historyStore.flushAsync()

        XCTAssertEqual(historyStore.threads.map(\.id), [newestID, middleID, oldestID])

        let fm = FileManager.default
        let threadFileURL = historyStore.persistence.threadsDirectoryURL.appending(path: "\(middleID.uuidString).json", directoryHint: .notDirectory)
        let imageBlobURL = historyStore.persistence.blobsDirectoryURL.appending(path: "\(image.id.uuidString).jpg", directoryHint: .notDirectory)
        let fileBlobURL = historyStore.persistence.blobsDirectoryURL.appending(path: "\(file.id.uuidString).bin", directoryHint: .notDirectory)
        XCTAssertTrue(fm.fileExists(atPath: threadFileURL.path))
        XCTAssertTrue(fm.fileExists(atPath: imageBlobURL.path))
        XCTAssertTrue(fm.fileExists(atPath: fileBlobURL.path))

        // Deleting hides the thread and resets active conversation, but keeps files on disk during undo window.
        controller.deleteHistoryThread(middleID)
        XCTAssertEqual(historyStore.threads.map(\.id), [newestID, oldestID])
        XCTAssertEqual(historyStore.pendingDeletion?.thread.id, middleID)
        XCTAssertTrue(controller.conversation.isEmpty)
        XCTAssertNil(controller.sessionModelOverride)
        XCTAssertTrue(fm.fileExists(atPath: threadFileURL.path))
        XCTAssertTrue(fm.fileExists(atPath: imageBlobURL.path))
        XCTAssertTrue(fm.fileExists(atPath: fileBlobURL.path))

        // Clicking Undo restores original order and active conversation state with attachments.
        controller.undoHistoryDeletion()
        XCTAssertNil(historyStore.pendingDeletion)
        XCTAssertEqual(historyStore.threads.map(\.id), [newestID, middleID, oldestID])
        XCTAssertEqual(controller.conversation.id, middleID)
        XCTAssertEqual(controller.sessionModelOverride, "vision-model")
        let restoredTurn = try XCTUnwrap(controller.conversation.turns.first)
        XCTAssertEqual(restoredTurn.reply, "Middle answer")
        XCTAssertEqual(restoredTurn.files, [file])
        XCTAssertEqual(restoredTurn.images.first?.id, image.id)
    }

    @MainActor
    func testHistoryDeletionCommitsOnSecondDeletePopoverCloseAndTimerExpiry() async throws {
        let dir = FileManager.default.temporaryDirectory
            .appending(path: "AskAIHistoryUndoCommit-\(UUID().uuidString)", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let prefsURL = dir.appending(path: "ask-ai.json", directoryHint: .notDirectory)
        let historyURL = dir.appending(path: "ask-ai-history.json", directoryHint: .notDirectory)
        let store = AskAIStore(url: prefsURL)
        let historyStore = AskAIHistoryStore(url: historyURL, undoGraceDuration: .milliseconds(80))
        let controller = AskAIController(store: store, historyStore: historyStore)
        let profile = AskAIProfile(model: "qwen", systemPrompt: "", allowThinking: false, autoCopy: false)
        let baseDate = Date().addingTimeInterval(-300)

        var entries: [(threadID: UUID, fileID: UUID)] = []
        for i in 0..<3 {
            let threadID = UUID()
            let fileID = UUID()
            let date = baseDate.addingTimeInterval(TimeInterval(i * 10))
            historyStore.upsert(AskAIHistoryThread(
                id: threadID,
                title: "Thread \(i)",
                createdAt: date,
                updatedAt: date,
                profile: profile,
                command: nil,
                turns: [
                    AskAIHistoryTurn(
                        id: UUID(),
                        question: "Q \(i)",
                        files: [AskAIFile(id: fileID, filename: "doc-\(i).txt", mimeType: "text/plain", data: Data("data-\(i)".utf8))],
                        answer: "A \(i)"
                    ),
                ]
            ))
            entries.append((threadID, fileID))
        }
        await historyStore.flushAsync()

        let fm = FileManager.default
        let threadsDir = historyStore.persistence.threadsDirectoryURL
        let blobsDir = historyStore.persistence.blobsDirectoryURL

        func waitUntilDeleted(threadID: UUID, fileID: UUID) async throws {
            let threadPath = threadsDir.appending(path: "\(threadID.uuidString).json", directoryHint: .notDirectory).path
            let blobPath = blobsDir.appending(path: "\(fileID.uuidString).bin", directoryHint: .notDirectory).path
            let deadline = ContinuousClock.now + .seconds(3)
            while (fm.fileExists(atPath: threadPath) || fm.fileExists(atPath: blobPath)),
                  ContinuousClock.now < deadline {
                try await Task.sleep(for: .milliseconds(10))
            }
            XCTAssertFalse(fm.fileExists(atPath: threadPath))
            XCTAssertFalse(fm.fileExists(atPath: blobPath))
        }

        // 1. Deleting a second thread immediately commits the first staged deletion while keeping the second on disk.
        controller.showsHistory = true
        controller.deleteHistoryThread(entries[0].threadID)
        controller.deleteHistoryThread(entries[1].threadID)
        XCTAssertEqual(historyStore.pendingDeletion?.thread.id, entries[1].threadID)
        try await waitUntilDeleted(threadID: entries[0].threadID, fileID: entries[0].fileID)
        XCTAssertTrue(fm.fileExists(atPath: threadsDir.appending(path: "\(entries[1].threadID.uuidString).json", directoryHint: .notDirectory).path))
        XCTAssertTrue(fm.fileExists(atPath: blobsDir.appending(path: "\(entries[1].fileID.uuidString).bin", directoryHint: .notDirectory).path))

        // 2. Closing the history popover immediately commits the staged deletion.
        controller.showsHistory = false
        XCTAssertNil(historyStore.pendingDeletion)
        try await waitUntilDeleted(threadID: entries[1].threadID, fileID: entries[1].fileID)

        // 3. Letting the undo grace timer expire commits the deletion and runs garbage collection.
        controller.deleteHistoryThread(entries[2].threadID)
        XCTAssertEqual(historyStore.pendingDeletion?.thread.id, entries[2].threadID)
        XCTAssertTrue(fm.fileExists(atPath: threadsDir.appending(path: "\(entries[2].threadID.uuidString).json", directoryHint: .notDirectory).path))
        try await waitUntilDeleted(threadID: entries[2].threadID, fileID: entries[2].fileID)
        XCTAssertNil(historyStore.pendingDeletion)
    }

    func testStreamingMarkdownBlockSplittingConstructs() {
        // 1. Paragraphs, ATX headings, Setext headings, and consecutive blank lines.
        var basic = AskAIMarkdownBlockStream()
        basic.append("\n\n# Heading 1\n\nFirst paragraph.\nStill first.\n\n\nSetext Heading\n---\n\nTrailing tail")
        XCTAssertEqual(basic.completedBlocks, [
            AskAIMarkdownBlock(id: 0, markdown: "# Heading 1"),
            AskAIMarkdownBlock(id: 1, markdown: "First paragraph.\nStill first."),
            AskAIMarkdownBlock(id: 2, markdown: "Setext Heading\n---"),
        ])
        XCTAssertEqual(basic.activeTail, "Trailing tail")

        // 2. Fenced code blocks (backticks and tildes) with nested blank lines and nested fences.
        var fenced = AskAIMarkdownBlockStream()
        fenced.append("""
        Intro with ```inline``` code.

        ```swift
        func compute() -> Int {
            let a = 1

            let b = 2
            return a + b
        }
        ```

        ~~~~markdown
        ```swift
        let nested = true
        ```

        still inside tilde fence
        ~~~~

        After fences
        """)
        XCTAssertEqual(fenced.completedBlocks.count, 3)
        XCTAssertEqual(fenced.completedBlocks[0].markdown, "Intro with ```inline``` code.")
        XCTAssertTrue(fenced.completedBlocks[1].markdown.hasPrefix("```swift\n"))
        XCTAssertTrue(fenced.completedBlocks[1].markdown.contains("let a = 1\n\n    let b = 2"))
        XCTAssertTrue(fenced.completedBlocks[1].markdown.hasSuffix("```"))
        XCTAssertTrue(fenced.completedBlocks[2].markdown.hasPrefix("~~~~markdown\n"))
        XCTAssertTrue(fenced.completedBlocks[2].markdown.contains("still inside tilde fence"))
        XCTAssertTrue(fenced.completedBlocks[2].markdown.hasSuffix("~~~~"))
        XCTAssertEqual(fenced.activeTail, "After fences")

        // 3. Unclosed fence with nested blank lines stays in activeTail.
        var unclosed = AskAIMarkdownBlockStream()
        unclosed.append("Before\n\n```python\ndef f():\n\n    return 1\n\n    # still open")
        XCTAssertEqual(unclosed.completedBlocks, [AskAIMarkdownBlock(id: 0, markdown: "Before")])
        XCTAssertEqual(unclosed.activeTail, "```python\ndef f():\n\n    return 1\n\n    # still open")

        // 4. Tables stay in activeTail until closed by a blank line.
        var table = AskAIMarkdownBlockStream()
        table.append("| Col A | Col B |\n| --- | --- |\n| 1 | 2 |")
        XCTAssertTrue(table.completedBlocks.isEmpty)
        XCTAssertEqual(table.activeTail, "| Col A | Col B |\n| --- | --- |\n| 1 | 2 |")
        table.append("\n| 3 | 4 |\n\nSummary")
        XCTAssertEqual(table.completedBlocks, [
            AskAIMarkdownBlock(id: 0, markdown: "| Col A | Col B |\n| --- | --- |\n| 1 | 2 |\n| 3 | 4 |"),
        ])
        XCTAssertEqual(table.activeTail, "Summary")

        // 5. Blockquotes with internal `>` blank-quote lines stay intact until a truly blank line.
        var quote = AskAIMarkdownBlockStream()
        quote.append("> First line\n>\n> Second line\n\nNext paragraph")
        XCTAssertEqual(quote.completedBlocks, [
            AskAIMarkdownBlock(id: 0, markdown: "> First line\n>\n> Second line"),
        ])
        XCTAssertEqual(quote.activeTail, "Next paragraph")

        // 6. Tight lists stay in one block; loose lists split at blank lines until canonical finalization.
        var list = AskAIMarkdownBlockStream()
        list.append("- one\n- two\n- three\n\n1. first\n\n2. second")
        XCTAssertEqual(list.completedBlocks, [
            AskAIMarkdownBlock(id: 0, markdown: "- one\n- two\n- three"),
            AskAIMarkdownBlock(id: 1, markdown: "1. first"),
        ])
        XCTAssertEqual(list.activeTail, "2. second")

        // 7. CRLF line endings split across chunks.
        var crlf = AskAIMarkdownBlockStream()
        crlf.append("Line one\r")
        crlf.append("\n\r")
        crlf.append("\nLine two")
        XCTAssertEqual(crlf.completedBlocks, [AskAIMarkdownBlock(id: 0, markdown: "Line one")])
        XCTAssertEqual(crlf.activeTail, "Line two")
    }

    func testStreamingMarkdownAppendOnlyMutatesActiveTailAndKeepsCompletedBlocksImmutable() {
        let document = """
        # Overview

        First paragraph with **bold** and `inline`.

        ```swift
        struct Point {
            let x: Int

            let y: Int
        }
        ```

        | Key | Value |
        | --- | --- |
        | Latency | 12ms |

        > Quoted note
        >
        > Second quoted paragraph

        Final paragraph.
        """

        var stream = AskAIMarkdownBlockStream()
        var previousCompleted: [AskAIMarkdownBlock] = []
        var cursor = document.startIndex
        let chunkSizes = [5, 7, 3, 11, 4, 9]
        var step = 0

        while cursor < document.endIndex {
            let size = chunkSizes[step % chunkSizes.count]
            let next = document.index(cursor, offsetBy: size, limitedBy: document.endIndex) ?? document.endIndex
            let chunk = String(document[cursor..<next])
            let result = stream.append(chunk)

            // Previously finalized blocks must never change ID or content.
            XCTAssertGreaterThanOrEqual(stream.completedBlocks.count, previousCompleted.count)
            XCTAssertEqual(Array(stream.completedBlocks.prefix(previousCompleted.count)), previousCompleted)
            XCTAssertEqual(
                Array(stream.completedBlocks.dropFirst(previousCompleted.count)),
                result.newCompletedBlocks
            )
            for (offset, block) in stream.completedBlocks.enumerated() {
                XCTAssertEqual(block.id, offset)
            }
            previousCompleted = stream.completedBlocks
            cursor = next
            step += 1
        }

        XCTAssertEqual(stream.completedBlocks.count, 5)
        XCTAssertEqual(stream.activeTail, "Final paragraph.")

        stream.finalize(fullText: document)
        XCTAssertEqual(stream.canonicalDocument, document)
        XCTAssertTrue(stream.completedBlocks.isEmpty)
        XCTAssertTrue(stream.activeTail.isEmpty)
    }

    @MainActor
    func testStreamingObservationIsolatesHistoricalTurnsAndCompletedBlocks() async throws {
        let profile = AskAIProfile(model: "m", systemPrompt: "", allowThinking: false, autoCopy: false)
        let conversation = AskAIConversation()
        conversation.begin(profile: profile, command: nil)

        // Complete turn 0 so it becomes a historical turn.
        let initialChat = ScriptedChat([[.content("Historical answer.")]])
        XCTAssertTrue(conversation.send("First question", using: initialChat))
        try await waitUntilDone(conversation)
        let historicalRow = try XCTUnwrap(conversation.turnRows.first)

        // Start turn 1 with a controllable stream so we can inspect live streaming mutations.
        let streamControl = ControlledChat()
        XCTAssertTrue(conversation.send("Second question", using: streamControl))
        XCTAssertEqual(conversation.turnRows.count, 2)
        let activeRow = try XCTUnwrap(conversation.turnRows.last)

        let turnRowsChanged = ObservationFlag()
        let isStreamingChanged = ObservationFlag()
        let historicalChanged = ObservationFlag()
        let completedBlocksChanged = ObservationFlag()
        let activeTailChanged = ObservationFlag()

        withObservationTracking {
            _ = conversation.turnRows.count
        } onChange: {
            turnRowsChanged.mark()
        }
        withObservationTracking {
            _ = conversation.isStreaming
        } onChange: {
            isStreamingChanged.mark()
        }
        withObservationTracking {
            _ = historicalRow.answer
            _ = historicalRow.canonicalMarkdown
        } onChange: {
            historicalChanged.mark()
        }
        withObservationTracking {
            _ = activeRow.completedMarkdownBlocks.count
        } onChange: {
            completedBlocksChanged.mark()
        }
        withObservationTracking {
            _ = activeRow.activeMarkdownTail
        } onChange: {
            activeTailChanged.mark()
        }

        // Append a non-boundary delta directly via TurnRow (same path as 50 ms flush).
        activeRow.appendAnswer("Streaming paragraph without blank line")
        XCTAssertTrue(activeTailChanged.isMarked)
        XCTAssertFalse(completedBlocksChanged.isMarked)
        XCTAssertFalse(historicalChanged.isMarked)
        XCTAssertFalse(turnRowsChanged.isMarked)
        XCTAssertFalse(isStreamingChanged.isMarked)

        // Crossing a blank-line boundary invalidates completedMarkdownBlocks on the active turn only.
        activeRow.appendAnswer("\n\nNext block")
        XCTAssertTrue(completedBlocksChanged.isMarked)
        XCTAssertFalse(historicalChanged.isMarked)
        XCTAssertFalse(turnRowsChanged.isMarked)
        XCTAssertFalse(isStreamingChanged.isMarked)
        XCTAssertEqual(activeRow.completedMarkdownBlocks.count, 1)
        XCTAssertEqual(activeRow.activeMarkdownTail, "Next block")

        streamControl.finish()
        try await waitUntilDone(conversation)
    }

    @MainActor
    func testConversationFinishAndStopPreserveAnswerReplyAndSnapshots() async throws {
        let profile = AskAIProfile(model: "m", systemPrompt: "", allowThinking: false, autoCopy: false)
        let crossBlockAnswer = """
        See [GoMLX][ref] for details.

        1. First item

        2. Second item

        [ref]: https://example.com/gomlx
        """

        // 1. Normal completion finalizes canonical Markdown and preserves answer/reply/snapshot.
        let conversation = AskAIConversation()
        conversation.begin(profile: profile, command: nil)
        let chat = ScriptedChat([[.content(crossBlockAnswer)]])
        XCTAssertTrue(conversation.send("Links?", using: chat))
        try await waitUntilDone(conversation)

        let finishedRow = try XCTUnwrap(conversation.turnRows.first)
        let finishedTurn = try XCTUnwrap(conversation.turns.first)
        XCTAssertEqual(finishedTurn.answer, crossBlockAnswer)
        XCTAssertEqual(finishedTurn.reply, crossBlockAnswer)
        XCTAssertEqual(finishedRow.canonicalMarkdown, crossBlockAnswer)
        XCTAssertTrue(finishedRow.completedMarkdownBlocks.isEmpty)
        XCTAssertTrue(finishedRow.activeMarkdownTail.isEmpty)
        let snapshot = try XCTUnwrap(conversation.snapshot())
        XCTAssertEqual(snapshot.turns.first?.answer, crossBlockAnswer)
        XCTAssertEqual(snapshot.turns.first?.replyStart, 0)

        // 2. Stopping mid-stream finalizes the partial answer cleanly and preserves snapshot parity.
        let controlled = ControlledChat()
        let expectedPartial = "First block\n\n```swift\nlet partial = 1\nlet more = 2"
        XCTAssertTrue(conversation.send("Partial?", using: controlled))
        controlled.yield(.content("First block\n\n```swift\nlet partial = 1"))
        try await Task.sleep(for: .milliseconds(60))
        controlled.yield(.content("\nlet more = 2"))
        let deadline = ContinuousClock.now + .seconds(2)
        while conversation.turnRows.last?.answer != expectedPartial, ContinuousClock.now < deadline {
            try await Task.sleep(for: .milliseconds(10))
        }
        conversation.stop()

        let stoppedRow = try XCTUnwrap(conversation.turnRows.last)
        let stoppedTurn = try XCTUnwrap(conversation.turns.last)
        XCTAssertFalse(conversation.isStreaming)
        XCTAssertFalse(stoppedTurn.isStreaming)
        XCTAssertTrue(stoppedTurn.wasStopped)
        XCTAssertEqual(stoppedTurn.answer, expectedPartial)
        XCTAssertEqual(stoppedTurn.reply, stoppedTurn.answer)
        XCTAssertEqual(stoppedRow.canonicalMarkdown, stoppedTurn.answer)
        XCTAssertTrue(stoppedRow.completedMarkdownBlocks.isEmpty)
        XCTAssertTrue(stoppedRow.activeMarkdownTail.isEmpty)
        XCTAssertEqual(conversation.snapshot()?.turns.last?.answer, stoppedTurn.answer)
        XCTAssertEqual(conversation.snapshot()?.turns.last?.wasStopped, true)
    }

    func testLazyTranscriptSizingClampsWithoutCollapseOrFlicker() {
        // Empty transcript collapses to 0.
        XCTAssertEqual(AskAITranscriptSizing.frameHeight(trackedHeight: 0, maxHeight: 480, isEmpty: true), 0)
        // Non-empty transcript starts with a non-zero floor so LazyVStack materializes content.
        XCTAssertEqual(
            AskAITranscriptSizing.frameHeight(trackedHeight: 0, maxHeight: 480, isEmpty: false),
            AskAITranscriptSizing.minimumViewportHeight
        )
        // During streaming, transient downward LazyVStack measurements are ignored.
        let grown = AskAITranscriptSizing.nextHeight(
            current: 260,
            measured: 180,
            maxHeight: 480,
            isStreaming: true,
            turnCount: 1
        )
        XCTAssertEqual(grown, 260)
        let capped = AskAITranscriptSizing.nextHeight(
            current: 260,
            measured: 620,
            maxHeight: 480,
            isStreaming: true,
            turnCount: 1
        )
        XCTAssertEqual(capped, 480)
        // Multi-turn transcript stays steady at maxHeight when off-screen rows virtualize.
        let steady = AskAITranscriptSizing.nextHeight(
            current: 480,
            measured: 390,
            maxHeight: 480,
            isStreaming: false,
            turnCount: 10
        )
        XCTAssertEqual(steady, 480)
        // Single-turn non-streaming transcript can shrink cleanly.
        let shrunk = AskAITranscriptSizing.nextHeight(
            current: 300,
            measured: 140,
            maxHeight: 480,
            isStreaming: false,
            turnCount: 1
        )
        XCTAssertEqual(shrunk, 140)
    }

    @MainActor
    func testStreamingMarkdownPerformanceBenchmark() {
        func makeMarkdownDocument(targetBytes: Int) -> String {
            let section = """
            ## Section Header

            Streaming performance matters when local MLX inference runs alongside UI updates on macOS.

            ```swift
            func benchmarkStep(index: Int) -> Int {
                let value = index * 2

                return value + 1
            }
            ```

            | Metric | Value |
            | --- | --- |
            | Tokens/s | 84.2 |
            | Latency | 11.8ms |

            > Blockquote note with multiple lines
            >
            > Preserved until closed by a blank line.

            """
            var out = ""
            out.reserveCapacity(targetBytes + section.utf8.count)
            while out.utf8.count < targetBytes {
                out += section
            }
            return out
        }

        func chunked(_ text: String, chunkSize: Int) -> [String] {
            var chunks: [String] = []
            var cursor = text.startIndex
            while cursor < text.endIndex {
                let next = text.index(cursor, offsetBy: chunkSize, limitedBy: text.endIndex) ?? text.endIndex
                chunks.append(String(text[cursor..<next]))
                cursor = next
            }
            return chunks
        }

        let sizes = [2_048, 10_240, 30_720]
        let transcriptTurnCounts = [1, 10]
        let clock = ContinuousClock()

        for turnCount in transcriptTurnCounts {
            for targetBytes in sizes {
                let doc = makeMarkdownDocument(targetBytes: targetBytes)
                let chunks = chunked(doc, chunkSize: 64)

                // Legacy path: full-document MarkdownUI parse on every flush.
                var legacyCharsParsed = 0
                var legacyAccumulated = ""
                let legacyDuration = clock.measure {
                    for chunk in chunks {
                        legacyAccumulated += chunk
                        legacyCharsParsed += legacyAccumulated.utf8.count
                        _ = AskAIMarkdownParser.renderPlainTextByteCount(legacyAccumulated)
                    }
                }

                // New path: incremental block split + parse completed blocks once + active tail + 1 canonical pass.
                var historicalRows = (0..<max(0, turnCount - 1)).map { idx in
                    AskAIConversation.TurnRow(
                        question: "Q\(idx)",
                        answer: "Completed turn \(idx)",
                        isStreaming: false
                    )
                }
                let activeRow = AskAIConversation.TurnRow(question: "Active Q", isStreaming: true)
                historicalRows.append(activeRow)

                var incrementalCharsParsed = 0
                var lastCompletedCount = 0
                let incrementalDuration = clock.measure {
                    for chunk in chunks {
                        activeRow.appendAnswer(chunk)
                        let completed = activeRow.completedMarkdownBlocks
                        if completed.count > lastCompletedCount {
                            for block in completed[lastCompletedCount...] {
                                incrementalCharsParsed += block.markdown.utf8.count
                                _ = AskAIMarkdownParser.renderPlainTextByteCount(block.markdown)
                            }
                            lastCompletedCount = completed.count
                        }
                        if !activeRow.activeMarkdownTail.isEmpty {
                            incrementalCharsParsed += activeRow.activeMarkdownTail.utf8.count
                            _ = AskAIMarkdownParser.renderPlainTextByteCount(activeRow.activeMarkdownTail)
                        }
                    }
                    activeRow.finalizeMarkdown()
                    if let canonical = activeRow.canonicalMarkdown {
                        incrementalCharsParsed += canonical.utf8.count
                        _ = AskAIMarkdownParser.renderPlainTextByteCount(canonical)
                    }
                }

                XCTAssertEqual(historicalRows.count, turnCount)
                XCTAssertEqual(activeRow.answer, doc)
                XCTAssertEqual(
                    AskAIMarkdownParser.renderPlainTextByteCount(activeRow.canonicalMarkdown ?? ""),
                    AskAIMarkdownParser.renderPlainTextByteCount(doc)
                )

                // Verify asymptotic O(N^2) -> O(N) reduction in parsed Markdown volume.
                if targetBytes >= 10_240 {
                    XCTAssertLessThan(
                        Double(incrementalCharsParsed),
                        Double(legacyCharsParsed) * 0.25,
                        "Expected >=4x reduction in parsed bytes at \(targetBytes)B (\(turnCount)-turn)"
                    )
                }
                if targetBytes >= 30_720 {
                    XCTAssertLessThan(
                        incrementalDuration,
                        legacyDuration,
                        "Expected incremental streaming to beat legacy full-document reparse at 30 KB (\(turnCount)-turn)"
                    )
                }
            }
        }
    }

    func testPrivacySettingsURLs() {
        XCTAssertEqual(
            PrivacySettings.url(pane: nil)?.absoluteString,
            "x-apple.systempreferences:com.apple.settings.PrivacySecurity.extension"
        )
        XCTAssertEqual(
            PrivacySettings.url()?.absoluteString,
            "x-apple.systempreferences:com.apple.settings.PrivacySecurity.extension"
        )
        XCTAssertEqual(
            PrivacySettings.url(pane: "Privacy_ScreenCapture")?.absoluteString,
            "x-apple.systempreferences:com.apple.settings.PrivacySecurity.extension?Privacy_ScreenCapture"
        )
        XCTAssertEqual(
            PrivacySettings.url(pane: "Privacy_Microphone")?.absoluteString,
            "x-apple.systempreferences:com.apple.settings.PrivacySecurity.extension?Privacy_Microphone"
        )
    }

    @MainActor
    private func waitUntilDone(_ conversation: AskAIConversation) async throws {
        let deadline = ContinuousClock.now + .seconds(5)
        while conversation.isStreaming, ContinuousClock.now < deadline {
            try await Task.sleep(for: .milliseconds(5))
        }
        XCTAssertFalse(conversation.isStreaming)
    }
}

private final class FailingOnceChat: ChatStreaming, @unchecked Sendable {
    private let lock = NSLock()
    private let error: Error
    private let reply: [ChatStreamEvent]
    private var attempts = 0
    private var sent: [[String: Any]] = []

    init(error: Error, reply: [ChatStreamEvent]) {
        self.error = error
        self.reply = reply
    }

    var bodies: [[String: Any]] { lock.withLock { sent } }

    func stream(_ body: ChatCompletionBody) -> AsyncThrowingStream<ChatStreamEvent, Error> {
        let json = (try? body.encoded()).flatMap { try? JSONSerialization.jsonObject(with: $0) as? [String: Any] }
        let shouldFail = lock.withLock {
            sent.append(json ?? [:])
            attempts += 1
            return attempts == 1
        }
        return AsyncThrowingStream { continuation in
            if shouldFail {
                continuation.finish(throwing: self.error)
            } else {
                self.reply.forEach { continuation.yield($0) }
                continuation.finish()
            }
        }
    }
}

/// Replies with the next scripted events per request; the last script repeats.
private final class ScriptedChat: ChatStreaming, @unchecked Sendable {
    private let lock = NSLock()
    private var scripts: [[ChatStreamEvent]]
    private var sent: [[String: Any]] = []

    init(_ scripts: [[ChatStreamEvent]]) {
        self.scripts = scripts
    }

    var bodies: [[String: Any]] { lock.withLock { sent } }

    func stream(_ body: ChatCompletionBody) -> AsyncThrowingStream<ChatStreamEvent, Error> {
        let json = (try? body.encoded()).flatMap { try? JSONSerialization.jsonObject(with: $0) as? [String: Any] }
        let events = lock.withLock {
            sent.append(json ?? [:])
            return scripts.count > 1 ? scripts.removeFirst() : scripts[0]
        }
        return AsyncThrowingStream { continuation in
            events.forEach { continuation.yield($0) }
            continuation.finish()
        }
    }
}

private final class ObservationFlag: @unchecked Sendable {
    private let lock = NSLock()
    private var marked = false

    var isMarked: Bool { lock.withLock { marked } }

    func mark() {
        lock.withLock { marked = true }
    }
}

private final class ControlledChat: ChatStreaming, @unchecked Sendable {
    private let lock = NSLock()
    private var continuation: AsyncThrowingStream<ChatStreamEvent, Error>.Continuation?
    private var pendingEvents: [ChatStreamEvent] = []
    private var finished = false

    func stream(_ body: ChatCompletionBody) -> AsyncThrowingStream<ChatStreamEvent, Error> {
        AsyncThrowingStream { continuation in
            let (buffered, alreadyFinished) = self.lock.withLock {
                self.continuation = continuation
                let events = self.pendingEvents
                self.pendingEvents = []
                return (events, self.finished)
            }
            for event in buffered {
                continuation.yield(event)
            }
            if alreadyFinished {
                continuation.finish()
            }
        }
    }

    func yield(_ event: ChatStreamEvent) {
        let cont = lock.withLock { () -> AsyncThrowingStream<ChatStreamEvent, Error>.Continuation? in
            if let continuation {
                return continuation
            }
            pendingEvents.append(event)
            return nil
        }
        cont?.yield(event)
    }

    func finish() {
        let cont = lock.withLock { () -> AsyncThrowingStream<ChatStreamEvent, Error>.Continuation? in
            finished = true
            return continuation
        }
        cont?.finish()
    }
}

private struct StubToolRunner: AskAIToolRunning {
    func run(_ call: ChatToolCall) async -> AskAIToolResult {
        AskAIToolResult(text: #"{"ok":true,"results":[]}"#)
    }
}

private final class MCPStubURLProtocol: URLProtocol, @unchecked Sendable {
    private static let lock = NSLock()
    nonisolated(unsafe) private static var handler: (@Sendable (URLRequest) -> (Int, Data))?

    static func setHandler(_ newHandler: @escaping @Sendable (URLRequest) -> (Int, Data)) {
        lock.withLock { handler = newHandler }
    }

    static func reset() {
        lock.withLock { handler = nil }
    }

    static func readBody(from request: URLRequest) -> Data {
        if let body = request.httpBody { return body }
        guard let stream = request.httpBodyStream else { return Data() }
        stream.open()
        defer { stream.close() }
        var data = Data()
        var buffer = [UInt8](repeating: 0, count: 4096)
        while stream.hasBytesAvailable {
            let count = stream.read(&buffer, maxLength: buffer.count)
            if count <= 0 { break }
            data.append(buffer, count: count)
        }
        return data
    }

    override class func canInit(with request: URLRequest) -> Bool {
        request.url?.host == "mcp.test"
    }

    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }
    override func stopLoading() {}

    override func startLoading() {
        let current = Self.lock.withLock { Self.handler }
        let (status, data) = current?(request) ?? (404, Data())
        let response = HTTPURLResponse(
            url: request.url!,
            statusCode: status,
            httpVersion: nil,
            headerFields: ["Content-Type": "application/json"]
        )!
        client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
        client?.urlProtocol(self, didLoad: data)
        client?.urlProtocolDidFinishLoading(self)
    }
}

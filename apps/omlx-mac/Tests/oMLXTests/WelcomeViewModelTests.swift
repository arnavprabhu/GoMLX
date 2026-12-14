// WelcomeViewModel drives the first-run wizard. The interesting behaviors
// are validation gates (storage + api-key) feeding `lastError`, the
// intro → setup → complete state, and the Start Server validation path.

import XCTest
@testable import oMLX

@MainActor
final class WelcomeViewModelTests: XCTestCase {

    /// Resolve the expectation the way the app does, through the main
    /// bundle. Pinning English here fails on any non-English host, and the
    /// point of the assertion is the key mapping, not the language.
    private static func localized(_ key: String, _ fallback: String) -> String {
        NSLocalizedString(key, bundle: .main, value: fallback, comment: "")
    }

    // AppServices uses a weak reference to its services on WelcomeViewModel,
    // so the test must keep a strong reference for the lifetime of each case.
    private var services: AppServices!

    private func makeVM(basePath: String = "/Users/Fido/.omlx",
                        modelDir: String  = "/Users/Fido/.omlx/models",
                        port: Int = 8000,
                        apiKey: String? = nil) -> WelcomeViewModel {
        let cfg = AppConfig(
            bindAddress: "127.0.0.1",
            port: port,
            apiKey: apiKey,
            basePath: basePath,
            modelDir: modelDir,
            hfEndpoint: ""
        )
        services = AppServices(config: cfg, server: nil)
        return WelcomeViewModel(services: services, server: nil)
    }

    // MARK: - flow

    func testStartsOnIntroStep() {
        let vm = makeVM()
        XCTAssertEqual(vm.step, .intro)
    }

    func testBeginSetupAdvancesToSetupAndClearsError() {
        let vm = makeVM()
        vm.apiKey = "abc"
        XCTAssertFalse(vm.validateApiKey())
        XCTAssertNotNil(vm.lastError)
        vm.beginSetup()
        XCTAssertEqual(vm.step, .setup)
        XCTAssertNil(vm.lastError)
    }

    func testDefaultPortIs8000() {
        let vm = makeVM()
        XCTAssertEqual(vm.portText, "8000")
    }

    func testFreshInstallPrefillsValidRandomApiKey() {
        let vm = makeVM(apiKey: nil)
        XCTAssertTrue(vm.apiKey.hasPrefix(APIKeyGenerator.prefix))
        XCTAssertTrue(vm.validateSetup())
        XCTAssertNil(vm.lastError)
    }

    func testExistingApiKeyIsPreserved() {
        let vm = makeVM(apiKey: "existing-key-123")
        XCTAssertEqual(vm.apiKey, "existing-key-123")
    }

    func testEvaluateHealthStateDistinguishesRunningFailedStoppedAndStarting() {
        XCTAssertEqual(WelcomeViewModel.evaluateHealthState(.running(pid: 42)), .healthy)
        XCTAssertEqual(WelcomeViewModel.evaluateHealthState(.failed(message: "crash")), .failed("crash"))
        if case .failed = WelcomeViewModel.evaluateHealthState(.stopped) {
            // expected
        } else {
            XCTFail("Expected .stopped during startup to evaluate as .failed")
        }
        XCTAssertNil(WelcomeViewModel.evaluateHealthState(.starting))
        XCTAssertNil(WelcomeViewModel.evaluateHealthState(.unresponsive(pid: 42)))
    }

    // MARK: - validateSetup

    func testValidateSetupHappyPath() {
        let vm = makeVM()
        vm.apiKey = "secret-key"
        XCTAssertTrue(vm.validateSetup())
        XCTAssertNil(vm.lastError)
    }

    func testValidateSetupFailsOnEmptyBase() {
        let vm = makeVM()
        vm.basePath = "   "
        vm.apiKey = "secret-key"
        XCTAssertFalse(vm.validateSetup())
        XCTAssertEqual(vm.lastError, Self.localized("welcome.error.base_dir_required", "Base directory is required."))
    }

    func testValidateSetupFailsOnInvalidPort() {
        let vm = makeVM()
        vm.apiKey = "secret-key"
        vm.portText = "0"
        XCTAssertFalse(vm.validateSetup())
        XCTAssertEqual(vm.lastError, Self.localized("welcome.error.port_out_of_range", "Port must be a number between 1 and 65535."))
    }

    func testValidateSetupFailsOnPortNonNumeric() {
        let vm = makeVM()
        vm.apiKey = "secret-key"
        vm.portText = "abc"
        XCTAssertFalse(vm.validateSetup())
        XCTAssertEqual(vm.lastError, Self.localized("welcome.error.port_out_of_range", "Port must be a number between 1 and 65535."))
    }

    func testValidateSetupFailsOnShortApiKey() {
        let vm = makeVM()
        vm.apiKey = "abc"
        XCTAssertFalse(vm.validateSetup())
        XCTAssertEqual(vm.lastError, Self.localized("welcome.error.key_too_short", "API key must be at least 4 characters."))
    }

    func testValidateSetupFailsOnApiKeyWhitespace() {
        let vm = makeVM()
        // 4+ chars but a space inside — server-side validator rejects.
        vm.apiKey = "ab cd"
        XCTAssertFalse(vm.validateSetup())
        XCTAssertEqual(vm.lastError, Self.localized("welcome.error.key_whitespace", "API key must not contain whitespace."))
    }

    func testValidateSetupFailsOnApiKeyNonPrintable() {
        let vm = makeVM()
        vm.apiKey = "abcd\u{007F}"   // DEL char, outside printable ASCII
        XCTAssertFalse(vm.validateSetup())
        XCTAssertEqual(vm.lastError, Self.localized("welcome.error.key_non_ascii", "API key must contain only printable ASCII."))
    }

    func testKeylessLocalModeSkipsApiKeyValidationAndClearsConfiguredKey() {
        let vm = makeVM()
        vm.keylessLocalMode = true
        vm.apiKey = ""
        XCTAssertTrue(vm.validateSetup())
        XCTAssertNil(vm.lastError)
        XCTAssertNil(vm.configuredApiKey)
    }

    func testKeylessLocalModeStillValidatesStorage() {
        let vm = makeVM()
        vm.keylessLocalMode = true
        vm.apiKey = ""
        vm.portText = "0"
        XCTAssertFalse(vm.validateSetup())
        XCTAssertEqual(vm.lastError, Self.localized("welcome.error.port_out_of_range", "Port must be a number between 1 and 65535."))
    }

    func testConfiguredApiKeyReturnsTrimmedKeyWhenNotKeyless() {
        let vm = makeVM()
        vm.keylessLocalMode = false
        vm.apiKey = "  omlx-secret-123  "
        XCTAssertEqual(vm.configuredApiKey, "omlx-secret-123")
    }

    // MARK: - starterModel

    func testSkipStarterModelAdvancesToCompleteAndClearsError() {
        let vm = makeVM()
        vm.step = .starterModel
        vm.starterError = "Offline"

        vm.skipStarterModel()

        XCTAssertEqual(vm.step, .complete)
        XCTAssertNil(vm.starterError)
        XCTAssertNil(vm.downloadedStarterModelID)
    }

    func testSelectStarterModelsDeduplicatesFiltersNonChatAndCapsAtThree() throws {
        let json = #"""
        {
          "device": {
            "chip": "Apple M3 Pro",
            "generation": "M3",
            "variant": "Pro",
            "gpu_cores": 18,
            "memory_bytes": 38654705664,
            "bandwidth_gbps": 150,
            "prefers_fp16": false
          },
          "memory": {
            "total_bytes": 38654705664,
            "tier": "standard",
            "guard_enabled": true,
            "reserve_bytes": 8589934592,
            "static_ceiling_bytes": 30064771072,
            "wired_limit_set": false,
            "binding": "guard",
            "scenarios": {
              "now": { "tier": "standard", "metal_cap_bytes": 25769803776, "ceiling_bytes": 25769803776, "usable_bytes": 25769803776 },
              "memory_guard": { "tier": "standard", "metal_cap_bytes": 25769803776, "ceiling_bytes": 25769803776, "usable_bytes": 25769803776 },
              "wired_limit": { "tier": "standard", "metal_cap_bytes": 25769803776, "ceiling_bytes": 25769803776, "usable_bytes": 25769803776 },
              "both": { "tier": "standard", "metal_cap_bytes": 25769803776, "ceiling_bytes": 25769803776, "usable_bytes": 25769803776 }
            }
          },
          "sections": {
            "best": [
              {
                "repo_id": "mlx-community/bge-embed",
                "name": "bge-embed",
                "model_type": "embedding",
                "level": 4,
                "fp16": false,
                "mtp": false,
                "vision": false,
                "audio": false,
                "moe": false,
                "total_params": 300000000,
                "active_params": 300000000,
                "downloads": 1000,
                "download_bytes": 600000000,
                "resident_bytes": 700000000,
                "table_on_ssd": false,
                "table_bytes": 0,
                "max_context": 512,
                "model_max_context": 512,
                "smarts": 50,
                "smarts_level": 50,
                "speed_level": 5,
                "tokens_per_second": 200,
                "base_name": "bge",
                "relative_speed": 1.0
              },
              {
                "repo_id": "mlx-community/Qwen3-8B-4bit",
                "name": "Qwen3-8B-4bit",
                "model_type": "llm",
                "level": 4,
                "fp16": false,
                "mtp": false,
                "vision": false,
                "audio": false,
                "moe": false,
                "total_params": 8000000000,
                "active_params": 8000000000,
                "downloads": 50000,
                "download_bytes": 5261334937,
                "resident_bytes": 5261334937,
                "table_on_ssd": false,
                "table_bytes": 0,
                "max_context": 32768,
                "model_max_context": 32768,
                "smarts": 80,
                "smarts_level": 80,
                "speed_level": 4,
                "tokens_per_second": 45,
                "base_name": "Qwen3-8B",
                "relative_speed": 1.0
              }
            ],
            "faster": [
              {
                "repo_id": "mlx-community/Qwen3-8B-4bit",
                "name": "Qwen3-8B-4bit",
                "model_type": "llm",
                "level": 4,
                "fp16": false,
                "mtp": false,
                "vision": false,
                "audio": false,
                "moe": false,
                "total_params": 8000000000,
                "active_params": 8000000000,
                "downloads": 50000,
                "download_bytes": 5261334937,
                "resident_bytes": 5261334937,
                "table_on_ssd": false,
                "table_bytes": 0,
                "max_context": 32768,
                "model_max_context": 32768,
                "smarts": 80,
                "smarts_level": 80,
                "speed_level": 4,
                "tokens_per_second": 45,
                "base_name": "Qwen3-8B",
                "relative_speed": 1.0
              },
              {
                "repo_id": "mlx-community/Llama-3.2-3B-Instruct-4bit",
                "name": "Llama-3.2-3B-Instruct-4bit",
                "model_type": "llm",
                "level": 4,
                "fp16": false,
                "mtp": false,
                "vision": false,
                "audio": false,
                "moe": false,
                "total_params": 3000000000,
                "active_params": 3000000000,
                "downloads": 40000,
                "download_bytes": 2254857830,
                "resident_bytes": 2254857830,
                "table_on_ssd": false,
                "table_bytes": 0,
                "max_context": 32768,
                "model_max_context": 32768,
                "smarts": 70,
                "smarts_level": 70,
                "speed_level": 5,
                "tokens_per_second": 90,
                "base_name": "Llama-3.2-3B",
                "relative_speed": 2.0
              }
            ],
            "bigger": [
              {
                "repo_id": "mlx-community/Gemma-3-12B-4bit",
                "name": "Gemma-3-12B-4bit",
                "model_type": "vlm",
                "level": 4,
                "fp16": false,
                "mtp": false,
                "vision": true,
                "audio": false,
                "moe": false,
                "total_params": 12000000000,
                "active_params": 12000000000,
                "downloads": 30000,
                "download_bytes": 7945689497,
                "resident_bytes": 22000000000,
                "table_on_ssd": false,
                "table_bytes": 0,
                "max_context": 32768,
                "model_max_context": 32768,
                "smarts": 85,
                "smarts_level": 85,
                "speed_level": 3,
                "tokens_per_second": 25,
                "base_name": "Gemma-3-12B",
                "relative_speed": 0.6
              },
              {
                "repo_id": "mlx-community/Extra-Model-4bit",
                "name": "Extra-Model-4bit",
                "model_type": "llm",
                "level": 4,
                "fp16": false,
                "mtp": false,
                "vision": false,
                "audio": false,
                "moe": false,
                "total_params": 14000000000,
                "active_params": 14000000000,
                "downloads": 10000,
                "download_bytes": 8000000000,
                "resident_bytes": 9000000000,
                "table_on_ssd": false,
                "table_bytes": 0,
                "max_context": 32768,
                "model_max_context": 32768,
                "smarts": 86,
                "smarts_level": 86,
                "speed_level": 3,
                "tokens_per_second": 20,
                "base_name": "Extra-Model",
                "relative_speed": 0.5
              }
            ],
            "precise": [],
            "unlock": []
          }
        }
        """#
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        let response = try decoder.decode(HFRecommendationsResponse.self, from: Data(json.utf8))

        let selected = WelcomeViewModel.selectStarterModels(from: response, limit: 3)
        XCTAssertEqual(selected.map(\.repoId), [
            "mlx-community/Qwen3-8B-4bit",
            "mlx-community/Llama-3.2-3B-Instruct-4bit",
            "mlx-community/Gemma-3-12B-4bit",
        ])

        let usable = response.memory.scenarios.now.usableBytes
        XCTAssertEqual(WelcomeViewModel.starterFitStatus(for: selected[0], usableBytes: usable), .safe)
        XCTAssertEqual(WelcomeViewModel.starterFitStatus(for: selected[2], usableBytes: usable), .warning)
    }
}

// Unit tests for GlobalSettingsDTO.SystemInfo usable-memory decoding and
// MemoryFitEvaluator parity with the web dashboard formula
// (`apps/omlx-web/omlx_web/static/js/dashboard.js:L9419-L9458`).

import XCTest
@testable import oMLX

final class MemoryFitEvaluatorTests: XCTestCase {

    private static let gib: Int64 = 1_073_741_824
    private static let mib: Int64 = 1_048_576

    private let decoder: JSONDecoder = {
        let d = JSONDecoder()
        d.keyDecodingStrategy = .convertFromSnakeCase
        return d
    }()

    // MARK: - GlobalSettingsDTO.SystemInfo decoding

    func testSystemInfoDecodesUsableMemoryFields() throws {
        let json = """
        {
            "total_memory_bytes": 38654705664,
            "total_memory": "36.00 GB",
            "usable_memory_bytes": 25769803776,
            "usable_memory_formatted": "24.00 GB",
            "memory_ceiling_bytes": 28991029248,
            "memory_binding_limit": "metal"
        }
        """
        let sys = try decoder.decode(
            GlobalSettingsDTO.SystemInfo.self,
            from: Data(json.utf8)
        )
        XCTAssertEqual(sys.totalMemoryBytes, 38_654_705_664)
        XCTAssertEqual(sys.usableMemoryBytes, 25_769_803_776)
        XCTAssertEqual(sys.usableMemoryFormatted, "24.00 GB")
        XCTAssertEqual(sys.memoryCeilingBytes, 28_991_029_248)
        XCTAssertEqual(sys.memoryBindingLimit, "metal")
    }

    func testSystemInfoDecodesLegacyPayloadWithoutUsableMemoryFields() throws {
        let json = """
        {
            "total_memory_bytes": 68719476736,
            "total_memory": "64.00 GB"
        }
        """
        let sys = try decoder.decode(
            GlobalSettingsDTO.SystemInfo.self,
            from: Data(json.utf8)
        )
        XCTAssertEqual(sys.totalMemoryBytes, 68_719_476_736)
        XCTAssertNil(sys.usableMemoryBytes)
        XCTAssertNil(sys.usableMemoryFormatted)
        XCTAssertNil(sys.memoryCeilingBytes)
        XCTAssertNil(sys.memoryBindingLimit)
    }

    func testMemoryFitBudgetFromGlobalSettings() throws {
        let json = """
        {
            "server": {
                "host": "127.0.0.1",
                "port": 8080,
                "log_level": "info",
                "server_aliases": []
            },
            "memory": {
                "prefill_memory_guard": true,
                "memory_guard_tier": "aggressive"
            },
            "system": {
                "total_memory_bytes": 38654705664,
                "usable_memory_bytes": 25769803776,
                "usable_memory_formatted": "24.0 GB",
                "memory_ceiling_bytes": 28991029248,
                "memory_binding_limit": "dynamic"
            }
        }
        """
        let settings = try decoder.decode(GlobalSettingsDTO.self, from: Data(json.utf8))
        let budget = MemoryFitBudget(settings: settings)
        XCTAssertEqual(budget.effectiveUsableBytes, 25_769_803_776)
        XCTAssertEqual(budget.displayUsableMemory, "24.0 GB")
        XCTAssertEqual(budget.memoryGuardTier, "aggressive")
        XCTAssertEqual(budget.memoryBindingLimit, "dynamic")
    }

    func testModelCardDTODecodesSizeBytes() throws {
        let json = """
        {
            "model_card": "# Model",
            "size": 4500000000,
            "size_formatted": "4.2 GB"
        }
        """
        let dto = try decoder.decode(ModelCardDTO.self, from: Data(json.utf8))
        XCTAssertEqual(dto.size, 4_500_000_000)
        XCTAssertEqual(dto.sizeFormatted, "4.2 GB")
    }

    // MARK: - MemoryFitEvaluator formula & boundaries

    func testEstimateModelMemoryBytesMatchesWebFormula() {
        // round(sizeBytes * 1.05) + 512 MiB
        let size: Int64 = 10 * Self.gib
        let expected = Int64((Double(size) * 1.05).rounded()) + 512 * Self.mib
        XCTAssertEqual(MemoryFitEvaluator.estimateModelMemoryBytes(sizeBytes: size), expected)
        XCTAssertEqual(MemoryFitEvaluator.estimateModelMemoryBytes(sizeBytes: 0), 0)
        XCTAssertEqual(MemoryFitEvaluator.estimateModelMemoryBytes(sizeBytes: -100), 0)
        XCTAssertEqual(MemoryFitEvaluator.estimateModelMemoryBytes(sizeBytes: nil), 0)
    }

    func testUsableBudgetFallsBackTo75PercentOfTotalMemory() {
        let total: Int64 = 64 * Self.gib
        let legacyBudget = MemoryFitBudget(totalMemoryBytes: total)
        XCTAssertEqual(
            MemoryFitEvaluator.usableMemoryBudgetBytes(for: legacyBudget),
            Int64(floor(Double(total) * 0.75))
        )

        let zeroUsableBudget = MemoryFitBudget(usableMemoryBytes: 0, totalMemoryBytes: total)
        XCTAssertEqual(
            MemoryFitEvaluator.usableMemoryBudgetBytes(for: zeroUsableBudget),
            Int64(floor(Double(total) * 0.75))
        )

        let explicitBudget = MemoryFitBudget(
            usableMemoryBytes: 24 * Self.gib,
            totalMemoryBytes: total
        )
        XCTAssertEqual(
            MemoryFitEvaluator.usableMemoryBudgetBytes(for: explicitBudget),
            24 * Self.gib
        )
    }

    func testClassificationBoundaryRatios() {
        XCTAssertEqual(MemoryFitEvaluator.classify(ratio: 0.50), .safe)
        XCTAssertEqual(MemoryFitEvaluator.classify(ratio: 0.80), .safe)
        XCTAssertEqual(MemoryFitEvaluator.classify(ratio: 0.81), .warning)
        XCTAssertEqual(MemoryFitEvaluator.classify(ratio: 1.00), .warning)
        XCTAssertEqual(MemoryFitEvaluator.classify(ratio: 1.0001), .danger)
        XCTAssertEqual(MemoryFitEvaluator.classify(ratio: 1.50), .danger)
    }

    func testEvaluateEndToEndBoundaryThresholds() {
        // Choose usable = 100 GiB so exact boundary sizes are easy to construct:
        //   estimated = round(size * 1.05) + 0.5 GiB
        //   0.80 * 100 GiB = 80.0 GiB => weight * 1.05 = 79.5 GiB
        //   0.81 * 100 GiB = 81.0 GiB => weight * 1.05 = 80.5 GiB
        //   1.00 * 100 GiB = 100.0 GiB => weight * 1.05 = 99.5 GiB
        //   >1.00 * 100 GiB => weight * 1.05 > 99.5 GiB
        let usable: Int64 = 100 * Self.gib
        let budget = MemoryFitBudget(usableMemoryBytes: usable)

        let exact80Size = Int64(floor(Double(80 * Self.gib - 512 * Self.mib) / 1.05))
        XCTAssertEqual(MemoryFitEvaluator.status(sizeBytes: exact80Size, budget: budget), .safe)

        let ratio81Size = Int64(ceil(Double(81 * Self.gib - 512 * Self.mib) / 1.05))
        XCTAssertEqual(MemoryFitEvaluator.status(sizeBytes: ratio81Size, budget: budget), .warning)

        let exact100Size = Int64(floor(Double(100 * Self.gib - 512 * Self.mib) / 1.05))
        XCTAssertEqual(MemoryFitEvaluator.status(sizeBytes: exact100Size, budget: budget), .warning)

        let over100Size = Int64(ceil(Double(100 * Self.gib - 512 * Self.mib + 10 * Self.mib) / 1.05))
        XCTAssertEqual(MemoryFitEvaluator.status(sizeBytes: over100Size, budget: budget), .danger)
    }

    func testEvaluateReturnsUnknownForMissingOrZeroInputs() {
        let budget = MemoryFitBudget(usableMemoryBytes: 24 * Self.gib)
        XCTAssertEqual(MemoryFitEvaluator.status(sizeBytes: nil, budget: budget), .unknown)
        XCTAssertEqual(MemoryFitEvaluator.status(sizeBytes: 0, budget: budget), .unknown)
        XCTAssertEqual(MemoryFitEvaluator.status(sizeBytes: -1, budget: budget), .unknown)

        let emptyBudget = MemoryFitBudget()
        XCTAssertEqual(MemoryFitEvaluator.status(sizeBytes: 4 * Self.gib, budget: emptyBudget), .unknown)
        XCTAssertEqual(MemoryFitEvaluator.status(sizeBytes: 4 * Self.gib, budget: nil), .unknown)
    }

    func testTooltipsIncludeEstimatedUsableAndBindingLimit() {
        let metalBudget = MemoryFitBudget(
            usableMemoryBytes: 24 * Self.gib,
            memoryBindingLimit: "metal",
            memoryGuardTier: "balanced"
        )
        let metalAssessment = MemoryFitEvaluator.evaluate(sizeBytes: 10 * Self.gib, budget: metalBudget)
        let metalTip = MemoryFitEvaluator.tooltip(for: metalAssessment)
        XCTAssertTrue(metalTip.contains("Metal wired limit"), "got: \(metalTip)")
        XCTAssertTrue(metalTip.contains("24.0 GB"), "got: \(metalTip)")

        let guardBudget = MemoryFitBudget(
            usableMemoryBytes: 24 * Self.gib,
            memoryBindingLimit: "dynamic",
            memoryGuardTier: "safe"
        )
        let guardAssessment = MemoryFitEvaluator.evaluate(sizeBytes: 10 * Self.gib, budget: guardBudget)
        let guardTip = MemoryFitEvaluator.tooltip(for: guardAssessment)
        XCTAssertTrue(guardTip.contains("Memory guard: safe"), "got: \(guardTip)")

        let defaultTierBudget = MemoryFitBudget(usableMemoryBytes: 24 * Self.gib)
        let defaultTierAssessment = MemoryFitEvaluator.evaluate(sizeBytes: 10 * Self.gib, budget: defaultTierBudget)
        let defaultTip = MemoryFitEvaluator.tooltip(for: defaultTierAssessment)
        XCTAssertTrue(defaultTip.contains("Memory guard: balanced"), "got: \(defaultTip)")

        let unknownAssessment = MemoryFitEvaluator.evaluate(sizeBytes: nil, budget: guardBudget)
        XCTAssertEqual(MemoryFitEvaluator.tooltip(for: unknownAssessment), "")
    }
}

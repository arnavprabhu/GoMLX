import XCTest
@testable import oMLX

final class MemoryFitAndSymBlockTests: XCTestCase {
    private static let giB: Int64 = 1024 * 1024 * 1024
    private static let miB: Int64 = 1024 * 1024

    // MARK: - Memory fit evaluator (mirrors apps/omlx-web/tests/memory_fit_badge_ui.test.cjs)

    func testUnknownZeroAndMissingSizesNeverReturnSafe() {
        let budget = MemoryBudgetContext(
            totalMemoryBytes: 32 * Self.giB,
            totalMemoryFormatted: "32.00 GB",
            usableMemoryBytes: 21 * Self.giB,
            usableMemoryFormatted: "21.00 GB",
            memoryBindingLimit: nil,
            memoryGuardTier: "balanced"
        )

        for bad: Int64? in [0, -1, nil] {
            XCTAssertEqual(budget.status(for: bad), .unknown)
            XCTAssertEqual(budget.tooltip(for: bad), "")
        }

        let emptyBudget = MemoryBudgetContext(
            totalMemoryBytes: 0,
            totalMemoryFormatted: nil,
            usableMemoryBytes: 0,
            usableMemoryFormatted: nil,
            memoryBindingLimit: nil,
            memoryGuardTier: nil
        )
        XCTAssertEqual(emptyBudget.status(for: 4 * Self.giB), .unknown)
        XCTAssertEqual(emptyBudget.tooltip(for: 4 * Self.giB), "")
    }

    func testBoundaryThresholdsAgainstUsableMemory() {
        let usable = Double(20 * Self.giB)
        let kvAllowance = Double(512 * Self.miB)
        let budget = MemoryBudgetContext(
            totalMemoryBytes: 32 * Self.giB,
            totalMemoryFormatted: "32.00 GB",
            usableMemoryBytes: 20 * Self.giB,
            usableMemoryFormatted: "20.00 GB",
            memoryBindingLimit: nil,
            memoryGuardTier: "balanced"
        )

        let sizeAt80 = Int64(floor((usable * 0.80 - kvAllowance) / 1.05))
        XCTAssertEqual(budget.status(for: sizeAt80), .safe)

        let sizeAt81 = Int64(ceil((usable * 0.81 - kvAllowance) / 1.05))
        XCTAssertEqual(budget.status(for: sizeAt81), .warning)

        let sizeAt100 = Int64(floor((usable * 1.00 - kvAllowance) / 1.05))
        XCTAssertEqual(budget.status(for: sizeAt100), .warning)

        let sizeOver100 = Int64(ceil((usable * 1.01 - kvAllowance) / 1.05))
        XCTAssertEqual(budget.status(for: sizeOver100), .danger)
    }

    func testModelAt75PercentOfTotalRAMWithMetalCapIsDanger() {
        let total = 32 * Self.giB
        let metalCap = 24 * Self.giB
        let usable = Int64(floor(Double(metalCap) * 0.92)) - 512 * Self.miB
        let budget = MemoryBudgetContext(
            totalMemoryBytes: total,
            totalMemoryFormatted: "32.00 GB",
            usableMemoryBytes: usable,
            usableMemoryFormatted: nil,
            memoryBindingLimit: "metal",
            memoryGuardTier: "balanced"
        )

        let status = budget.status(for: Int64(Double(total) * 0.75))
        XCTAssertEqual(status, .danger)
    }

    func testFallbackTo75PercentOfTotalMemoryWhenUsableIsAbsent() {
        let budget = MemoryBudgetContext(
            totalMemoryBytes: 32 * Self.giB,
            totalMemoryFormatted: "32.00 GB",
            usableMemoryBytes: 0,
            usableMemoryFormatted: nil,
            memoryBindingLimit: nil,
            memoryGuardTier: nil
        )

        XCTAssertEqual(budget.usableMemoryBudgetBytes, Int64(floor(Double(32 * Self.giB) * 0.75)))
        XCTAssertEqual(budget.status(for: 16 * Self.giB), .safe)
        XCTAssertEqual(budget.status(for: 20 * Self.giB), .warning)
        XCTAssertEqual(budget.status(for: 24 * Self.giB), .danger)

        let nilUsableBudget = MemoryBudgetContext(
            totalMemoryBytes: 32 * Self.giB,
            totalMemoryFormatted: "32.00 GB",
            usableMemoryBytes: nil,
            usableMemoryFormatted: nil,
            memoryBindingLimit: nil,
            memoryGuardTier: nil
        )
        XCTAssertEqual(nilUsableBudget.usableMemoryBudgetBytes, 24 * Self.giB)
        XCTAssertEqual(nilUsableBudget.status(for: 16 * Self.giB), .safe)
    }

    func testTooltipAndBrowseHeaderLabels() {
        let metalBudget = MemoryBudgetContext(
            totalMemoryBytes: 32 * Self.giB,
            totalMemoryFormatted: "32.00 GB",
            usableMemoryBytes: 21 * Self.giB,
            usableMemoryFormatted: "21.00 GB",
            memoryBindingLimit: "metal",
            memoryGuardTier: "balanced"
        )
        let metalTip = metalBudget.tooltip(for: 14 * Self.giB)
        XCTAssertTrue(metalTip.contains("21.0 GB"), "Unexpected metal tooltip: \(metalTip)")
        XCTAssertTrue(metalTip.contains("Metal wired limit"), "Unexpected metal tooltip: \(metalTip)")
        XCTAssertEqual(metalBudget.browseMemoryLabel, "21.00 GB usable of 32.00 GB")

        let guardBudget = MemoryBudgetContext(
            totalMemoryBytes: 32 * Self.giB,
            totalMemoryFormatted: "32.00 GB",
            usableMemoryBytes: 21 * Self.giB,
            usableMemoryFormatted: "21.00 GB",
            memoryBindingLimit: "static",
            memoryGuardTier: "safe"
        )
        let guardTip = guardBudget.tooltip(for: 14 * Self.giB)
        XCTAssertTrue(guardTip.contains("Memory guard: safe"), "Unexpected guard tooltip: \(guardTip)")

        let fallbackHeaderBudget = MemoryBudgetContext(
            totalMemoryBytes: 32 * Self.giB,
            totalMemoryFormatted: "32.00 GB",
            usableMemoryBytes: 0,
            usableMemoryFormatted: "",
            memoryBindingLimit: nil,
            memoryGuardTier: nil
        )
        XCTAssertNil(fallbackHeaderBudget.usableOfTotalLabel)
        XCTAssertEqual(fallbackHeaderBudget.browseMemoryLabel, "for 32.00 GB system")
    }

    func testReevaluationWhenUsableMemoryChanges() {
        let balanced = MemoryBudgetContext(
            totalMemoryBytes: 32 * Self.giB,
            totalMemoryFormatted: "32.00 GB",
            usableMemoryBytes: 20 * Self.giB,
            usableMemoryFormatted: "20.00 GB",
            memoryBindingLimit: nil,
            memoryGuardTier: "balanced"
        )
        XCTAssertEqual(balanced.status(for: 18 * Self.giB), .warning)

        let safe = MemoryBudgetContext(
            totalMemoryBytes: 32 * Self.giB,
            totalMemoryFormatted: "32.00 GB",
            usableMemoryBytes: 17 * Self.giB,
            usableMemoryFormatted: "17.00 GB",
            memoryBindingLimit: nil,
            memoryGuardTier: "safe"
        )
        XCTAssertEqual(safe.status(for: 18 * Self.giB), .danger)
    }

    // MARK: - SymBlock formatting (mirrors apps/omlx-web/tests/model_manager_symblock_errors_ui.test.cjs)

    func testSymBlockFormattingMatchesWebUI() {
        let w6s = SymBlockMetadataDTO(preset: "w6s", hadamard: true, groupSize: 128)
        XCTAssertEqual(SymBlockFormatter.badgeLabel(for: w6s), "SymBlock W6S")
        XCTAssertEqual(SymBlockFormatter.hadamardLabel(for: w6s), "FWHT-128")
        XCTAssertEqual(
            SymBlockFormatter.tooltip(for: w6s),
            "GoMLX SymBlock W6S · FWHT-128 · GS=128 · NAX prefill"
        )

        let hybrid = SymBlockMetadataDTO(preset: "hybrid_w6_w4", hadamard: false, groupSize: 128)
        XCTAssertEqual(SymBlockFormatter.badgeLabel(for: hybrid), "SymBlock hybrid_w6_w4")
        XCTAssertEqual(SymBlockFormatter.hadamardLabel(for: hybrid), "")
        XCTAssertEqual(
            SymBlockFormatter.tooltip(for: hybrid),
            "GoMLX SymBlock hybrid_w6_w4 · GS=128 · NAX prefill"
        )

        XCTAssertEqual(SymBlockFormatter.badgeLabel(for: nil), "")
        XCTAssertEqual(SymBlockFormatter.hadamardLabel(for: nil), "")
        XCTAssertEqual(SymBlockFormatter.tooltip(for: nil), "")
    }
}

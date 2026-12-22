import XCTest
@testable import oMLX

final class ByteFormatTests: XCTestCase {

    private static let mib: Int64 = 1_048_576
    private static let gib: Int64 = 1_073_741_824
    private static let tib: Int64 = 1_099_511_627_776

    // MARK: - Divergence matrix across caller styles

    func testBinaryAdaptiveStyleMatchesDivergenceMatrix() {
        XCTAssertEqual(ByteFormat.binary(Int64(0)), "0.0 B")
        XCTAssertEqual(ByteFormat.binary(Int64(-100)), "-100.0 B")
        XCTAssertEqual(ByteFormat.binary(Int64(512)), "512.0 B")
        XCTAssertEqual(ByteFormat.binary(Int64(730_000_000)), "696.2 MB")
        XCTAssertEqual(ByteFormat.binary(Int64(4_831_838_208)), "4.50 GB")
        XCTAssertEqual(ByteFormat.binary(12 * Self.gib), "12.0 GB")
        XCTAssertEqual(ByteFormat.binary(32 * Self.gib), "32.0 GB")
        XCTAssertEqual(ByteFormat.binary(Self.tib), "1.00 TB")
    }

    func testStatusCacheStyleClampsNegativeAndCapsAtGB() {
        func formatCache(_ bytes: Int64) -> String {
            ByteFormat.binary(
                bytes,
                units: .b ... .gb,
                precision: .zeroBytesOneScaled,
                zeroPolicy: .clampNegativeToZero
            )
        }

        XCTAssertEqual(formatCache(0), "0 B")
        XCTAssertEqual(formatCache(-50), "0 B")
        XCTAssertEqual(formatCache(512), "512 B")
        XCTAssertEqual(formatCache(730_000_000), "696.2 MB")
        XCTAssertEqual(formatCache(4_831_838_208), "4.5 GB")
        XCTAssertEqual(formatCache(12 * Self.gib), "12.0 GB")
        XCTAssertEqual(formatCache(32 * Self.gib), "32.0 GB")
        XCTAssertEqual(formatCache(Self.tib), "1024.0 GB")
    }

    func testMemoryFitStyleUsesPosixLocaleAndNonPositiveZeroGB() {
        func formatFit(_ bytes: Int64) -> String {
            ByteFormat.binary(
                bytes,
                units: .mb ... .gb,
                precision: .memoryFit,
                locale: ByteFormat.posixLocale,
                zeroPolicy: .nonPositive("0 GB")
            )
        }

        XCTAssertEqual(formatFit(0), "0 GB")
        XCTAssertEqual(formatFit(-1), "0 GB")
        XCTAssertEqual(formatFit(512), "0 MB")
        XCTAssertEqual(formatFit(512 * Self.mib), "512 MB")
        XCTAssertEqual(formatFit(730_000_000), "696 MB")
        XCTAssertEqual(formatFit(4_831_838_208), "4.50 GB")
        XCTAssertEqual(formatFit(12 * Self.gib), "12.0 GB")
        XCTAssertEqual(formatFit(32 * Self.gib), "32.0 GB")
        XCTAssertEqual(formatFit(Self.tib), "1024.0 GB")
    }

    func testClusterCompactGBStyleUsesEmDashForNonPositive() {
        func formatCluster(_ bytes: Int64) -> String {
            ByteFormat.binary(
                bytes,
                units: .gb ... .gb,
                precision: .compactGB,
                zeroPolicy: .nonPositive("—")
            )
        }

        XCTAssertEqual(formatCluster(0), "—")
        XCTAssertEqual(formatCluster(-10), "—")
        XCTAssertEqual(formatCluster(512), "0.0 GB")
        XCTAssertEqual(formatCluster(730_000_000), "0.7 GB")
        XCTAssertEqual(formatCluster(4_831_838_208), "4.5 GB")
        XCTAssertEqual(formatCluster(12 * Self.gib), "12 GB")
        XCTAssertEqual(formatCluster(32 * Self.gib), "32 GB")
        XCTAssertEqual(formatCluster(Self.tib), "1024 GB")
    }

    // MARK: - Decimal vs binary scaling

    func testDecimalTwoGBZeroMBStylePreservesBase1000() {
        func formatLegend(_ bytes: UInt64) -> String {
            ByteFormat.decimal(bytes, units: .mb ... .gb, precision: .twoGBZeroMB)
        }

        XCTAssertEqual(formatLegend(0), "0 MB")
        XCTAssertEqual(formatLegend(512), "0 MB")
        XCTAssertEqual(formatLegend(730_000_000), "730 MB")
        XCTAssertEqual(formatLegend(8_550_000_000), "8.55 GB")
        XCTAssertEqual(formatLegend(34_359_738_368), "34.36 GB")
        XCTAssertEqual(formatLegend(237_290_000_000), "237.29 GB")
    }

    func testUnitlessFixedAndRoundedWholeStyles() {
        XCTAssertEqual(
            ByteFormat.decimal(UInt64(34_600_000_000), units: .gb ... .gb, precision: .fixed(1), includeUnit: false),
            "34.6"
        )
        XCTAssertEqual(
            ByteFormat.decimal(UInt64(0), units: .gb ... .gb, precision: .fixed(1), includeUnit: false),
            "0.0"
        )
        XCTAssertEqual(
            ByteFormat.binary(UInt64(51_539_607_552), units: .gb ... .gb, precision: .fixed(1), includeUnit: false),
            "48.0"
        )
        XCTAssertEqual(
            ByteFormat.binary(UInt64(2_684_354_560), units: .gb ... .gb, precision: .fixed(1), includeUnit: false),
            "2.5"
        )
        XCTAssertEqual(
            ByteFormat.binary(UInt64(51_539_607_552), units: .gb ... .gb, precision: .roundedWhole, includeUnit: false),
            "48"
        )
        // Half-away-from-zero rounding: 2.5 GiB -> "3".
        XCTAssertEqual(
            ByteFormat.binary(UInt64(2_684_354_560), units: .gb ... .gb, precision: .roundedWhole, includeUnit: false),
            "3"
        )
    }

    // MARK: - File size and benchmark helpers

    func testFileSizeMatchesByteCountFormatterFileStyle() {
        for sample: Int64 in [0, 512, 730_000_000, 4_831_838_208] {
            XCTAssertEqual(
                ByteFormat.fileSize(sample),
                ByteCountFormatter.string(fromByteCount: sample, countStyle: .file)
            )
        }
    }

    func testBenchmarkHelpersHandleValidZeroNegativeAndNil() {
        XCTAssertEqual(ByteFormat.benchmarkDecimal(nil), "—")
        XCTAssertEqual(ByteFormat.benchmarkDecimal(0), "0.0")
        XCTAssertEqual(ByteFormat.benchmarkDecimal(123.456), "123.5")
        XCTAssertEqual(ByteFormat.benchmarkDecimal(-2.34), "-2.3")

        XCTAssertEqual(ByteFormat.benchmarkPeakMemory(nil), "—")
        XCTAssertEqual(ByteFormat.benchmarkPeakMemory(0), "—")
        XCTAssertEqual(ByteFormat.benchmarkPeakMemory(-1), "—")
        XCTAssertEqual(ByteFormat.benchmarkPeakMemory(4_831_838_208), "4.50 GB")
        XCTAssertEqual(ByteFormat.benchmarkPeakMemory(12 * Self.gib), "12.0 GB")
    }
}

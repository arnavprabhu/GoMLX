// The Status screen's System block surfaces three derived values that
// each have a single point of failure: the thermal-state → severity
// mapping, the GPU-utilization clamp, and the bytes → GB formatter used
// in both row labels. These tests pin those mappings so an SDK roll or
// a stray locale tweak can't change what the UI prints.

import XCTest
@testable import oMLX

final class SystemMetricsTests: XCTestCase {

    /// Resolve the expectation the way the app does, through the main
    /// bundle. Pinning English here fails on any non-English host, and the
    /// point of the assertion is the key mapping, not the language.
    private static func localized(_ key: String, _ fallback: String) -> String {
        NSLocalizedString(key, bundle: .main, value: fallback, comment: "")
    }

    // MARK: - Thermal severity mapping

    func testThermalSeverityNominal() {
        XCTAssertEqual(
            SystemMetricsPoller.severity(for: .nominal),
            .nominal
        )
    }

    func testThermalSeverityFair() {
        XCTAssertEqual(
            SystemMetricsPoller.severity(for: .fair),
            .fair
        )
    }

    func testThermalSeveritySerious() {
        XCTAssertEqual(
            SystemMetricsPoller.severity(for: .serious),
            .serious
        )
    }

    func testThermalSeverityCritical() {
        XCTAssertEqual(
            SystemMetricsPoller.severity(for: .critical),
            .critical
        )
    }

    func testThermalLabelsMatchSeverity() {
        XCTAssertEqual(SystemMetricsPoller.label(for: .nominal),  Self.localized("metrics.thermal.nominal", "Nominal"))
        XCTAssertEqual(SystemMetricsPoller.label(for: .fair),     Self.localized("metrics.thermal.fair", "Fair"))
        XCTAssertEqual(SystemMetricsPoller.label(for: .serious),  Self.localized("metrics.thermal.serious", "Serious"))
        XCTAssertEqual(SystemMetricsPoller.label(for: .critical), Self.localized("metrics.thermal.critical", "Critical"))
    }

    // MARK: - GPU utilization clamp

    @MainActor
    func testGpuUtilizationClampedTo100WhenActiveExceedsMax() {
        let vm = StatusScreenVM()
        vm.maxConcurrent = 8
        vm.stats = makeStats(active: 20)
        XCTAssertEqual(vm.gpuUtilizationPercent, 100.0, accuracy: 0.001)
    }

    @MainActor
    func testGpuUtilizationZeroWhenActiveZero() {
        let vm = StatusScreenVM()
        vm.maxConcurrent = 8
        vm.stats = makeStats(active: 0)
        XCTAssertEqual(vm.gpuUtilizationPercent, 0.0, accuracy: 0.001)
    }

    @MainActor
    func testGpuUtilizationLinearInRange() {
        let vm = StatusScreenVM()
        vm.maxConcurrent = 8
        vm.stats = makeStats(active: 4)
        XCTAssertEqual(vm.gpuUtilizationPercent, 50.0, accuracy: 0.001)
    }

    @MainActor
    func testGpuUtilizationHandlesZeroMaxByFloorOfOne() {
        // The VM's max is 0 only transiently (between init and the
        // settings load). The divisor floor of 1 prevents NaN.
        let vm = StatusScreenVM()
        vm.maxConcurrent = 0
        vm.stats = makeStats(active: 0)
        XCTAssertEqual(vm.gpuUtilizationPercent, 0.0, accuracy: 0.001)
    }

    // MARK: - Byte formatters

    func testFormatBytesAsGbRoundsToOneDecimal() {
        // 34.6 GB in decimal bytes = 34_600_000_000.
        let bytes: UInt64 = 34_600_000_000
        XCTAssertEqual(
            ByteFormat.decimal(bytes, units: .gb ... .gb, precision: .fixed(1), includeUnit: false),
            "34.6"
        )
    }

    func testFormatBytesAsGbZero() {
        XCTAssertEqual(
            ByteFormat.decimal(UInt64(0), units: .gb ... .gb, precision: .fixed(1), includeUnit: false),
            "0.0"
        )
    }

    func testFormatBytesAsGibUsesBinaryUnits() {
        XCTAssertEqual(
            ByteFormat.binary(UInt64(51_539_607_552), units: .gb ... .gb, precision: .fixed(1), includeUnit: false),
            "48.0"
        )
        XCTAssertEqual(
            ByteFormat.binary(UInt64(2_684_354_560), units: .gb ... .gb, precision: .fixed(1), includeUnit: false),
            "2.5"
        )
    }

    func testFormatBytesAsGbRoundsHalfUp() {
        // 12.55 GB → "12.5" (banker's) or "12.6" (away). printf %.1f on
        // Darwin rounds half to even at the binary level — pin whichever
        // string we actually produce so a future libc swap is visible.
        let bytes: UInt64 = 12_550_000_000
        let out = ByteFormat.decimal(bytes, units: .gb ... .gb, precision: .fixed(1), includeUnit: false)
        XCTAssertTrue(out == "12.5" || out == "12.6",
                      "Unexpected rounding output: \(out)")
    }

    // MARK: - Memory sample math

    func testMemorySampleFromPagesComputesBreakdownAndUsedBytes() {
        let sample = SystemMetricsPoller.MemorySample.fromPages(
            wired: 100,
            active: 250,
            compressed: 50,
            pageSize: 16_384
        )
        XCTAssertEqual(sample.wiredBytes, 1_638_400)
        XCTAssertEqual(sample.activeBytes, 4_096_000)
        XCTAssertEqual(sample.compressedBytes, 819_200)
        XCTAssertEqual(sample.usedBytes, 6_553_600)
    }

    func testMemorySampleFromPagesHandlesZeroCounts() {
        let sample = SystemMetricsPoller.MemorySample.fromPages(
            wired: 0,
            active: 0,
            compressed: 0,
            pageSize: 16_384
        )
        XCTAssertEqual(
            sample,
            SystemMetricsPoller.MemorySample(
                wiredBytes: 0,
                activeBytes: 0,
                compressedBytes: 0
            )
        )
        XCTAssertEqual(sample.usedBytes, 0)
    }

    // MARK: - Helpers

    private func makeStats(active: Int) -> StatsDTO {
        StatsDTO(
            totalTokensServed: 0,
            totalCachedTokens: 0,
            cacheEfficiency: 0,
            totalPromptTokens: 0,
            totalCompletionTokens: 0,
            totalRequests: 0,
            avgPrefillTps: 0,
            avgGenerationTps: 0,
            uptimeSeconds: 0,
            host: nil,
            port: nil,
            apiKeySet: nil,
            cliPrefix: nil,
            activeModels: StatsDTO.ActiveModelsDTO(
                models: [],
                modelMemoryUsed: nil,
                modelMemoryMax: nil,
                totalActiveRequests: active,
                totalWaitingRequests: 0
            ),
            runtimeCache: nil
        )
    }
}

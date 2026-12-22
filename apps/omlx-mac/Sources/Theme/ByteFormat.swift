// Byte-size and throughput benchmark formatting helpers shared across the macOS app.

import Foundation

/// Centralized byte-size and benchmark formatters with explicit binary (1024)
/// and decimal (1000) scaling.
enum ByteFormat {

    /// Scaling base for byte-size conversions.
    enum Scale: Sendable {
        /// Base-1024 scaling (KiB/MiB/GiB/TiB displayed with KB/MB/GB/TB labels).
        case binary
        /// Base-1000 scaling (KB/MB/GB/TB).
        case decimal

        var factor: Double {
            switch self {
            case .binary: 1_024.0
            case .decimal: 1_000.0
            }
        }

        func bytes(for unit: Unit) -> Double {
            switch unit {
            case .b:  1.0
            case .kb: factor
            case .mb: factor * factor
            case .gb: factor * factor * factor
            case .tb: factor * factor * factor * factor
            }
        }
    }

    /// Display unit steps for byte-size formatting.
    enum Unit: Int, Comparable, CaseIterable, Sendable {
        case b = 0
        case kb = 1
        case mb = 2
        case gb = 3
        case tb = 4

        var symbol: String {
            switch self {
            case .b:  "B"
            case .kb: "KB"
            case .mb: "MB"
            case .gb: "GB"
            case .tb: "TB"
            }
        }

        static func < (lhs: Unit, rhs: Unit) -> Bool {
            lhs.rawValue < rhs.rawValue
        }
    }

    /// Decimal precision policy for formatted byte values.
    enum Precision: Sendable {
        /// Fixed number of fraction digits (e.g. 0, 1, or 2).
        case fixed(Int)
        /// Nearest whole integer using half-away-from-zero rounding.
        case roundedWhole
        /// Two decimals for values under 10 in scaled units (KB and above), otherwise one decimal.
        case adaptiveTwoUnderTen
        /// Whole rounded integer for bytes, fixed one decimal for KB and above.
        case zeroBytesOneScaled
        /// Two decimals under 10 GB, one decimal at 10 GB or above, zero decimals below GB.
        case memoryFit
        /// Zero decimals at 10 or above in the selected unit, one decimal below 10.
        case compactGB
        /// Two decimals for GB and above, zero decimals for MB and below.
        case twoGBZeroMB
    }

    /// Handling policy for zero and negative byte counts.
    enum ZeroPolicy: Sendable {
        /// Format zero and negative values directly through the scaling pipeline.
        case format
        /// Clamp negative values to zero before formatting.
        case clampNegativeToZero
        /// Return a fixed placeholder string whenever `bytes <= 0`.
        case nonPositive(String)
    }

    static let posixLocale = Locale(identifier: "en_US_POSIX")

    /// Formats a byte count using base-1024 (binary) scaling.
    static func binary<T: BinaryInteger>(
        _ bytes: T,
        units: ClosedRange<Unit> = .b ... .tb,
        precision: Precision = .adaptiveTwoUnderTen,
        includeUnit: Bool = true,
        locale: Locale? = nil,
        zeroPolicy: ZeroPolicy = .format
    ) -> String {
        format(
            bytes,
            scale: .binary,
            units: units,
            precision: precision,
            includeUnit: includeUnit,
            locale: locale,
            zeroPolicy: zeroPolicy
        )
    }

    /// Formats a byte count using base-1000 (decimal) scaling.
    static func decimal<T: BinaryInteger>(
        _ bytes: T,
        units: ClosedRange<Unit> = .b ... .tb,
        precision: Precision = .adaptiveTwoUnderTen,
        includeUnit: Bool = true,
        locale: Locale? = nil,
        zeroPolicy: ZeroPolicy = .format
    ) -> String {
        format(
            bytes,
            scale: .decimal,
            units: units,
            precision: precision,
            includeUnit: includeUnit,
            locale: locale,
            zeroPolicy: zeroPolicy
        )
    }

    /// Formats a byte count with explicit scaling base, unit range, precision, locale, and zero policy.
    static func format<T: BinaryInteger>(
        _ bytes: T,
        scale: Scale,
        units: ClosedRange<Unit> = .b ... .tb,
        precision: Precision = .adaptiveTwoUnderTen,
        includeUnit: Bool = true,
        locale: Locale? = nil,
        zeroPolicy: ZeroPolicy = .format
    ) -> String {
        switch zeroPolicy {
        case .nonPositive(let placeholder) where bytes <= .zero:
            return placeholder
        case .clampNegativeToZero:
            let clamped: T = bytes < .zero ? .zero : bytes
            return formatDouble(
                Double(clamped),
                scale: scale,
                units: units,
                precision: precision,
                includeUnit: includeUnit,
                locale: locale
            )
        case .format, .nonPositive:
            return formatDouble(
                Double(bytes),
                scale: scale,
                units: units,
                precision: precision,
                includeUnit: includeUnit,
                locale: locale
            )
        }
    }

    /// Formats a file byte count using Finder-style localized `.file` formatting.
    static func fileSize(_ bytes: Int64) -> String {
        ByteCountFormatter.string(fromByteCount: bytes, countStyle: .file)
    }

    /// Formats an optional benchmark metric to one decimal place, or `"—"` when `nil`.
    static func benchmarkDecimal(_ value: Double?) -> String {
        guard let value else { return "—" }
        return String(format: "%.1f", value)
    }

    /// Formats an optional peak memory byte count using binary scaling, or `"—"` when `nil` or non-positive.
    static func benchmarkPeakMemory(_ bytes: Int64?) -> String {
        guard let bytes, bytes > 0 else { return "—" }
        return binary(bytes)
    }

    private static func formatDouble(
        _ rawBytes: Double,
        scale: Scale,
        units: ClosedRange<Unit>,
        precision: Precision,
        includeUnit: Bool,
        locale: Locale?
    ) -> String {
        var unit = units.lowerBound
        while unit < units.upperBound,
              let next = Unit(rawValue: unit.rawValue + 1),
              rawBytes >= scale.bytes(for: next) {
            unit = next
        }
        let value = rawBytes / scale.bytes(for: unit)

        let number: String
        switch precision {
        case .fixed(let digits):
            number = formatNumber(value, decimals: digits, locale: locale)
        case .roundedWhole:
            number = "\(Int(value.rounded()))"
        case .adaptiveTwoUnderTen:
            let digits = (value < 10 && unit > .b) ? 2 : 1
            number = formatNumber(value, decimals: digits, locale: locale)
        case .zeroBytesOneScaled:
            if unit == .b {
                number = "\(Int(value.rounded()))"
            } else {
                number = formatNumber(value, decimals: 1, locale: locale)
            }
        case .memoryFit:
            if unit >= .gb {
                number = formatNumber(value, decimals: value >= 10.0 ? 1 : 2, locale: locale)
            } else {
                number = formatNumber(value, decimals: 0, locale: locale)
            }
        case .compactGB:
            number = formatNumber(value, decimals: value >= 10.0 ? 0 : 1, locale: locale)
        case .twoGBZeroMB:
            number = formatNumber(value, decimals: unit >= .gb ? 2 : 0, locale: locale)
        }

        return includeUnit ? "\(number) \(unit.symbol)" : number
    }

    private static func formatNumber(_ value: Double, decimals: Int, locale: Locale?) -> String {
        let spec = "%.\(decimals)f"
        if let locale {
            return String(format: spec, locale: locale, value)
        }
        return String(format: spec, value)
    }
}

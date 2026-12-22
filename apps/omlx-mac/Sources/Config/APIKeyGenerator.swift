// Shared random-key generator for the Security screen and the Welcome
// wizard. Kept tiny — anything more elaborate (configurable prefix,
// extra alphabet) earns its own type.
//
// Crypto note: `Array.randomElement()` is backed by Swift's
// `SystemRandomNumberGenerator`, which on Apple platforms uses the
// system's cryptographic random source (getentropy/SecRandomCopyBytes
// under the hood). So this generator is crypto-grade without us
// reaching into the Security framework directly.

import Foundation

enum APIKeyGenerator {
    static let prefix = "sk-omlx-"
    static let bodyAlphabet = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    static let bodyLength = 24

    /// 24-char alphanumeric body — ~143 bits of entropy, comfortably above
    /// the server's "≥ 4 printable, no whitespace" floor and short enough
    /// to fit the editor row's field without truncation.
    static func random() -> String {
        let body = String((0..<bodyLength).map { _ in bodyAlphabet.randomElement()! })
        return "\(prefix)\(body)"
    }
}

enum APIKeyValidationResult: Equatable, Sendable {
    case empty
    case valid(String)
    case tooShort
    case containsWhitespace
    case nonPrintableASCII

    var validKey: String? {
        if case .valid(let key) = self { return key }
        return nil
    }

    var isValid: Bool { validKey != nil }

    var errorMessage: String? {
        switch self {
        case .empty, .valid:
            return nil
        case .tooShort:
            return String(
                localized: "security.api_key.error.too_short",
                defaultValue: "API key must be at least 4 characters.",
                comment: "Validation warning when an API key or sub-key has fewer than 4 characters"
            )
        case .containsWhitespace:
            return String(
                localized: "security.api_key.error.whitespace",
                defaultValue: "API key must not contain whitespace.",
                comment: "Validation warning when an API key or sub-key contains whitespace"
            )
        case .nonPrintableASCII:
            return String(
                localized: "security.api_key.error.ascii",
                defaultValue: "API key must contain only printable ASCII characters.",
                comment: "Validation warning when an API key or sub-key contains non-ASCII or non-printable characters"
            )
        }
    }
}

enum APIKeyValidator {
    /// Mirrors `omlx.admin.auth.validate_api_key`: at least 4 printable ASCII
    /// characters (0x21...0x7E) and no whitespace.
    static func validate(_ raw: String) -> APIKeyValidationResult {
        guard !raw.isEmpty else { return .empty }
        if raw.contains(where: { $0.isWhitespace })
            || raw.unicodeScalars.contains(where: { CharacterSet.whitespacesAndNewlines.contains($0) }) {
            return .containsWhitespace
        }
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard trimmed.count >= 4 else { return .tooShort }
        let allPrintableASCII = trimmed.unicodeScalars.allSatisfy { scalar in
            scalar.value >= 0x20 && scalar.value <= 0x7E
        }
        guard allPrintableASCII else { return .nonPrintableASCII }
        return .valid(trimmed)
    }
}

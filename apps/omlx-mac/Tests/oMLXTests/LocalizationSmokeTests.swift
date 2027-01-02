// Smoke test for the Localizable.xcstrings catalog. Pinned here so the
// Welcome-wizard Phase 1 wiring (and every later phase that adds keys)
// can't silently desync: if a key is renamed in code but not the catalog,
// or vice-versa, this test fails the build.
//
// We deliberately avoid asserting on every single key — that turns the
// test into a maintenance burden. Instead we check:
//   • the catalog parses
//   • a known-stable subset of keys resolves to its English value
//   • the source language is en
//   • welcome.* keys added in Phase 1 are all present
//
// String(localized:) with a key that's missing from the catalog returns
// the key itself, so the equality check below catches missing entries.

import XCTest
@testable import oMLX

final class LocalizationSmokeTests: XCTestCase {
    private static let englishBundle: Bundle = {
        guard let path = Bundle.main.path(forResource: "en", ofType: "lproj"),
              let bundle = Bundle(path: path) else {
            return .main
        }
        return bundle
    }()

    private static let simplifiedChineseErrorKeys: [String] = [
        "quant.error.cancel_failed",
        "quant.error.load_models",
        "quant.error.remove_failed",
        "quant.error.start_failed",
        "quant.upload.error.cancel_failed",
        "quant.upload.error.remove_failed",
    ]

    /// Hard-coded baseline of common.* keys → English values. Only the
    /// primitives actually used by at least one wrapped call site live here;
    /// any drift means someone touched the catalog without updating call
    /// sites (or vice versa).
    private static let commonBaseline: [(key: String, en: String)] = [
        ("common.cancel", "Cancel"),
        ("common.copy",   "Copy"),
        ("common.create", "Create"),
        ("common.open",   "Open"),
        ("common.save",   "Save"),
    ]

    /// Sentinel keys from every wrapped screen / surface. Presence-only check —
    /// if any of these resolves to the key string itself, the catalog is out
    /// of sync with the wrapped call sites. Two per surface keeps it cheap to
    /// run but catches drift on the most-visible strings.
    private static let sentinelKeys: [String] = [
        // Welcome wizard
        "welcome.window.title", "welcome.button.start_server",
        // Main app shell
        "about.section.project", "about.license.name",
        "logs.section.title", "network.section.proxies.title",
        // Server-side screens
        "server.section.advanced", "server.row.base_path",
        "security.section.api_key", "security.api_key.row_label",
        "integrations.section.applications", "integrations.tool.claude",
        "integrations.section.external_engines", "integrations.panel.model",
        "integrations.section.markitdown", "integrations.markitdown.pdf_processing_missing_model",
        "integrations.websearch.section_label", "integrations.websearch.test_success",
        "performance.section.cache", "performance.cache.enabled",
        "askai.row.enabled", "askai.section.presets",
        "settings.search.prompt", "settings.search.empty",
        "status.section.system", "status.section.active_now",
        // High-density screens
        "models.active.title", "models.library.title",
        "models.updates.check", "models.updates.available",
        "askai.error.show_details", "askai.error.copy",
        "downloads.hf.section.title", "downloads.active.title",
        "quant.header.title", "quant.about.title",
        // Profile + bench
        "profile.scope.preset", "profile.detail.section.sampling",
        "bench.accuracy.header.title", "bench.accuracy.section.queue",
        "bench.throughput.header.title", "bench.throughput.section.configuration",
        "bench.context.header.title", "bench.context.section.configuration",
        // Settings + helpers
        "settings.section.basic", "settings.advanced.experimental.section",
        "settings.actions.reset", "settings.apply.choose.group_pp",
        "appearance.row.menubar_icon", "appearance.row.menubar_icon.restore",
        // Menubar + updates
        "menubar.item.quit", "menubar.stats.session_section",
        "menubar.item.settings", "menubar.item.web_dashboard",
        "update.channel.stable", "update.confirm.title",
    ]

    func testCatalogResolvesCommonBaseline() {
        // Force English so the assertion holds regardless of host locale.
        for (key, expected) in Self.commonBaseline {
            let resolved = NSLocalizedString(key, bundle: Self.englishBundle,
                                             value: key, comment: "")
            XCTAssertEqual(resolved, expected,
                           "common key \(key) resolved to \(resolved); expected \(expected)")
        }
    }

    func testSimplifiedChineseErrorTemplatesPreserveDetails() {
        guard let path = Bundle.main.path(forResource: "zh-Hans", ofType: "lproj"),
              let bundle = Bundle(path: path) else {
            XCTFail("Simplified Chinese localization bundle is missing")
            return
        }

        for key in Self.simplifiedChineseErrorKeys {
            let resolved = NSLocalizedString(key, bundle: bundle,
                                             value: key, comment: "")
            XCTAssertNotEqual(resolved, key,
                              "zh-Hans localization for \(key) exposes its key")
            XCTAssertTrue(resolved.contains("%@"),
                          "zh-Hans localization for \(key) drops the error placeholder")
        }
    }

    private static let minimumLocaleCoverage: Double = 0.95

    private static var resourcesDirectoryURL: URL {
        URL(filePath: #filePath, directoryHint: .notDirectory)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appending(path: "Resources", directoryHint: .isDirectory)
    }

    private static func declaredLocales() -> [String] {
        if let locales = Bundle.main.infoDictionary?["CFBundleLocalizations"] as? [String],
           !locales.isEmpty {
            return locales
        }
        let plistURL = resourcesDirectoryURL.appending(path: "Info.plist", directoryHint: .notDirectory)
        guard let data = try? Data(contentsOf: plistURL),
              let plist = try? PropertyListSerialization.propertyList(
                  from: data, options: [], format: nil
              ) as? [String: Any],
              let locales = plist["CFBundleLocalizations"] as? [String] else {
            return []
        }
        return locales
    }

    private static func catalogURL() -> URL? {
        if let bundled = Bundle.main.url(forResource: "Localizable", withExtension: "xcstrings") {
            return bundled
        }
        let sourceURL = resourcesDirectoryURL.appending(path: "Localizable.xcstrings", directoryHint: .notDirectory)
        return FileManager.default.fileExists(atPath: sourceURL.path) ? sourceURL : nil
    }

    private static func bundle(forLocale locale: String) -> Bundle? {
        guard let path = Bundle.main.path(forResource: locale, ofType: "lproj") else {
            return nil
        }
        return Bundle(path: path)
    }

    private static func normalizedPlaceholders(in text: String) -> [String] {
        guard let regex = try? NSRegularExpression(pattern: "%(?:\\d+\\$)?(?:@|lld)") else {
            return []
        }
        let nsText = text as NSString
        let matches = regex.matches(in: text, range: NSRange(location: 0, length: nsText.length))
        return matches.map { match in
            let token = nsText.substring(with: match.range)
            return token.hasSuffix("@") ? "%@" : "%lld"
        }.sorted()
    }

    func testSentinelKeysArePresentInCatalog() {
        let sentinel = "__missing__"
        let locales = Self.declaredLocales()
        XCTAssertFalse(locales.isEmpty, "CFBundleLocalizations in Info.plist is empty")

        for locale in locales {
            guard let bundle = Self.bundle(forLocale: locale) else {
                XCTFail("Localization bundle \(locale).lproj is missing")
                continue
            }
            for key in Self.sentinelKeys {
                let resolved = NSLocalizedString(key, bundle: bundle,
                                                 value: sentinel, comment: "")
                XCTAssertNotEqual(resolved, sentinel,
                                  "key \(key) is missing from \(locale) localization")
                XCTAssertFalse(resolved.isEmpty,
                               "key \(key) resolved to an empty string in \(locale)")
            }
        }
    }

    func testDeclaredLocalesMeetCoverageFloorAndPreservePlaceholders() {
        let locales = Self.declaredLocales()
        XCTAssertTrue(locales.contains("en"), "CFBundleLocalizations must include en")

        guard let url = Self.catalogURL() else {
            XCTFail("Localizable.xcstrings not found")
            return
        }
        let strings: [String: [String: Any]]
        do {
            let data = try Data(contentsOf: url)
            let root = try JSONSerialization.jsonObject(with: data) as? [String: Any]
            strings = root?["strings"] as? [String: [String: Any]] ?? [:]
        } catch {
            XCTFail("Couldn't parse Localizable.xcstrings: \(error)")
            return
        }

        let translatable = strings.filter { _, entry in
            (entry["shouldTranslate"] as? Bool) != false
        }
        XCTAssertFalse(translatable.isEmpty, "No translatable keys found in catalog")

        for locale in locales {
            var translatedCount = 0
            var placeholderMismatches: [String] = []

            for (key, entry) in translatable {
                let localizations = entry["localizations"] as? [String: [String: Any]] ?? [:]
                let englishUnit = localizations["en"]?["stringUnit"] as? [String: Any]
                let englishValue = (englishUnit?["value"] as? String) ?? key

                if locale == "en" {
                    if !englishValue.isEmpty {
                        translatedCount += 1
                    }
                    continue
                }

                let unit = localizations[locale]?["stringUnit"] as? [String: Any]
                guard let value = unit?["value"] as? String, !value.isEmpty else {
                    continue
                }
                translatedCount += 1

                let expectedPlaceholders = Self.normalizedPlaceholders(in: englishValue)
                let actualPlaceholders = Self.normalizedPlaceholders(in: value)
                if actualPlaceholders != expectedPlaceholders {
                    placeholderMismatches.append(
                        "\(key): expected \(expectedPlaceholders), got \(actualPlaceholders)"
                    )
                }
            }

            let coverage = Double(translatedCount) / Double(translatable.count)
            XCTAssertGreaterThanOrEqual(
                coverage,
                Self.minimumLocaleCoverage,
                String(
                    format: "Locale %@ coverage %.2f%% is below %.0f%% floor (%d/%d)",
                    locale,
                    coverage * 100.0,
                    Self.minimumLocaleCoverage * 100.0,
                    translatedCount,
                    translatable.count
                )
            )
            XCTAssertTrue(
                placeholderMismatches.isEmpty,
                "Locale \(locale) has placeholder mismatches: \(placeholderMismatches.prefix(5).joined(separator: "; "))"
            )
        }
    }

    func testCatalogIsValidJSON() {
        guard let url = Self.catalogURL() else {
            XCTFail("Localizable.xcstrings not found")
            return
        }
        let data: Data
        do {
            data = try Data(contentsOf: url)
        } catch {
            XCTFail("Couldn't read Localizable.xcstrings: \(error)")
            return
        }
        do {
            let root = try JSONSerialization.jsonObject(with: data) as? [String: Any]
            XCTAssertEqual(root?["sourceLanguage"] as? String, "en",
                           "catalog sourceLanguage should be en")
            let strings = root?["strings"] as? [String: Any] ?? [:]
            XCTAssertGreaterThan(strings.count, 800,
                                 "catalog suspiciously small (\(strings.count) keys)")
        } catch {
            XCTFail("Localizable.xcstrings is not valid JSON: \(error)")
        }
    }
}

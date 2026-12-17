# SPDX-License-Identifier: Apache-2.0
"""Cross-platform CI gate for macOS Localizable.xcstrings coverage and placeholders."""

from __future__ import annotations

import json
import plistlib
import re
from pathlib import Path
from typing import TypedDict

MAC_ROOT = Path(__file__).resolve().parents[2]
INFO_PLIST_PATH = MAC_ROOT / "Resources" / "Info.plist"
XCSTRINGS_PATH = MAC_ROOT / "Resources" / "Localizable.xcstrings"
PBXPROJ_PATH = MAC_ROOT / "oMLX.xcodeproj" / "project.pbxproj"

MINIMUM_LOCALE_COVERAGE_PERCENT = 95.0
PLACEHOLDER_RE = re.compile(r"%(?:\d+\$)?(?:@|lld)")
KNOWN_REGIONS_RE = re.compile(r"knownRegions\s*=\s*\((.*?)\);", re.DOTALL)

SHARED_FEATURE_KEYS: tuple[str, ...] = (
    "about.project.diagnostics.label",
    "about.project.diagnostics.sub",
    "downloads.card.memory_warning",
    "downloads.memory_fit.badge.fits",
    "downloads.memory_fit.badge.tight",
    "downloads.memory_fit.badge.wont_fit",
    "downloads.memory_fit.tooltip.guard",
    "downloads.memory_fit.tooltip.metal",
    "downloads.suggested.hint.usable_memory",
    "logs.empty.search",
    "logs.export_diagnostics",
    "logs.exporting",
    "logs.row.search.label",
    "logs.search.clear",
    "logs.search.placeholder",
    "models.error.dismiss",
    "models.error.retry",
    "server.row.save_logs",
    "server.row.save_logs.sub",
    "common.dismiss",
    "common.retry",
    "downloads.search.error",
    "status.banner.connecting",
    "status.banner.offline",
    "status.banner.setup_button",
    "status.banner.setup_required",
    "status.tile.loading",
    "status.tile.offline",
    "welcome.api_key.generate_button",
    "welcome.button.open_app",
    "welcome.button.view_logs",
    "welcome.error.server_exited",
    "welcome.error.startup_failed",
    "welcome.error.startup_timeout",
    "welcome.warning.api_key_setup_failed",
    "askai.error.copied",
    "askai.error.copy",
    "askai.error.hide_details",
    "askai.error.show_details",
    "quant.estimate.failed",
    "quant.preflight.disk_alert",
    "quant.preflight.disk_low",
    "quant.preflight.disk_ok",
    "quant.preflight.memory_mode.full",
    "quant.preflight.memory_mode.streaming",
    "quant.preflight.ram_alert",
    "quant.preflight.ram_low",
    "quant.preflight.ram_ok",
    "quant.preflight.ram_override",
)


class StringUnit(TypedDict, total=False):
    state: str
    value: str


class LocalizationValue(TypedDict, total=False):
    stringUnit: StringUnit


class CatalogEntry(TypedDict, total=False):
    comment: str
    extractionState: str
    localizations: dict[str, LocalizationValue]
    shouldTranslate: bool


class XCStringsCatalog(TypedDict):
    sourceLanguage: str
    strings: dict[str, CatalogEntry]
    version: str


def _load_declared_locales(plist_path: Path) -> list[str]:
    payload = plistlib.loads(plist_path.read_bytes())
    locales = payload.get("CFBundleLocalizations")
    assert isinstance(locales, list)
    result: list[str] = []
    for item in locales:
        assert isinstance(item, str)
        result.append(item)
    return result


def _load_known_regions(pbxproj_path: Path) -> list[str]:
    text = pbxproj_path.read_text(encoding="utf-8")
    match = KNOWN_REGIONS_RE.search(text)
    assert match is not None, "knownRegions block not found in project.pbxproj"
    regions: list[str] = []
    for raw_line in match.group(1).splitlines():
        token = raw_line.strip().rstrip(",").strip().strip('"')
        if token:
            regions.append(token)
    return regions


def _load_catalog(xcstrings_path: Path) -> XCStringsCatalog:
    raw = json.loads(xcstrings_path.read_text(encoding="utf-8"))
    assert isinstance(raw, dict)
    source_language = raw.get("sourceLanguage")
    version = raw.get("version")
    strings_raw = raw.get("strings")
    assert isinstance(source_language, str)
    assert isinstance(version, str)
    assert isinstance(strings_raw, dict)

    strings: dict[str, CatalogEntry] = {}
    for key, entry_raw in strings_raw.items():
        assert isinstance(key, str) and isinstance(entry_raw, dict)
        entry: CatalogEntry = {}
        should_translate = entry_raw.get("shouldTranslate")
        if isinstance(should_translate, bool):
            entry["shouldTranslate"] = should_translate
        locs_raw = entry_raw.get("localizations")
        if isinstance(locs_raw, dict):
            locs: dict[str, LocalizationValue] = {}
            for lang, loc_raw in locs_raw.items():
                if not isinstance(lang, str) or not isinstance(loc_raw, dict):
                    continue
                su_raw = loc_raw.get("stringUnit")
                if isinstance(su_raw, dict):
                    unit: StringUnit = {}
                    val = su_raw.get("value")
                    state = su_raw.get("state")
                    if isinstance(val, str):
                        unit["value"] = val
                    if isinstance(state, str):
                        unit["state"] = state
                    locs[lang] = {"stringUnit": unit}
            entry["localizations"] = locs
        strings[key] = entry

    return {
        "sourceLanguage": source_language,
        "version": version,
        "strings": strings,
    }


def _normalized_placeholders(text: str) -> list[str]:
    tokens = PLACEHOLDER_RE.findall(text)
    return sorted("%@" if token.endswith("@") else "%lld" for token in tokens)


def _evaluate_declared_locales(
    catalog: XCStringsCatalog,
    declared_locales: list[str],
    min_coverage_percent: float = MINIMUM_LOCALE_COVERAGE_PERCENT,
) -> tuple[dict[str, float], list[str]]:
    strings = catalog["strings"]
    translatable = {
        key: entry
        for key, entry in strings.items()
        if entry.get("shouldTranslate") is not False
    }
    assert translatable, "Catalog contains no translatable keys"

    coverage: dict[str, float] = {}
    violations: list[str] = []

    for locale in declared_locales:
        translated = 0
        for key, entry in translatable.items():
            locs = entry.get("localizations", {})
            en_val = locs.get("en", {}).get("stringUnit", {}).get("value", key)

            if locale == "en":
                if en_val:
                    translated += 1
                continue

            val = locs.get(locale, {}).get("stringUnit", {}).get("value")
            if not val:
                continue
            translated += 1

            expected_ph = _normalized_placeholders(en_val)
            actual_ph = _normalized_placeholders(val)
            if actual_ph != expected_ph:
                violations.append(
                    f"placeholder mismatch for {locale!r} key {key!r}: "
                    f"expected {expected_ph}, got {actual_ph}"
                )

        pct = 100.0 * translated / len(translatable)
        coverage[locale] = pct
        if pct < min_coverage_percent:
            violations.append(
                f"locale {locale!r} coverage {pct:.2f}% is below "
                f"{min_coverage_percent:.1f}% ({translated}/{len(translatable)})"
            )

    return coverage, violations


def test_declared_locales_match_pbxproj_known_regions() -> None:
    declared = _load_declared_locales(INFO_PLIST_PATH)
    assert declared == ["en", "de", "it", "zh-Hans"]

    regions = _load_known_regions(PBXPROJ_PATH)
    assert "Base" in regions
    assert set(regions) - {"Base"} == set(declared)


def test_declared_locales_meet_coverage_floor_and_placeholder_parity() -> None:
    declared = _load_declared_locales(INFO_PLIST_PATH)
    catalog = _load_catalog(XCSTRINGS_PATH)
    assert catalog["sourceLanguage"] == "en"

    coverage, violations = _evaluate_declared_locales(catalog, declared)
    assert not violations, "\n".join(violations[:10])
    for locale in declared:
        assert coverage[locale] >= MINIMUM_LOCALE_COVERAGE_PERCENT


def test_shared_feature_keys_are_translated_for_all_declared_locales() -> None:
    declared = _load_declared_locales(INFO_PLIST_PATH)
    catalog = _load_catalog(XCSTRINGS_PATH)
    strings = catalog["strings"]

    assert len(SHARED_FEATURE_KEYS) == 49
    for key in SHARED_FEATURE_KEYS:
        assert key in strings, f"Missing feature key {key!r} from catalog"
        locs = strings[key].get("localizations", {})
        for locale in declared:
            val = locs.get(locale, {}).get("stringUnit", {}).get("value")
            assert val, f"Feature key {key!r} is untranslated for {locale!r}"


def test_partial_locales_remain_preserved_in_catalog() -> None:
    catalog = _load_catalog(XCSTRINGS_PATH)
    strings = catalog["strings"]
    counts = {lang: 0 for lang in ("ja", "zh-Hant", "ko", "ru")}
    for entry in strings.values():
        locs = entry.get("localizations", {})
        for lang in counts:
            if locs.get(lang, {}).get("stringUnit", {}).get("value"):
                counts[lang] += 1

    assert counts["ja"] >= 67
    assert counts["zh-Hant"] >= 74
    assert counts["ko"] >= 100
    assert counts["ru"] >= 1444


def test_gate_rejects_under_threshold_locale_and_dropped_placeholders() -> None:
    catalog = _load_catalog(XCSTRINGS_PATH)
    declared_with_partial = _load_declared_locales(INFO_PLIST_PATH) + ["ja", "ru"]
    coverage, violations = _evaluate_declared_locales(catalog, declared_with_partial)

    assert coverage["ja"] < MINIMUM_LOCALE_COVERAGE_PERCENT
    assert coverage["ru"] < MINIMUM_LOCALE_COVERAGE_PERCENT
    assert any("locale 'ja' coverage" in v for v in violations)
    assert any("locale 'ru' coverage" in v for v in violations)

    synthetic: XCStringsCatalog = {
        "sourceLanguage": "en",
        "version": "1.0",
        "strings": {
            "sample.error": {
                "localizations": {
                    "en": {
                        "stringUnit": {
                            "state": "translated",
                            "value": "Failed: %@ (%lld)",
                        }
                    },
                    "de": {
                        "stringUnit": {
                            "state": "translated",
                            "value": "Fehlgeschlagen: %@",
                        }
                    },
                }
            }
        },
    }
    _, ph_violations = _evaluate_declared_locales(synthetic, ["en", "de"])
    assert any(
        "placeholder mismatch for 'de' key 'sample.error'" in v for v in ph_violations
    )

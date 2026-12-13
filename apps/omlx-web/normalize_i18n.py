import json
from pathlib import Path

# Shared multi-word technical terms, product/brand names, keyboard shortcuts,
# and metric format strings that are intentionally identical to English in
# non-English locale catalogs.
ALLOWED_SHARED_ENGLISH_VALUES: frozenset[str] = frozenset(
    {
        " · rank {rank}",
        "--- Q{id} [{label}] ---",
        "CPU GDN {pct}%",
        "Claude API",
        "Claude Code",
        "Claude Desktop",
        "Copilot CLI",
        "DGX Spark",
        "DeepSeek Harness",
        "Dense W6S (Hybrid MLX MoE)",
        "Dense W8S (Hybrid MLX MoE)",
        "GDN {pct}%",
        "GoMLX Dense W6S (Hybrid MoE)",
        "GoMLX Dense W8S (Hybrid MoE)",
        "GoMLX Hybrid W6/W4",
        "GoMLX Hybrid W8/W4",
        "GoMLX MoE W6/W4 (Switch)",
        "GoMLX MoE W8/W4 (Switch)",
        "GoMLX Preset",
        "GoMLX SymBlock (M5/M6 NAX)",
        "Hermes Agent",
        "Hugging Face",
        "Hybrid W6/W4",
        "Hybrid W8/W4",
        "JACCL · Thunderbolt RDMA",
        "LM Studio",
        "Lightning MTP",
        "MLP {pct}%",
        "Min P",
        "Mistral Vibe",
        "MoE W6/W4 (SymSwitchLinear)",
        "MoE W8/W4 (SymSwitchLinear)",
        "OpenAI API",
        "PDF · DOCX · PPTX",
        "PP TPS",
        "PP TPS/req",
        "PP1024 / TG128",
        "Português (Brasil)",
        "RHT + int16",
        "Shift + Enter",
        "TG TPS",
        "TPOT (ms/tok)",
        "TTFT (ms)",
        "Top K",
        "Top P",
        "VLM MTP",
        "{product_name} - {tagline}",
        "{product_name} Admin",
        "oQ / oQe / oQh",
        'root ::= "YES"',
        "tok/s gen",
        "tok/s prefill",
    }
)


def is_verbatim_english_prose(key: str, value: object, en_value: object) -> bool:
    """Return True if a non-English value is a verbatim multi-word English copy."""
    if not isinstance(value, str) or not isinstance(en_value, str):
        return False
    if value != en_value:
        return False
    # Native language names (e.g. settings.language.pt-BR) are always allowed.
    if key.startswith("settings.language.") and key.count(".") == 2:
        suffix = key.split(".")[-1]
        if suffix not in {
            "section_label",
            "label",
            "group_complete",
            "group_partial",
            "partial_notice",
        }:
            return False
    # Single-word cognates/acronyms/units are not multi-word prose.
    if len(en_value.strip().split()) < 2:
        return False
    return en_value not in ALLOWED_SHARED_ENGLISH_VALUES


def normalize(i18n_dir: Path | None = None) -> dict[str, dict[str, int]]:
    """Normalize non-English catalogs: remove stale keys, prune English prose, keep sparse."""
    if i18n_dir is None:
        i18n_dir = Path(__file__).parent / "omlx_web" / "i18n"

    en_path = i18n_dir / "en.json"
    if not en_path.exists():
        print(f"Error: Could not find {en_path}")
        return {}

    with open(en_path, "r", encoding="utf-8") as f:
        en_data = json.load(f)

    summary: dict[str, dict[str, int]] = {}
    for file_path in sorted(i18n_dir.glob("*.json")):
        if file_path.name == "en.json":
            continue

        print(f"Normalizing {file_path.name}...")

        with open(file_path, "r", encoding="utf-8") as f:
            lang_data = json.load(f)

        removed = set(lang_data.keys()) - set(en_data.keys())
        if removed:
            print(f"  Removing {len(removed)} stale keys")

        pruned_english = 0
        normalized_data: dict[str, object] = {}
        for key, en_value in en_data.items():
            if key not in lang_data:
                continue
            value = lang_data[key]
            if is_verbatim_english_prose(key, value, en_value):
                pruned_english += 1
                continue
            normalized_data[key] = value

        missing_count = len(en_data) - len(normalized_data)
        if pruned_english:
            print(f"  Pruned {pruned_english} verbatim English multi-word entries")
        if missing_count:
            print(
                f"  Sparse catalog: {len(normalized_data)}/{len(en_data)} keys "
                f"({missing_count} omitted for runtime English fallback)"
            )

        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(normalized_data, f, indent=2, ensure_ascii=False)
            f.write("\n")

        summary[file_path.stem] = {
            "kept": len(normalized_data),
            "total": len(en_data),
            "removed_stale": len(removed),
            "pruned_english": pruned_english,
            "omitted": missing_count,
        }
    return summary


if __name__ == "__main__":
    normalize()
    print("Done.")

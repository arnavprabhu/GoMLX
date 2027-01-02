import json
import re
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path

import pytest
from jinja2 import Environment, FileSystemLoader, StrictUndefined, TemplateRuntimeError
from jinja2.exceptions import UndefinedError

ROOT = Path(__file__).parents[1]
BASE = (ROOT / "omlx_web/templates/base.html").read_text(encoding="utf-8")
LOGIN = (ROOT / "omlx_web/templates/login.html").read_text(encoding="utf-8")
THEME = (ROOT / "omlx_web/static/css/theme.css").read_text(encoding="utf-8")
DASHBOARD = (ROOT / "omlx_web/static/css/dashboard.css").read_text(encoding="utf-8")
CHAT = (ROOT / "omlx_web/templates/chat.html").read_text(encoding="utf-8")
BENCH = (ROOT / "omlx_web/templates/dashboard/_bench.html").read_text(encoding="utf-8")
APPLICATIONS = (
    ROOT / "omlx_web/templates/dashboard/blocks/_applications.html"
).read_text(encoding="utf-8")
UI_MACROS = (ROOT / "omlx_web/templates/components/ui.html").read_text(encoding="utf-8")
STATUS = (ROOT / "omlx_web/static/css/status.css").read_text(encoding="utf-8")
TAILWIND = (ROOT / "omlx_web/static/css/tailwind.css").read_text(encoding="utf-8")
PAGES = sorted((ROOT / "omlx_web/templates").rglob("*.html")) + sorted(
    (ROOT / "omlx_web/static/js").glob("*.js")
)


def _palette_hex(name: str) -> str:
    channels = re.search(rf"--palette-{re.escape(name)}:\s*(\d+) (\d+) (\d+);", THEME)
    assert channels is not None
    return "#" + "".join(f"{int(value):02x}" for value in channels.groups())


def _css_color(stylesheet: str, selector: str, property_name: str) -> str:
    rule = re.search(rf"{selector}\s*\{{([^}}]*)\}}", stylesheet, re.DOTALL)
    assert rule is not None
    color = re.search(
        rf"{re.escape(property_name)}:\s*rgb\(var\(--palette-([a-z0-9-]+)\)\)",
        rule.group(1),
    )
    assert color is not None
    return _palette_hex(color.group(1))


def _relative_luminance(color: str) -> float:
    channels = [int(color[index : index + 2], 16) / 255 for index in (1, 3, 5)]
    linear = [
        value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4
        for value in channels
    ]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def _contrast_ratio(first: str, second: str) -> float:
    first_luminance = _relative_luminance(first)
    second_luminance = _relative_luminance(second)
    lighter = max(first_luminance, second_luminance)
    darker = min(first_luminance, second_luminance)
    return (lighter + 0.05) / (darker + 0.05)


def test_focus_ring_uses_theme_aware_two_pixel_outline():
    focus_rule = re.search(r"(?:^|\n):focus-visible\s*\{([^}]*)\}", THEME, re.DOTALL)
    assert focus_rule is not None
    body = focus_rule.group(1)
    # !important is load-bearing: Tailwind's .focus\:outline-none:focus utility
    # (0,2,0) outranks a bare :focus-visible (0,1,0) and loads after theme.css.
    assert "outline: 2px solid var(--focus-ring-color) !important;" in body
    assert "outline-offset: 2px;" in body
    assert "scroll-margin-top:" in body
    assert (
        "scroll-margin-bottom: calc(var(--dashboard-sticky-bottom-height, 0px) + 1rem);"
        in body
    )
    assert "var(--text-primary" not in body
    settings_layout_rule = re.search(
        r"\.settings-layout\s*\{([^}]*)\}", DASHBOARD, re.DOTALL
    )
    assert settings_layout_rule is not None
    assert "--dashboard-sticky-bottom-height:" in settings_layout_rule.group(1)
    sticky_bar_rule = re.search(
        r"\.settings-sticky-bar\s*\{([^}]*)\}", DASHBOARD, re.DOTALL
    )
    assert sticky_bar_rule is not None
    assert "--dashboard-sticky-bottom-height: 0px;" in sticky_bar_rule.group(1)
    narrow_settings_rule = re.search(
        r"@media\s*\(max-width:\s*640px\)\s*\{.*?\.settings-layout\s*\{([^}]*)\}",
        DASHBOARD,
        re.DOTALL,
    )
    assert narrow_settings_rule is not None
    assert "--dashboard-sticky-bottom-height:" in narrow_settings_rule.group(1)
    mouse_focus_rule = re.search(
        r":focus:not\(:focus-visible\)\s*\{([^}]*)\}", THEME, re.DOTALL
    )
    assert mouse_focus_rule is not None
    assert "outline: none;" in mouse_focus_rule.group(1)
    assert "[data-enhanced-readability] :focus-visible" not in BASE
    assert (
        re.search(r"input:focus\s*,\s*select:focus\s*,\s*textarea:focus", BASE) is None
    )


def test_focus_ring_contrasts_with_login_backgrounds():
    light_ring = _css_color(THEME, r":root", "--focus-ring-color")
    light_control = _css_color(THEME, r":root", "--bg-secondary")
    dark_ring = _css_color(THEME, r'\[data-theme="dark"\]', "--focus-ring-color")
    dark_page = _css_color(THEME, r'\[data-theme="dark"\]', "--bg-primary")
    dark_control = _css_color(THEME, r'\[data-theme="dark"\]', "--bg-secondary")
    assert _contrast_ratio(light_ring, "#ffffff") >= 3
    assert _contrast_ratio(light_ring, light_control) >= 3
    assert _contrast_ratio(dark_ring, dark_page) >= 3
    assert _contrast_ratio(dark_ring, dark_control) >= 3


@pytest.mark.parametrize("mode", [r":root", r'\[data-theme="dark"\]'])
def test_syntax_colours_contrast_with_the_code_background(mode):
    hljs = (ROOT / "omlx_web/static/css/hljs-theme.css").read_text(encoding="utf-8")
    code_bg = _css_color(THEME, mode, "--code-bg")
    for token in set(re.findall(r"(?<![-\w])color:\s*var\(--([a-z-]+)\)", hljs)):
        colour = _css_color(THEME, mode, f"--{token}")
        assert _contrast_ratio(colour, code_bg) >= 4.3, token


class _ColorStepParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.offenders = []

    def handle_starttag(self, tag, attrs):
        classes = " ".join(v or "" for name, v in attrs if name in ("class", ":class"))
        steps = set(re.findall(r"[\w:-]+", classes))
        if (
            ("text-red-500" in steps and tag not in ("i", "button", "svg"))
            or {"bg-neutral-900", "hover:bg-neutral-700"} <= steps
            or "hover:bg-neutral-150" in steps
        ):
            self.offenders.append(f"line {self.getpos()[0]}: <{tag}> {classes}")


def test_error_text_and_hovers_use_a_readable_color_step():
    offenders = []
    for page in PAGES:
        if page.suffix != ".html":
            continue
        parser = _ColorStepParser()
        parser.feed(page.read_text(encoding="utf-8"))
        offenders += [f"{page.relative_to(ROOT)} {item}" for item in parser.offenders]
    assert not offenders, "\n".join(offenders)


def test_no_low_contrast_important_focus_overrides():
    low_contrast_shadow = re.compile(
        r":focus[^{]*\{[^}]*box-shadow:[^;]*rgb\(var\(--palette-(?:white|black)\)\s*/\s*0\.1\)[^;]*!important",
        re.DOTALL,
    )
    for name, source in (
        ("base.html", BASE),
        ("dashboard.css", DASHBOARD),
        ("login.html", LOGIN),
    ):
        assert (
            low_contrast_shadow.search(source) is None
        ), f"{name} contains a low-contrast !important focus box-shadow override"

    for tag in re.findall(
        r"<(?:button|input|select|textarea|a)\b[^>]*>", LOGIN, re.DOTALL
    ):
        assert "focus:outline-none" not in tag
    assert "focus:outline-none" not in APPLICATIONS
    assert "focus:outline-none" not in BENCH
    assert "focus:outline-none" not in UI_MACROS

    inline_edit = re.search(r"\.inline-edit-textarea\s*\{([^}]*)\}", CHAT, re.DOTALL)
    assert inline_edit is not None
    assert "outline: none" not in inline_edit.group(1)

    webkit_thumb = re.search(
        r'\.reasoning-slider input\[type="range"\]:focus-visible::-webkit-slider-thumb\s*\{([^}]*)\}',
        CHAT,
        re.DOTALL,
    )
    moz_thumb = re.search(
        r'\.reasoning-slider input\[type="range"\]:focus-visible::-moz-range-thumb\s*\{([^}]*)\}',
        CHAT,
        re.DOTALL,
    )
    assert webkit_thumb is not None
    assert moz_thumb is not None
    assert moz_thumb.group(1).strip() == webkit_thumb.group(1).strip()


INTERACTIVE_TAGS = frozenset({"button", "input", "select", "textarea", "a", "summary"})
FOCUS_FALLBACK_PREFIXES = (
    "focus:ring",
    "focus:border",
    "focus-visible:ring",
    "focus-visible:border",
)


class _InteractiveControlParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.controls: list[tuple[int, str, dict[str, str]]] = []

    def handle_starttag(self, tag, attrs):
        if tag in INTERACTIVE_TAGS:
            self.controls.append(
                (self.getpos()[0], tag, {k: (v or "") for k, v in attrs})
            )


def test_interactive_controls_never_suppress_keyboard_focus_outline():
    composer_wrapper = re.search(
        r"\.input-container:focus-within\s*\{([^}]*)\}", CHAT, re.DOTALL
    )
    assert composer_wrapper is not None
    assert "border-color:" in composer_wrapper.group(1)
    assert "outline: none !important" not in CHAT
    assert (
        re.search(
            r'\.reasoning-slider input\[type="range"\]:focus\s*\{[^}]*outline:\s*none',
            CHAT,
            re.DOTALL,
        )
        is None
    )

    violations = []
    for page in PAGES:
        source = page.read_text(encoding="utf-8")
        if page.suffix == ".js":
            if "focus:outline-none" in source:
                violations.append(
                    f"{page.relative_to(ROOT)}: JS sets focus:outline-none"
                )
            continue
        # Raw-line check catches class strings passed through macro arguments,
        # which the tag parser cannot see. Only programmatic-focus containers
        # (<main tabindex="-1"> skip targets, the modal <h4>) may keep it.
        for number, line in enumerate(source.splitlines(), start=1):
            if (
                "focus:outline-none" in line
                and "<main" not in line
                and "<h4" not in line
            ):
                violations.append(
                    f"{page.relative_to(ROOT)}:{number}: focus:outline-none on a control"
                )
        parser = _InteractiveControlParser()
        parser.feed(source)
        for line_no, tag, attrs in parser.controls:
            tokens = (attrs.get("class", "") + " " + attrs.get(":class", "")).split()
            if "focus:outline-none" in tokens:
                violations.append(
                    f"{page.relative_to(ROOT)}:{line_no}: <{tag}> focus:outline-none"
                )
            if "outline-none" in tokens and not any(
                token.startswith(FOCUS_FALLBACK_PREFIXES) for token in tokens
            ):
                violations.append(
                    f"{page.relative_to(ROOT)}:{line_no}: <{tag}> bare outline-none"
                )
    assert not violations, (
        "interactive controls must keep the unified :focus-visible outline:\n"
        + "\n".join(violations)
    )


def _css_palette_channel(stylesheet: str, selector: str, property_name: str) -> str:
    rule = re.search(rf"{selector}\s*\{{([^}}]*)\}}", stylesheet, re.DOTALL)
    assert rule is not None
    color = re.search(
        rf"{re.escape(property_name)}:\s*var\(--palette-([a-z0-9-]+)\)",
        rule.group(1),
    )
    assert color is not None
    return _palette_hex(color.group(1))


def _status_fallback_color(selector: str) -> str:
    rule = re.search(rf"{selector}\s*\{{([^}}]*)\}}", STATUS, re.DOTALL)
    assert rule is not None
    color = re.search(
        r"var\(--[a-z0-9-]+,\s*rgb\(var\(--palette-([a-z0-9-]+)\)\)\)",
        rule.group(1),
    )
    assert color is not None
    return _palette_hex(color.group(1))


def test_default_theme_text_and_accent_tokens_meet_aa_contrast():
    surfaces = ("--bg-primary", "--bg-secondary", "--bg-tertiary")
    tokens = (
        "--text-primary",
        "--text-secondary",
        "--text-tertiary",
        "--text-muted",
        "--text-danger",
        "--link-color",
        "--timeline-accent",
    )
    for selector in (r":root", r'\[data-theme="dark"\]'):
        bg_colors = {s: _css_color(THEME, selector, s) for s in surfaces}
        for token in tokens:
            fg = _css_color(THEME, selector, token)
            for surface_name, bg in bg_colors.items():
                ratio = _contrast_ratio(fg, bg)
                assert (
                    ratio >= 4.5
                ), f"{selector} {token} ({fg}) on {surface_name} ({bg}) = {ratio:.2f}:1"


def _blend_hex(fg: str, alpha: float, bg: str) -> str:
    fg_rgb = [int(fg[i : i + 2], 16) for i in (1, 3, 5)]
    bg_rgb = [int(bg[i : i + 2], 16) for i in (1, 3, 5)]
    blended = [round(fg_rgb[i] * alpha + bg_rgb[i] * (1 - alpha)) for i in range(3)]
    return "#" + "".join(f"{c:02x}" for c in blended)


def _css_hex_token(stylesheet: str, selector: str, property_name: str) -> str:
    rule = re.search(rf"{selector}\s*\{{([^}}]*)\}}", stylesheet, re.DOTALL)
    assert rule is not None
    color = re.search(
        rf"{re.escape(property_name)}:\s*(#[0-9a-fA-F]{{6}})\s*;",
        rule.group(1),
    )
    assert color is not None
    return color.group(1).lower()


def test_light_neutral_scale_and_status_fallbacks_meet_aa_contrast():
    light_surfaces = {
        s: _css_color(THEME, r":root", s)
        for s in ("--bg-primary", "--bg-secondary", "--bg-tertiary")
    }
    dark_surfaces = {
        s: _css_color(THEME, r'\[data-theme="dark"\]', s)
        for s in ("--bg-primary", "--bg-secondary", "--bg-tertiary")
    }

    for channel in ("--text-scale-300", "--text-scale-400", "--text-scale-500"):
        fg = _css_palette_channel(THEME, r":root", channel)
        for surface_name, bg in light_surfaces.items():
            ratio = _contrast_ratio(fg, bg)
            assert (
                ratio >= 4.5
            ), f":root {channel} ({fg}) on {surface_name} ({bg}) = {ratio:.2f}:1"

    for selector in (
        r"\.text-green-500",
        r"\.text-green-600",
        r"\.text-amber-400",
        r"\.text-red-500",
        r"\.text-red-900",
        r"\.hover\\:text-red-500:hover",
    ):
        fg = _status_fallback_color(selector)
        for surface_name, bg in light_surfaces.items():
            ratio = _contrast_ratio(fg, bg)
            assert (
                ratio >= 4.5
            ), f"status.css {selector} ({fg}) on {surface_name} ({bg}) = {ratio:.2f}:1"

    amber_light_fg = _status_fallback_color(r"\.text-amber-400")
    amber_soft_bg = _palette_hex("amber-50")
    assert _contrast_ratio(amber_light_fg, amber_soft_bg) >= 3.0

    dark_bg_primary = dark_surfaces["--bg-primary"]
    dark_status_checks = (
        (r'\[data-theme="dark"\] \.text-green-500', "green-500"),
        (r'\[data-theme="dark"\] \.text-green-600', "green-500"),
        (r'\[data-theme="dark"\] \.text-green-700', "green-500"),
        (r'\[data-theme="dark"\] \.text-green-800', "green-500"),
        (r'\[data-theme="dark"\] \.text-green-900', "green-500"),
        (r'\[data-theme="dark"\] \.text-amber-400', "amber-500"),
        (r'\[data-theme="dark"\] \.text-amber-500', "amber-500"),
        (r'\[data-theme="dark"\] \.text-amber-700', "amber-500"),
        (r'\[data-theme="dark"\] \.text-amber-800', "amber-500"),
        (r'\[data-theme="dark"\] \.text-amber-900', "amber-500"),
        (r'\[data-theme="dark"\] \.text-red-400', "red-500"),
        (r'\[data-theme="dark"\] \.text-red-500', "red-500"),
        (r'\[data-theme="dark"\] \.text-red-600', "red-500"),
        (r'\[data-theme="dark"\] \.text-red-700', "red-500"),
        (r'\[data-theme="dark"\] \.text-red-800', "red-500"),
        (r'\[data-theme="dark"\] \.text-red-900', "red-500"),
        (r'\[data-theme="dark"\] \.text-blue-700', "blue-500"),
        (r'\[data-theme="dark"\] \.text-blue-800', "blue-500"),
        (r'\[data-theme="dark"\] \.text-blue-900', "blue-500"),
    )
    for selector, soft_palette in dark_status_checks:
        fg = _status_fallback_color(selector)
        soft_bg = _blend_hex(_palette_hex(soft_palette), 0.15, dark_bg_primary)
        for surface_name, bg in (
            *dark_surfaces.items(),
            (f"{soft_palette}-soft", soft_bg),
        ):
            ratio = _contrast_ratio(fg, bg)
            assert (
                ratio >= 4.5
            ), f"status.css {selector} ({fg}) on {surface_name} ({bg}) = {ratio:.2f}:1"


def test_dark_decorative_tag_overrides_meet_aa_contrast():
    dark_bg = _css_color(THEME, r'\[data-theme="dark"\]', "--bg-primary")
    tag_checks = (
        (r'\[data-theme="dark"\] \.text-emerald-900', "emerald-500"),
        (r'\[data-theme="dark"\] \.text-purple-600', "purple-500"),
    )
    for selector, soft_palette in tag_checks:
        fg = _css_color(DASHBOARD, selector, "color")
        soft_bg = _blend_hex(_palette_hex(soft_palette), 0.15, dark_bg)
        for surface_name, bg in (
            ("--bg-primary", dark_bg),
            (f"{soft_palette}-soft", soft_bg),
        ):
            ratio = _contrast_ratio(fg, bg)
            assert (
                ratio >= 4.5
            ), f"dashboard.css {selector} ({fg}) on {surface_name} ({bg}) = {ratio:.2f}:1"


def test_solid_control_tokens_and_templates_meet_aa_contrast():
    pairs = (
        ("--solid-warning-fg", "--solid-warning-bg"),
        ("--solid-warning-fg", "--solid-warning-hover"),
        ("--solid-success-fg", "--solid-success-bg"),
        ("--solid-success-fg", "--solid-success-hover"),
        ("--solid-danger-fg", "--solid-danger-bg"),
        ("--solid-danger-fg", "--solid-danger-hover"),
        ("--solid-neutral-fg", "--solid-neutral-bg"),
    )
    for selector in (r":root", r'\[data-theme="dark"\]'):
        for fg_token, bg_token in pairs:
            fg = _css_color(THEME, selector, fg_token)
            bg = _css_color(THEME, selector, bg_token)
            ratio = _contrast_ratio(fg, bg)
            assert (
                ratio >= 4.5
            ), f"{selector} {fg_token} ({fg}) on {bg_token} ({bg}) = {ratio:.2f}:1"

    for cls in ("solid-warning", "solid-success", "solid-danger", "solid-neutral"):
        rule = re.search(rf"\.{cls}\s*\{{([^}}]*)\}}", DASHBOARD, re.DOTALL)
        assert rule is not None, f"dashboard.css missing .{cls}"
        assert "background-color:" in rule.group(1)
        assert "color:" in rule.group(1)

    audited_templates = (
        "omlx_web/templates/dashboard.html",
        "omlx_web/templates/dashboard/_bench.html",
        "omlx_web/templates/dashboard/_modal_model_settings.html",
        "omlx_web/templates/dashboard/_models.html",
        "omlx_web/templates/dashboard/blocks/_cache_observability.html",
        "omlx_web/templates/dashboard/blocks/_serving_stats.html",
        "omlx_web/templates/dashboard/_cluster.html",
    )
    for rel_path in audited_templates:
        content = (ROOT / rel_path).read_text(encoding="utf-8")
        assert "bg-amber-600 text-white" not in content, rel_path
        assert "bg-emerald-500 text-white" not in content, rel_path
        assert "bg-emerald-600 text-white" not in content, rel_path
        assert "bg-red-500 text-white" not in content, rel_path
        assert "text-white bg-red-500" not in content, rel_path
        assert "bg-neutral-400 text-white" not in content, rel_path

    model_settings = (
        ROOT / "omlx_web/templates/dashboard/_modal_model_settings.html"
    ).read_text(encoding="utf-8")
    assert model_settings.count("? 'solid-success border'") >= 3


def test_syntax_highlight_tokens_meet_aa_contrast_on_code_bg():
    tokens = (
        "--syntax-built-in",
        "--syntax-keyword",
        "--syntax-name",
        "--syntax-comment",
        "--syntax-section",
    )
    for selector in (r":root", r'\[data-theme="dark"\]'):
        code_bg = _css_color(THEME, selector, "--code-bg")
        for token in tokens:
            fg = _css_hex_token(THEME, selector, token)
            ratio = _contrast_ratio(fg, code_bg)
            assert (
                ratio >= 4.5
            ), f"{selector} {token} ({fg}) on --code-bg ({code_bg}) = {ratio:.2f}:1"

    for expected in (
        ".markdown-content pre code .hljs-built_in",
        ".markdown-content pre code .hljs-symbol",
        "color: var(--syntax-built-in);",
        ".markdown-content pre code .hljs-keyword",
        "color: var(--syntax-keyword);",
        ".markdown-content pre code .hljs-name",
        ".markdown-content pre code .hljs-quote",
        "color: var(--syntax-name);",
        ".markdown-content pre code .hljs-comment",
        "color: var(--syntax-comment);",
        ".markdown-content pre code .hljs-section",
        "color: var(--syntax-section);",
    ):
        assert expected in CHAT, f"chat.html missing syntax override: {expected}"


def test_login_dark_text_overrides_use_semantic_tokens():
    assert "--palette-zinc-500" not in LOGIN
    assert "--palette-zinc-600" not in LOGIN
    assert "placeholder-neutral-400" not in LOGIN
    assert (
        '[data-theme="dark"] .text-neutral-500 { color: var(--text-tertiary) !important; }'
        in LOGIN
    )
    assert (
        '[data-theme="dark"] .text-neutral-400 { color: var(--text-muted) !important; }'
        in LOGIN
    )
    dark_tertiary = _css_color(THEME, r'\[data-theme="dark"\]', "--text-tertiary")
    dark_muted = _css_color(THEME, r'\[data-theme="dark"\]', "--text-muted")
    for surface in ("--bg-primary", "--bg-secondary", "--bg-tertiary"):
        bg = _css_color(THEME, r'\[data-theme="dark"\]', surface)
        assert _contrast_ratio(dark_tertiary, bg) >= 4.5
        assert _contrast_ratio(dark_muted, bg) >= 4.5


def test_global_placeholder_token_and_rule_meet_wcag_aa():
    assert "--text-placeholder: var(--text-muted);" in THEME
    assert (
        ":root input::placeholder,\n"
        ":root textarea::placeholder {\n"
        "    color: var(--text-placeholder);\n"
        "    opacity: 1;\n"
        "}"
    ) in THEME
    assert (
        ":root input::-moz-placeholder,\n"
        ":root textarea::-moz-placeholder {\n"
        "    color: var(--text-placeholder);\n"
        "    opacity: 1;\n"
        "}"
    ) in THEME

    # Verify --text-muted (which --text-placeholder aliases) meets >= 4.5:1 on
    # primary, secondary, and tertiary surfaces in both light and dark modes.
    for selector in (r":root", r'\[data-theme="dark"\]'):
        placeholder_fg = _css_color(THEME, selector, "--text-muted")
        for surface in ("--bg-primary", "--bg-secondary", "--bg-tertiary"):
            bg = _css_color(THEME, selector, surface)
            ratio = _contrast_ratio(placeholder_fg, bg)
            assert (
                ratio >= 4.5
            ), f"{selector} --text-placeholder ({placeholder_fg}) on {surface} ({bg}) = {ratio:.2f}:1"

    # Zero templates or scripts may apply the failing placeholder-neutral-400 class.
    for page in PAGES:
        source = page.read_text(encoding="utf-8")
        assert (
            "placeholder-neutral-400" not in source
        ), f"failing placeholder-neutral-400 utility found in {page.relative_to(ROOT)}"

    # Redundant local overrides removed; component-specific overrides preserved.
    assert ".settings-rail__search-input::placeholder" not in DASHBOARD
    assert ".input-container textarea::placeholder" not in CHAT
    assert (
        ".theme-editor .theme-mode-cell .theme-hex-input::placeholder { color: var(--theme-cell-placeholder); }"
        in DASHBOARD
    )
    assert (
        "[data-enhanced-readability] ::placeholder { color: var(--text-primary) !important; opacity: 1 !important; }"
        in BASE
    )


# docs/web-ui-design.md spells out the ramp: caption 10, xs 12, sm 14, base/lg
# 16/18, xl/2xl 20/24, and it names one arbitrary value — the serving stat
# figures at `lg:text-[32px]`. Everything else must name a step.
ALLOWED_ARBITRARY_SIZES = frozenset({"32px"})
ARBITRARY_SIZE = re.compile(r"text-\[(\d+(?:\.\d+)?px)\]")


def test_no_font_size_outside_the_ramp():
    stray = []
    for page in PAGES:
        source = page.read_text(encoding="utf-8")
        for match in ARBITRARY_SIZE.finditer(source):
            if match.group(1) not in ALLOWED_ARBITRARY_SIZES:
                stray.append(f"{page.relative_to(ROOT)}: text-[{match.group(1)}]")
    assert not stray, "name a step of the ramp instead:\n" + "\n".join(stray)


def test_the_step_below_xs_reaches_the_compiled_stylesheet():
    # `caption` comes from theme.extend.fontSize, so a config change that drops
    # it would silently leave the 10px labels at the browser default.
    assert ".text-caption{font-size:10px}" in TAILWIND


def test_minimum_target_size_utilities_reach_the_compiled_stylesheet():
    assert ".min-w-6{min-width:1.5rem}" in TAILWIND
    assert ".min-h-6{min-height:1.5rem}" in TAILWIND


class _SwallowedTagParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.swallowed = []

    def handle_starttag(self, tag, attrs):
        if any("<" in name for name, _ in attrs):
            self.swallowed.append(f"line {self.getpos()[0]}: <{tag}>")


def test_start_tags_close_before_the_next_element():
    # A start tag missing its ">" reads the next element as attribute names,
    # which hides icons such as the copy-button SVG.
    broken = []
    for page in PAGES:
        if page.suffix != ".html":
            continue
        parser = _SwallowedTagParser()
        parser.feed(page.read_text(encoding="utf-8"))
        broken += [f"{page.relative_to(ROOT)} {item}" for item in parser.swallowed]
    assert not broken, "\n".join(broken)


SWITCH = re.compile(r"<button\b[^>]*\bw-11 h-6\b[^>]*>", re.DOTALL)
DTYPE = re.compile(r"<button\b[^>]*\boqDtype\b[^>]*>", re.DOTALL)
SEGMENTED_ITEM = re.compile(r"<button\b[^>]*\bsegmented__item\b[^>]*>", re.DOTALL)
COMPOSER_SWITCH_BTN = re.compile(
    r"<button\b[^>]*>(?:(?!</button>).)*?\bcomposer-switch\b(?:(?!</button>).)*?</button>",
    re.DOTALL,
)


def test_toggle_controls_expose_their_state():
    # Switches, segmented options, and dtype buttons must expose their state
    # programmatically so screen readers announce pressed/checked state.
    unexposed = []
    for page in PAGES:
        if page.suffix != ".html":
            continue
        source = page.read_text(encoding="utf-8")
        tags = [tag for tag in SWITCH.findall(source) if "aria-checked" not in tag]
        tags += [tag for tag in DTYPE.findall(source) if "aria-pressed" not in tag]
        tags += [
            tag for tag in SEGMENTED_ITEM.findall(source) if "aria-pressed" not in tag
        ]
        tags += [
            tag
            for tag in COMPOSER_SWITCH_BTN.findall(source)
            if (
                'role="switch"' not in tag
                and 'role="menuitemcheckbox"' not in tag
                and 'role="{{ role }}"' not in tag
            )
            or "aria-checked" not in tag
        ]
        unexposed += [
            f"{page.relative_to(ROOT)} {' '.join(tag.split())}" for tag in tags
        ]
    assert not unexposed, "state is not exposed for:\n" + "\n".join(unexposed)


def test_shared_sort_macros_render_native_buttons():
    ui = (ROOT / "omlx_web/templates/components/ui.html").read_text(encoding="utf-8")
    models = (ROOT / "omlx_web/templates/dashboard/_models.html").read_text(
        encoding="utf-8"
    )
    settings = (ROOT / "omlx_web/templates/dashboard/_settings.html").read_text(
        encoding="utf-8"
    )

    assert ":aria-sort=" in ui
    assert "macro sort_button(" in ui
    assert '<button type="button" @click="toggleTableSort(' in ui
    assert "{{ ui.sort_button('name'" in models
    assert "{{ ui.sort_button('type'" in models
    assert "{{ ui.sort_button('size'" in models
    assert "{{ ui.sort_button('status'" in models
    assert "{{ ui.sort_button('pinned'" in models
    assert "{{ ui.sort_button('is_hidden'" in models
    assert "{{ ui.sort_button('is_default'" in models
    assert not re.search(r"<div\b[^>]*toggleManagerSort", models)
    assert "activeTab === 'models'" not in settings
    assert not re.search(r"<div\b[^>]*toggleSort\(", settings)


def test_remediated_clickables_use_native_buttons():
    settings = (ROOT / "omlx_web/templates/dashboard/_settings.html").read_text(
        encoding="utf-8"
    )
    modal = (
        ROOT / "omlx_web/templates/dashboard/_modal_model_settings.html"
    ).read_text(encoding="utf-8")
    bench = (ROOT / "omlx_web/templates/dashboard/_bench_accuracy.html").read_text(
        encoding="utf-8"
    )
    chat = (ROOT / "omlx_web/templates/chat.html").read_text(encoding="utf-8")

    # Inline cache edits and reset thinking control
    assert re.search(r'<button type="button"[^>]*editingHotCache = true', settings)
    assert re.search(r'<button type="button"[^>]*editingCache = true', settings)
    assert not re.search(r"<span\b[^>]*editing(?:Hot)?Cache = true", settings)
    assert re.search(
        r'<button type="button"[^>]*modelSettings\.enable_thinking = null',
        modal,
        re.DOTALL,
    )
    assert not re.search(
        r"<p\b[^>]*modelSettings\.enable_thinking = null", modal, re.DOTALL
    )

    # Benchmark card uses sibling button with aria-pressed and z-10 select
    bench_btn = re.search(
        r'<button type="button"[^>]*accBenchmarks\[b\.key\] = !accBenchmarks\[b\.key\][^>]*>',
        bench,
        re.DOTALL,
    )
    assert bench_btn is not None
    assert ":aria-pressed=" in bench_btn.group(0)
    assert not re.search(
        r"<div\b[^>]*accBenchmarks\[b\.key\] = !accBenchmarks\[b\.key\]", bench
    )
    select_start = bench.index('<select x-model.number="accSampleSizes[b.key]"')
    select_end = bench.index("</select>", select_start)
    assert "relative z-10" in bench[select_start:select_end]

    # Chat controls: conversation row, thinking headers, timeline dots, profile rows
    assert not re.search(r"<div\b[^>]*loadChat\(chat\.id\)", chat)
    assert re.search(r'<button type="button"[^>]*@click="loadChat\(chat\.id\)"', chat)
    assert not re.search(r'<div\b[^>]*class="thinking-header"', chat)
    # 1 in Jinja thinking_bubble macro, 1 in the JS _buildThinkingBlockHtml
    # helper and 1 in _buildActiveThinkContainerHtml.
    assert (
        len(re.findall(r'<button type="button"[^>]*class="thinking-header"', chat)) == 3
    )
    timeline_btn = re.search(
        r'<button type="button"[^>]*@click="scrollToMessage\(dot\.index\)"[^>]*>',
        chat,
        re.DOTALL,
    )
    assert timeline_btn is not None
    assert "@focus=" in timeline_btn.group(0)
    assert "@blur=" in timeline_btn.group(0)
    assert ":aria-label=" in timeline_btn.group(0)
    assert not re.search(r"<div\b[^>]*selectPromptProfile\(p\.name\)", chat)
    assert re.search(
        r'<button type="button"[^>]*@click="selectPromptProfile\(p\.name\)"[^>]*:aria-pressed=',
        chat,
        re.DOTALL,
    )
    assert not re.search(r"<div\b[^>]*selectProfileOption\('__custom__'\)", chat)
    assert re.search(
        r'<button type="button"[^>]*@click="selectProfileOption\(\'__custom__\'\)"[^>]*:aria-pressed=',
        chat,
        re.DOTALL,
    )


def test_chat_lightbox_images_are_wrapped_in_buttons_with_alt():
    chat = (ROOT / "omlx_web/templates/chat.html").read_text(encoding="utf-8")
    assert not re.search(r"<img\b[^>]*openImageModal", chat)
    wrappers = re.findall(
        r'<button type="button"[^>]*@click="openImageModal\(imgUrl\)"[^>]*>\s*<img\b[^>]*>',
        chat,
        re.DOTALL,
    )
    assert len(wrappers) == 2
    for wrapper in wrappers:
        assert ":aria-label=" in wrapper
        assert 'alt=""' in wrapper


def test_theme_preview_canvas_stays_aria_hidden_without_tabindex():
    settings = (ROOT / "omlx_web/templates/dashboard/_settings.html").read_text(
        encoding="utf-8"
    )
    canvas = re.search(
        r'<canvas\b[^>]*class="theme-preview"[^>]*>', settings, re.DOTALL
    )
    assert canvas is not None
    assert 'aria-hidden="true"' in canvas.group(0)
    assert "tabindex" not in canvas.group(0)


def _render_template(template_name: str) -> str:
    translations = json.loads(
        (ROOT / "omlx_web/i18n/en.json").read_text(encoding="utf-8")
    )

    def _translate(key: str, **kwargs) -> str:
        value = translations.get(key, key)
        for placeholder, replacement in kwargs.items():
            value = value.replace("{" + placeholder + "}", str(replacement))
        return value

    env = Environment(loader=FileSystemLoader(str(ROOT / "omlx_web/templates")))
    env.globals["t"] = _translate
    env.globals["static"] = lambda path: f"/static/{path}"
    env.globals["custom_theme"] = lambda: {}
    return env.get_template(template_name).render(
        lang="en",
        translations_json=json.dumps(translations),
        locale_data=translations,
        version="0.0.0",
        api_key="",
        auth_enabled=False,
        error="",
        next="/",
    )


class _FormLabelAuditParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids: list[str] = []
        self.labels_for: list[str] = []
        self.label_depth = 0
        self.x_for_depth = 0
        self.x_for_static_ids: list[tuple[int, str, str]] = []
        self.controls: list[tuple[int, str, dict[str, str], bool]] = []

    def handle_starttag(self, tag, attrs):
        attr_map = {k: (v or "") for k, v in attrs}
        line = self.getpos()[0]
        if tag == "template" and ("x-for" in attr_map):
            self.x_for_depth += 1
        elem_id = attr_map.get("id", "").strip()
        if elem_id:
            self.ids.append(elem_id)
            if self.x_for_depth > 0:
                self.x_for_static_ids.append((line, tag, elem_id))
        if tag == "label":
            self.label_depth += 1
            target = attr_map.get("for", "").strip()
            if target:
                self.labels_for.append(target)
        is_switch = attr_map.get("role") == "switch"
        is_input = tag == "input" and attr_map.get("type", "text").lower() != "hidden"
        is_select = tag == "select"
        is_textarea = tag == "textarea"
        if is_switch or is_input or is_select or is_textarea:
            self.controls.append((line, tag, attr_map, self.label_depth > 0))

    def handle_endtag(self, tag):
        if tag == "label" and self.label_depth > 0:
            self.label_depth -= 1
        if tag == "template" and self.x_for_depth > 0:
            self.x_for_depth -= 1


@pytest.mark.parametrize("template_name", ["dashboard.html", "chat.html", "login.html"])
def test_rendered_controls_have_programmatic_names_and_unique_ids(template_name: str):
    parser = _FormLabelAuditParser()
    parser.feed(_render_template(template_name))

    id_counts = Counter(parser.ids)
    duplicate_ids = sorted(
        f"{elem_id} ({count}x)" for elem_id, count in id_counts.items() if count > 1
    )
    assert (
        not duplicate_ids
    ), f"{template_name} contains duplicate static IDs:\n" + "\n".join(duplicate_ids)

    assert (
        not parser.x_for_static_ids
    ), f"{template_name} defines static IDs inside x-for loops:\n" + "\n".join(
        f"line {line}: <{tag} id={elem_id!r}>"
        for line, tag, elem_id in parser.x_for_static_ids
    )

    valid_ids = set(id_counts)
    dangling_for = sorted(set(parser.labels_for) - valid_ids)
    assert (
        not dangling_for
    ), f"{template_name} has <label for> without matching id:\n" + "\n".join(
        dangling_for
    )

    label_targets = set(parser.labels_for)
    unlabeled = []
    for line, tag, attrs, wrapped_in_label in parser.controls:
        has_aria_label = bool(
            attrs.get("aria-label", "").strip()
            or attrs.get(":aria-label", "").strip()
            or attrs.get("x-bind:aria-label", "").strip()
        )
        labelledby_refs = attrs.get("aria-labelledby", "").split()
        has_valid_labelledby = bool(labelledby_refs) and all(
            ref in valid_ids for ref in labelledby_refs
        )
        has_dynamic_labelledby = bool(
            attrs.get(":aria-labelledby", "").strip()
            or attrs.get("x-bind:aria-labelledby", "").strip()
        )
        has_label_for = bool(attrs.get("id", "").strip() in label_targets)
        if not (
            has_aria_label
            or has_valid_labelledby
            or has_dynamic_labelledby
            or has_label_for
            or wrapped_in_label
        ):
            hint = (
                attrs.get("x-model")
                or attrs.get("x-model.number")
                or attrs.get("name")
                or attrs.get("role")
                or ""
            )
            unlabeled.append(f"line {line}: <{tag}> ({hint})")

    assert (
        not unlabeled
    ), f"{template_name} has unlabeled form/switch controls:\n" + "\n".join(unlabeled)


def test_base_defines_global_live_regions_and_announcer():
    feedback_js = (ROOT / "omlx_web/static/js/feedback.js").read_text(encoding="utf-8")
    assert ".sr-only{" in TAILWIND
    assert 'id="omlx-sr-polite"' in BASE
    assert 'role="status" aria-live="polite" aria-atomic="true"' in BASE
    assert 'id="omlx-sr-assertive"' in BASE
    assert 'role="alert" aria-live="assertive" aria-atomic="true"' in BASE
    assert "window.omlxAnnounce = omlxAnnounce;" in feedback_js
    assert "omlxAnnounce(text, { politeness: style.live })" in feedback_js
    assert "wrapper.addEventListener('mouseenter'" in feedback_js
    assert "wrapper.addEventListener('mouseleave'" in feedback_js
    assert "wrapper.addEventListener('focusin'" in feedback_js
    assert "wrapper.addEventListener('focusout'" in feedback_js
    assert "event.key !== 'Escape'" in feedback_js
    assert "wrapper.setAttribute('role'" not in feedback_js
    assert "wrapper.setAttribute('aria-live'" not in feedback_js


def test_no_x_show_directly_on_live_regions_and_no_alert_role_on_buttons():
    class _LiveRegionAuditParser(HTMLParser):
        def __init__(self):
            super().__init__()
            self.x_show_live = []
            self.alert_buttons = []

        def handle_starttag(self, tag, attrs):
            attr_map = dict(attrs)
            role = attr_map.get("role")
            if "x-show" in attr_map and role in {"alert", "status"}:
                self.x_show_live.append(
                    f"line {self.getpos()[0]}: <{tag} role={role!r}>"
                )
            if tag == "button" and role == "alert":
                self.alert_buttons.append(
                    f"line {self.getpos()[0]}: <button role='alert'>"
                )

    x_show_violations = []
    button_violations = []
    for page in PAGES:
        if page.suffix != ".html":
            continue
        parser = _LiveRegionAuditParser()
        parser.feed(page.read_text(encoding="utf-8"))
        x_show_violations += [
            f"{page.relative_to(ROOT)} {v}" for v in parser.x_show_live
        ]
        button_violations += [
            f"{page.relative_to(ROOT)} {v}" for v in parser.alert_buttons
        ]

    for template_name in ("dashboard.html", "chat.html", "login.html"):
        parser = _LiveRegionAuditParser()
        parser.feed(_render_template(template_name))
        x_show_violations += [
            f"rendered:{template_name} {v}" for v in parser.x_show_live
        ]
        button_violations += [
            f"rendered:{template_name} {v}" for v in parser.alert_buttons
        ]

    assert not x_show_violations, (
        "x-show must not be placed directly on role=alert/status elements:\n"
        + "\n".join(x_show_violations)
    )
    assert (
        not button_violations
    ), "interactive <button> elements must not carry role=alert:\n" + "\n".join(
        button_violations
    )


def test_shared_progress_bar_macro_and_async_progress_bars():
    ui_macros = (ROOT / "omlx_web/templates/components/ui.html").read_text(
        encoding="utf-8"
    )
    macro = re.search(
        r"\{% macro progress_bar\(.*?\{%- endmacro %\}", ui_macros, re.DOTALL
    )
    assert macro is not None
    body = macro.group(0)
    assert 'role="progressbar"' in body
    assert 'aria-valuemin="0"' in body
    assert 'aria-valuemax="100"' in body
    assert ":aria-valuenow=" in body
    assert "aria-label=" in body

    models = (ROOT / "omlx_web/templates/dashboard/_models.html").read_text(
        encoding="utf-8"
    )
    settings = (ROOT / "omlx_web/templates/dashboard/_settings.html").read_text(
        encoding="utf-8"
    )
    cluster = (ROOT / "omlx_web/templates/dashboard/_cluster.html").read_text(
        encoding="utf-8"
    )
    modal_settings = (
        ROOT / "omlx_web/templates/dashboard/_modal_model_settings.html"
    ).read_text(encoding="utf-8")
    recommendations = (
        ROOT / "omlx_web/templates/dashboard/_recommendations.html"
    ).read_text(encoding="utf-8")
    active_models = (
        ROOT / "omlx_web/templates/dashboard/blocks/_active_models.html"
    ).read_text(encoding="utf-8")
    assert models.count("ui.progress_bar(") >= 3
    assert settings.count("ui.progress_bar(") >= 2
    assert cluster.count("ui.progress_bar(") >= 1
    assert modal_settings.count("ui.progress_bar(") >= 2
    assert recommendations.count("ui.progress_bar(") >= 1
    assert active_models.count("ui.progress_bar(") >= 1

    class _RenderedProgressParser(HTMLParser):
        def __init__(self):
            super().__init__()
            self.bars = []

        def handle_starttag(self, tag, attrs):
            attr_map = dict(attrs)
            if attr_map.get("role") == "progressbar":
                self.bars.append(attr_map)

    parser = _RenderedProgressParser()
    parser.feed(_render_template("dashboard.html"))
    assert len(parser.bars) >= 14
    for attrs in parser.bars:
        assert attrs.get("aria-valuemin") == "0"
        assert attrs.get("aria-valuemax") == "100"
        assert ":aria-valuenow" in attrs
        assert attrs.get("aria-label") or attrs.get(":aria-label")


def test_shared_meter_bar_macro_and_memory_gauges():
    ui_macros = (ROOT / "omlx_web/templates/components/ui.html").read_text(
        encoding="utf-8"
    )
    macro = re.search(
        r"\{% macro meter_bar\(.*?\{%- endmacro %\}", ui_macros, re.DOTALL
    )
    assert macro is not None
    body = macro.group(0)
    assert 'role="meter"' in body
    assert 'aria-valuemin="{{ min_value }}"' in body
    assert 'aria-valuemax="{{ max_value }}"' in body
    assert ":aria-valuenow=" in body
    assert "missing_aria_label_on_meter_bar()" in body

    env = Environment(
        loader=FileSystemLoader(str(ROOT / "omlx_web/templates")),
        undefined=StrictUndefined,
    )
    with pytest.raises(UndefinedError, match="missing_aria_label_on_meter_bar"):
        env.from_string(
            '{% import "components/ui.html" as ui %}'
            "{{ ui.meter_bar('50', width_expr='50') }}"
        ).render()

    direct_html = env.from_string(
        '{% import "components/ui.html" as ui %}'
        "{{ ui.meter_bar('50', aria_label='Memory', width_expr='50', valuetext_expr=\"'50%'\") }}"
    ).render()
    assert 'role="meter"' in direct_html
    assert 'aria-label="Memory"' in direct_html
    assert ':aria-valuenow="50"' in direct_html
    assert ":aria-valuetext=\"'50%'\"" in direct_html

    slot_html = env.from_string(
        '{% import "components/ui.html" as ui %}'
        "{% call ui.meter_bar('75', aria_label='Pressure', fill_style_expr='barStyle') %}"
        "<div data-threshold-marker></div>"
        "{% endcall %}"
    ).render()
    assert 'role="meter"' in slot_html
    assert "data-threshold-marker" in slot_html

    recommendations = (
        ROOT / "omlx_web/templates/dashboard/_recommendations.html"
    ).read_text(encoding="utf-8")
    active_models = (
        ROOT / "omlx_web/templates/dashboard/blocks/_active_models.html"
    ).read_text(encoding="utf-8")
    assert recommendations.count("ui.meter_bar(") >= 3
    assert active_models.count("ui.meter_bar(") >= 2

    class _RenderedMeterParser(HTMLParser):
        def __init__(self):
            super().__init__()
            self.meters = []

        def handle_starttag(self, tag, attrs):
            attr_map = dict(attrs)
            if attr_map.get("role") == "meter":
                self.meters.append(attr_map)

    parser = _RenderedMeterParser()
    parser.feed(_render_template("dashboard.html"))
    assert len(parser.meters) >= 5
    for attrs in parser.meters:
        assert attrs.get("aria-valuemin") is not None
        assert attrs.get("aria-valuemax") is not None
        assert ":aria-valuenow" in attrs
        assert attrs.get("aria-label") or attrs.get(":aria-label")


def test_status_banner_macro_wraps_x_show_in_persistent_live_region():
    ui_macros = (ROOT / "omlx_web/templates/components/ui.html").read_text(
        encoding="utf-8"
    )
    macro = re.search(
        r"\{% macro status_banner\(.*?\{%- endmacro %\}", ui_macros, re.DOTALL
    )
    assert macro is not None
    body = macro.group(0)
    assert 'aria-atomic="true"' in body
    assert "aria-live=" in body
    assert "role=" in body
    assert 'x-show="{{ show_expr }}"' in body
    # Outer wrapper must carry role/aria-live while x-show lives on the inner element.
    assert body.index("aria-live=") < body.index('x-show="{{ show_expr }}"')


def test_status_banners_and_inline_errors_use_persistent_live_regions():
    expected_banners = {
        "omlx_web/templates/login.html": ["ui.status_banner('error'"],
        "omlx_web/templates/dashboard.html": [
            "ui.status_banner('dashboardStatusBanner.visible'",
        ],
        "omlx_web/templates/dashboard/_status.html": [
            "ui.status_banner('statsStale'",
            "ui.status_banner(\"restartServer.status === 'error' || restartServer.status === 'unsupported'\"",
            "ui.status_banner('dashSaveError'",
        ],
        "omlx_web/templates/dashboard/_usage.html": [
            "ui.status_banner('error'",
            "ui.status_banner('disabled'",
            "ui.status_banner('loading && !data && !disabled'",
            "ui.status_banner('data.totals.requests === 0'",
        ],
        "omlx_web/templates/dashboard/_logs.html": [
            "ui.status_banner('logError'",
        ],
        "omlx_web/templates/dashboard/_recommendations.html": [
            "ui.status_banner('hfError'",
            "ui.status_banner('hfSuccess'",
            "ui.status_banner('recommendationsError && !recommendations'",
        ],
        "omlx_web/templates/dashboard/_cluster.html": [
            "ui.status_banner(\"wizardState() === 'error'\"",
            "ui.status_banner(\"versionMismatches().length && wizardState() !== 'error'\"",
            "ui.status_banner('manualError'",
            "ui.status_banner(\"join.state === 'error'\"",
            "ui.status_banner(\"join.state === 'awaiting_approval' && join.error\"",
            "ui.status_banner('pairing.error'",
            "ui.status_banner('planLoading'",
            "ui.status_banner('planError'",
            "ui.status_banner('planFitFailure'",
            "ui.status_banner('stagingError'",
            "ui.status_banner('membershipError'",
            "ui.status_banner('accelerator.running'",
            "ui.status_banner('accelerator.error'",
        ],
        "omlx_web/templates/dashboard/_settings.html": [
            "ui.status_banner('subKeyError'",
            "ui.status_banner('saveSuccess'",
            "ui.status_banner('saveError'",
            "ui.status_banner('globalSettingsDirty || saveError'",
            "ui.status_banner('restartServer.message'",
            "ui.status_banner('splashPath.error'",
            "ui.status_banner('splashOptionsError'",
            "ui.status_banner('transformersError'",
            "ui.status_banner(\"transformersStatus.runtime.state === 'error'\"",
            "ui.status_banner(\"latestTransformers.state !== 'installing' && (latestTransformers.error || latestTransformersPypi?.error)\"",
            "ui.status_banner('latestTransformers.failure'",
            "ui.status_banner('webSearchTest.message'",
            "ui.status_banner('customThemeJsonError'",
            "ui.status_banner('customThemeSaved'",
            "ui.status_banner('customThemeError'",
            "ui.status_banner('!customThemeInputsValid'",
            "ui.status_banner('themeImageError'",
        ],
        "omlx_web/templates/dashboard/_models.html": [
            "ui.status_banner(error_expr",
            "ui.status_banner(success_expr",
            "'hfError', 'hfSuccess'",
            "'msError', 'msSuccess'",
            "ui.status_banner('task.error'",
            "ui.status_banner('oqError'",
            "ui.status_banner('oqSuccess'",
            "ui.status_banner('uploadError'",
            "ui.status_banner('uploadSuccess'",
            "ui.status_banner(\"task.status === 'failed' && task.error\"",
        ],
        "omlx_web/templates/dashboard/_modal_model_settings.html": [
            "ui.status_banner('profileError'",
            "ui.status_banner(\"settingsApply.phase === 'error'\"",
            "ui.status_banner('modelSettingsValidation.message || modelSettingsSaveError'",
            "ui.status_banner(\"aneTuningForSelectedModel() && !aneTuning.running && aneTuning.status?.termination_reason && aneTuning.status?.status === 'error'\"",
            "ui.status_banner(\"aneTuningForSelectedModel() && !aneTuning.running && aneTuning.status?.termination_reason && aneTuning.status?.status !== 'error'\"",
            "ui.status_banner('aneTuningForSelectedModel() && aneTuning.error'",
        ],
        "omlx_web/templates/dashboard/blocks/_cache_observability.html": [
            "ui.status_banner('stats.runtime_cache?.ssd_cache_unavailable'",
        ],
        "omlx_web/templates/dashboard/_bench.html": ["ui.status_banner('benchError'"],
        "omlx_web/templates/dashboard/_bench_context.html": [
            "ui.status_banner('ctxBenchError'"
        ],
        "omlx_web/templates/dashboard/_bench_accuracy.html": [
            "ui.status_banner('accError'"
        ],
        "omlx_web/templates/chat.html": [
            "ui.status_banner('apiKeyError'",
            "ui.status_banner('isTemporaryChat()'",
            "ui.status_banner('chatSearchQuery.trim() && chatSearchError'",
            "ui.status_banner('chatSearchQuery.trim() && chatSearchLoading'",
            "ui.status_banner('chatSearchQuery.trim() && !chatSearchLoading && filteredChatHistory().length === 0'",
            "ui.status_banner(\"modelsLoadState === 'empty' || modelsLoadState === 'error'\"",
            "ui.status_banner(\"msg.role === 'assistant' && !msg._toolRound && msg._ui !== false && Boolean(msg._error)\"",
        ],
    }
    for rel_path, snippets in expected_banners.items():
        source = (ROOT / rel_path).read_text(encoding="utf-8")
        for snippet in snippets:
            assert snippet in source, f"{rel_path} missing {snippet}"

    cluster_source = (ROOT / "omlx_web/templates/dashboard/_cluster.html").read_text(
        encoding="utf-8"
    )
    assert cluster_source.count("ui.status_banner('pairing.error'") >= 3

    settings_source = (ROOT / "omlx_web/templates/dashboard/_settings.html").read_text(
        encoding="utf-8"
    )
    sticky_bar = re.search(
        r'class="settings-sticky-bar".*?class="settings-sticky-bar__actions"',
        settings_source,
        re.DOTALL,
    )
    assert sticky_bar is not None
    assert "aria-live=" not in sticky_bar.group(0)


def test_cluster_toasts_use_region_without_duplicate_live_roles():
    cluster_html = (ROOT / "omlx_web/templates/dashboard/_cluster.html").read_text(
        encoding="utf-8"
    )
    assert "data-cluster-toasts" not in cluster_html

    base_html = (ROOT / "omlx_web/templates/base.html").read_text(encoding="utf-8")
    toast_block = re.search(
        r"<div[^>]*id=\"omlx-toast-stack\"[^>]*>",
        base_html,
        re.DOTALL,
    )
    assert toast_block is not None
    block = toast_block.group(0)
    assert 'role="region"' in block
    assert "aria-label=" in block
    assert 'role="status"' not in block
    assert 'role="alert"' not in block
    assert "aria-live=" not in block

    cluster_js = (ROOT / "omlx_web/static/js/cluster.js").read_text(encoding="utf-8")
    assert (
        "window.omlxAnnounce(message, type === 'error' ? 'assertive' : 'polite')"
        in cluster_js
    )
    common_js = (ROOT / "omlx_web/static/js/common.js").read_text(encoding="utf-8")
    assert "window.omlxAnnounce(" in common_js
    assert (
        len(
            re.findall(
                r"window\.omlxCommon\.copyText\([^;]*announceKey:\s*'cluster\.common\.copied'",
                cluster_js,
            )
        )
        >= 2
    )


def test_benchmark_progress_bars_and_milestones():
    class _ProgressBarParser(HTMLParser):
        def __init__(self):
            super().__init__()
            self.bars = []

        def handle_starttag(self, tag, attrs):
            attr_map = dict(attrs)
            if attr_map.get("role") == "progressbar":
                self.bars.append(attr_map)

    for template_name in (
        "dashboard/_bench.html",
        "dashboard/_bench_context.html",
        "dashboard/_bench_accuracy.html",
    ):
        parser = _ProgressBarParser()
        parser.feed(_render_template(template_name))
        assert parser.bars, f"{template_name} missing role=progressbar"
        attrs = parser.bars[0]
        assert attrs.get("aria-valuemin") == "0"
        assert attrs.get("aria-valuemax") == "100"
        assert ":aria-valuenow" in attrs
        assert "aria-label" in attrs

    dashboard_js = (ROOT / "omlx_web/static/js/dashboard.js").read_text(
        encoding="utf-8"
    )
    for key in (
        "bench.progress.starting",
        "bench.progress.completed",
        "bench.progress.cancelled",
        "ctx_bench.progress.starting",
        "ctx_bench.progress.completed",
        "ctx_bench.progress.cancelled",
        "acc_bench.progress.starting",
        "acc_bench.progress.completed",
        "acc_bench.progress.cancelled",
    ):
        assert f"window.omlxAnnounce(window.t('{key}'), 'polite')" in dashboard_js
    common_js = (ROOT / "omlx_web/static/js/common.js").read_text(encoding="utf-8")
    assert "window.omlxAnnounce(" in common_js
    assert re.search(
        r"window\.omlxCommon\.copyText\([^;]*announceKey:\s*'cluster\.common\.copied'",
        dashboard_js,
    )


def test_chat_streaming_and_warnings_expose_status_semantics():
    chat_html = (ROOT / "omlx_web/templates/chat.html").read_text(encoding="utf-8")
    assert 'id="messagesContainer"' in chat_html
    assert 'role="log" aria-live="off"' in chat_html
    assert re.search(
        r'x-ref="streamingOutput"[^>]*aria-live="off"', chat_html, re.DOTALL
    )
    assert re.search(
        r'<div role="alert" aria-live="assertive" aria-atomic="true">\s*<div x-show="msg\._web && !msg\._web\.ok"',
        chat_html,
    )
    assert re.search(
        r'<div role="status" aria-live="polite" aria-atomic="true">\s*<div x-show="uploadImages\.length >= 12"',
        chat_html,
    )
    assert (
        "window.omlxAnnounce(window.t('chat.status.starting'), 'polite')" in chat_html
    )
    assert (
        "window.omlxAnnounce(window.t('chat.status.completed'), 'polite')" in chat_html
    )
    assert "window.omlxAnnounce(window.t('chat.status.stopped'), 'polite')" in chat_html
    assert "window.omlxAnnounce(error.message || 'Error', 'assertive')" in chat_html
    common_js = (ROOT / "omlx_web/static/js/common.js").read_text(encoding="utf-8")
    assert "window.omlxAnnounce(" in common_js
    assert re.search(
        r"window\.omlxCommon\.copyText\([^;]*announceKey:\s*'cluster\.common\.copied'",
        chat_html,
    )
    assert (
        "window.omlxAnnounce(window.t('cluster.common.copied') || 'Copied!', 'polite')"
        in chat_html
    )
    save_fn = re.search(
        r"savePromptProfile\(\)\s*\{.*?deletePromptProfile\(", chat_html, re.DOTALL
    )
    assert save_fn is not None
    assert "window.omlxAnnounce(" in save_fn.group(0)
    assert "chat.status.prompt_profile_saved" in save_fn.group(0)

    delete_fn = re.search(
        r"deletePromptProfile\(name\)\s*\{.*?startRenamingPromptProfile\(",
        chat_html,
        re.DOTALL,
    )
    assert delete_fn is not None
    assert "window.omlxAnnounce(" in delete_fn.group(0)
    assert "chat.status.prompt_profile_deleted" in delete_fn.group(0)


def test_replace_icon_hides_decorative_lucide_svgs():
    fn = re.search(
        r"function replaceIcon\(el\)\s*\{(.*?)function processAll\b",
        BASE,
        re.DOTALL,
    )
    assert fn is not None, "replaceIcon(el) not found in base.html"
    body = fn.group(1)
    for attr in ("aria-label", ":aria-label", "aria-labelledby", ":aria-labelledby"):
        assert attr in body, f"replaceIcon must check {attr} before hiding SVG"
    assert "role" in body and "'img'" in body
    assert "setAttribute('aria-hidden', 'true')" in body
    assert "setAttribute('focusable', 'false')" in body


def test_icon_button_macro_exists_and_requires_accessible_name():
    ui_macros = (ROOT / "omlx_web/templates/components/ui.html").read_text(
        encoding="utf-8"
    )
    macro = re.search(
        r"\{%-?\s*macro\s+icon_button\((.*?)\)\s*-?%\}(.*?)\{%-?\s*endmacro\s*-?%\}",
        ui_macros,
        re.DOTALL,
    )
    assert macro is not None, "ui.icon_button macro not found in components/ui.html"
    body = macro.group(2)
    assert 'type="button"' in body
    assert "aria_label" in body and "aria_label_expr" in body
    assert 'aria-hidden="true"' in body
    assert "data-lucide=" in body


class _IconButtonAndSvgParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.in_script = False
        self.in_style = False
        self.button_stack = []
        self.buttons = []
        self.svgs = []

    def handle_starttag(self, tag, attrs):
        if tag == "script":
            self.in_script = True
            return
        if tag == "style":
            self.in_style = True
            return
        if self.in_script or self.in_style:
            return
        attr_dict = dict(attrs)
        if tag == "svg":
            self.svgs.append((self.getpos()[0], attr_dict))
        if tag == "button":
            self.button_stack.append(
                {
                    "line": self.getpos()[0],
                    "attrs": attr_dict,
                    "text": [],
                    "has_x_text": "x-text" in attr_dict,
                    "has_icon": False,
                    "has_jinja_expr": False,
                }
            )
        elif self.button_stack:
            current = self.button_stack[-1]
            if "x-text" in attr_dict:
                current["has_x_text"] = True
            if tag in ("svg", "i") or "data-lucide" in attr_dict:
                current["has_icon"] = True

    def handle_data(self, data):
        if self.in_script or self.in_style or not self.button_stack:
            return
        cleaned = re.sub(r"\{#.*?#\}", "", data, flags=re.DOTALL)
        if "{{" in cleaned:
            self.button_stack[-1]["has_jinja_expr"] = True
        cleaned = re.sub(r"\{%.*?%\}", "", cleaned, flags=re.DOTALL)
        if cleaned.strip():
            self.button_stack[-1]["text"].append(cleaned.strip())

    def handle_endtag(self, tag):
        if tag == "script":
            self.in_script = False
            return
        if tag == "style":
            self.in_style = False
            return
        if self.in_script or self.in_style:
            return
        if tag == "button" and self.button_stack:
            self.buttons.append(self.button_stack.pop())


ARIA_NAME_ATTRS = frozenset(
    {
        "aria-label",
        ":aria-label",
        "x-bind:aria-label",
        "aria-labelledby",
        ":aria-labelledby",
    }
)


def test_icon_only_buttons_have_explicit_aria_labels():
    unnamed = []
    for page in PAGES:
        if page.suffix != ".html" or page.name == "ui.html":
            continue
        parser = _IconButtonAndSvgParser()
        parser.feed(page.read_text(encoding="utf-8"))
        for button in parser.buttons:
            if not button["has_icon"]:
                continue
            has_visible_text = (
                bool(button["text"]) or button["has_x_text"] or button["has_jinja_expr"]
            )
            has_aria_name = any(attr in button["attrs"] for attr in ARIA_NAME_ATTRS)
            if not has_visible_text and not has_aria_name:
                unnamed.append(f"{page.relative_to(ROOT)}:{button['line']}")
    assert not unnamed, (
        "icon-only buttons must declare aria-label / :aria-label / aria-labelledby:\n"
        + "\n".join(unnamed)
    )


def test_decorative_inline_svgs_are_hidden_from_assistive_tech():
    unhidden = []
    for page in PAGES:
        if page.suffix != ".html":
            continue
        parser = _IconButtonAndSvgParser()
        parser.feed(page.read_text(encoding="utf-8"))
        for line, attrs in parser.svgs:
            is_informative = attrs.get("role") == "img" or any(
                attr in attrs for attr in ARIA_NAME_ATTRS
            )
            if is_informative:
                continue
            if attrs.get("aria-hidden") != "true" or attrs.get("focusable") != "false":
                unhidden.append(f"{page.relative_to(ROOT)}:{line}")
    assert not unhidden, (
        "decorative inline <svg> elements must set aria-hidden='true' and focusable='false':\n"
        + "\n".join(unhidden)
    )


def test_credential_input_macro_enforces_required_args_and_autocomplete():
    from omlx_web import routes as webui

    env = Environment(loader=FileSystemLoader(str(ROOT / "omlx_web/templates")))
    env.globals["raise_template_error"] = webui.templates.env.globals[
        "raise_template_error"
    ]

    def render_macro(call: str) -> str:
        return str(
            env.from_string('{% import "components/ui.html" as ui %}' + call).render()
        )

    rendered = render_macro(
        "{{ ui.credential_input(id='pw', model_expr='secret', autocomplete='new-password', "
        "invalid_expr='err', error_id='pw_err', hint_id='pw_hint', readonly_expr='busy') }}"
    )
    assert 'id="pw"' in rendered
    assert 'x-model="secret"' in rendered
    assert 'autocomplete="new-password"' in rendered
    assert ":aria-invalid=\"err ? 'true' : 'false'\"" in rendered
    assert ":aria-describedby=\"err ? 'pw_hint pw_err' : 'pw_hint'\"" in rendered
    assert ':readonly="busy"' in rendered

    banner = render_macro(
        "{% call ui.status_banner('err', kind='alert', id_attr='pw_err') %}Bad{% endcall %}"
    )
    assert 'role="alert" aria-live="assertive" aria-atomic="true"' in banner
    assert 'id="pw_err" x-show="err"' in banner
    assert banner.index("aria-live=") < banner.index('x-show="err"')
    assert "<button" not in banner

    dismissible_banner = render_macro(
        "{% call ui.status_banner('err', kind='status', dismiss_expr=\"err = ''\", "
        "dismiss_label='Dismiss', dismiss_focus_targets=\"['#picker', $refs.input]\") %}"
        "Notice{% endcall %}"
    )
    assert 'role="status" aria-live="polite" aria-atomic="true"' in dismissible_banner
    assert dismissible_banner.index("aria-live=") < dismissible_banner.index(
        'x-show="err"'
    )
    assert 'aria-label="Dismiss"' in dismissible_banner
    assert 'title="Dismiss"' in dismissible_banner
    assert (
        "window.omlxCommon?.focusFirstAvailable(['#picker', $refs.input])"
        in dismissible_banner
    )
    assert 'aria-hidden="true"' in dismissible_banner

    for invalid_call, message in (
        (
            "{{ ui.credential_input(id='', model_expr='secret', autocomplete='current-password') }}",
            "credential_input requires id and model_expr",
        ),
        (
            "{{ ui.credential_input(id='pw', model_expr='', autocomplete='current-password') }}",
            "credential_input requires id and model_expr",
        ),
        (
            "{{ ui.credential_input(id='pw', model_expr='secret', autocomplete='on') }}",
            "credential_input autocomplete must be 'new-password', 'current-password' or 'off'",
        ),
    ):
        with pytest.raises(TemplateRuntimeError, match=re.escape(message)):
            render_macro(invalid_call)


def test_auth_forms_use_credential_input_and_programmatic_error_links():
    login_src = (ROOT / "omlx_web/templates/login.html").read_text(encoding="utf-8")
    chat_src = (ROOT / "omlx_web/templates/chat.html").read_text(encoding="utf-8")

    assert login_src.count("ui.credential_input(") == 3
    assert "ui.credential_input(" in chat_src
    assert "ui.status_banner('apiKeyError'" in chat_src
    assert "this.apiKeyDismissed = false;" in chat_src

    class _IdAttrParser(HTMLParser):
        def __init__(self):
            super().__init__()
            self.by_id: dict[str, tuple[str, dict[str, str]]] = {}

        def handle_starttag(self, tag, attrs):
            attr_map = {k: (v or "") for k, v in attrs}
            elem_id = attr_map.get("id", "").strip()
            if elem_id:
                self.by_id[elem_id] = (tag, attr_map)

    login_parser = _IdAttrParser()
    login_parser.feed(_render_template("login.html"))
    for expected_id in (
        "setup_error",
        "setup_api_key",
        "setup_api_key_confirm",
        "setup_api_key_hint",
        "login_error",
        "api_key",
    ):
        assert expected_id in login_parser.by_id, f"login.html missing #{expected_id}"

    setup_key = login_parser.by_id["setup_api_key"][1]
    assert setup_key["autocomplete"] == "off"
    assert "errorField === 'setup_api_key'" in setup_key[":aria-invalid"]
    assert "setup_api_key_hint" in setup_key[":aria-describedby"]
    assert "setup_error" in setup_key[":aria-describedby"]
    assert setup_key["@input"] == "clearError()"

    setup_confirm = login_parser.by_id["setup_api_key_confirm"][1]
    assert setup_confirm["autocomplete"] == "off"
    assert "errorField === 'setup_api_key_confirm'" in setup_confirm[":aria-invalid"]
    assert "setup_api_key_hint" in setup_confirm[":aria-describedby"]
    assert "setup_error" in setup_confirm[":aria-describedby"]
    assert setup_confirm["@input"] == "clearError()"

    login_key = login_parser.by_id["api_key"][1]
    assert login_key["autocomplete"] == "current-password"
    assert login_key[":aria-invalid"] == "error ? 'true' : 'false'"
    assert login_key[":aria-describedby"] == "error ? 'login_error' : null"
    assert login_key["@input"] == "clearError()"

    chat_parser = _IdAttrParser()
    chat_parser.feed(_render_template("chat.html"))
    assert "chat_api_key_error" in chat_parser.by_id
    assert "chat_api_key" in chat_parser.by_id
    chat_key = chat_parser.by_id["chat_api_key"][1]
    assert chat_key["autocomplete"] == "current-password"
    assert chat_key[":aria-invalid"] == "apiKeyError ? 'true' : 'false'"
    assert chat_key[":aria-describedby"] == "apiKeyError ? 'chat_api_key_error' : null"
    assert chat_key["@input"] == "apiKeyError = ''"


def test_error_attrs_and_switch_macro_error_bindings():
    for autoescape in (False, True):
        env = Environment(
            loader=FileSystemLoader(str(ROOT / "omlx_web/templates")),
            autoescape=autoescape,
        )

        def render_macro(call: str, _env=env) -> str:
            return str(
                _env.from_string(
                    '{% import "components/ui.html" as ui %}' + call
                ).render()
            )

        class _SingleTagParser(HTMLParser):
            def __init__(self):
                super().__init__()
                self.attrs: dict[str, str] = {}

            def handle_starttag(self, tag, attrs):
                if not self.attrs:
                    self.attrs = {k: (v or "") for k, v in attrs}

        def parse_tag(html: str) -> dict[str, str]:
            parser = _SingleTagParser()
            parser.feed(html)
            return parser.attrs

        basic = parse_tag(
            render_macro("<input {{ ui.error_attrs('fieldErr', 'field-err-id') }}>")
        )
        assert basic[":aria-invalid"] == "fieldErr ? 'true' : 'false'"
        assert basic[":aria-describedby"] == "fieldErr ? 'field-err-id' : null"

        with_hint = parse_tag(
            render_macro(
                "<input {{ ui.error_attrs('fieldErr', 'field-err-id', error_expr='formErr', hint_id='field-hint') }}>"
            )
        )
        assert with_hint[":aria-invalid"] == "fieldErr ? 'true' : 'false'"
        assert (
            with_hint[":aria-describedby"]
            == "formErr ? 'field-hint field-err-id' : 'field-hint'"
        )

        dynamic = parse_tag(
            render_macro(
                "<input {{ ui.error_attrs('pairing.error', \"'row-err-' + row.id\", dynamic_error_id=True) }}>"
            )
        )
        assert dynamic[":aria-invalid"] == "pairing.error ? 'true' : 'false'"
        assert (
            dynamic[":aria-describedby"]
            == "pairing.error ? ('row-err-' + row.id) : null"
        )

        dynamic_with_hint = parse_tag(
            render_macro(
                "<input {{ ui.error_attrs('pairing.error', \"'row-err-' + row.id\", hint_id='row-hint', dynamic_error_id=True) }}>"
            )
        )
        assert (
            dynamic_with_hint[":aria-describedby"]
            == "pairing.error ? ('row-hint ' + ('row-err-' + row.id)) : 'row-hint'"
        )

        plain_switch = parse_tag(
            render_macro("{{ ui.switch('enabled', 'enabled = !enabled') }}")
        )
        assert ":aria-invalid" not in plain_switch
        assert ":aria-describedby" not in plain_switch

        validated_switch = parse_tag(
            render_macro(
                "{{ ui.switch('enabled', 'enabled = !enabled', id_attr='sw-1', "
                "invalid_expr=\"err.field === 'sw'\", error_expr='err.msg', error_id='sw-err') }}"
            )
        )
        assert validated_switch["id"] == "sw-1"
        assert (
            validated_switch[":aria-invalid"] == "err.field === 'sw' ? 'true' : 'false'"
        )
        assert validated_switch[":aria-describedby"] == "err.msg ? 'sw-err' : null"


def test_dashboard_forms_expose_programmatic_aria_error_bindings():
    class _DashboardFormParser(HTMLParser):
        def __init__(self):
            super().__init__()
            self.id_counts: Counter[str] = Counter()
            self.by_id: dict[str, tuple[str, dict[str, str]]] = {}
            self.elements: list[tuple[str, dict[str, str], list[dict[str, str]]]] = []
            self._stack: list[tuple[str, dict[str, str]]] = []

        def handle_starttag(self, tag, attrs):
            attr_map = {k: (v or "") for k, v in attrs}
            elem_id = attr_map.get("id", "").strip()
            if elem_id:
                self.id_counts[elem_id] += 1
                self.by_id[elem_id] = (tag, attr_map)
            ancestors = [item[1] for item in self._stack]
            self.elements.append((tag, attr_map, ancestors))
            if tag not in {"input", "img", "br", "hr", "meta", "link"}:
                self._stack.append((tag, attr_map))

        def handle_endtag(self, tag):
            for idx in range(len(self._stack) - 1, -1, -1):
                if self._stack[idx][0] == tag:
                    del self._stack[idx:]
                    break

    parser = _DashboardFormParser()
    parser.feed(_render_template("dashboard.html"))

    expected_banner_ids = (
        "ms-error-a8-prefill",
        "ms-error-gpu-power-limit",
        "ms-error-qwen35-ane",
        "cluster-manual-error-empty",
        "cluster-manual-error-discovering",
        "cluster-plan-manual-error",
        "cluster-membership-manual-error",
        "cluster-target-pair-error",
        "cluster-membership-pair-error",
        "settings-sub-key-error",
        "settings-splash-path-error",
        "settings-custom-theme-validation-error",
        "models-hf-repo-id-error",
        "models-ms-repo-id-error",
    )
    for banner_id in expected_banner_ids:
        assert parser.id_counts[banner_id] == 1, (
            f"dashboard.html must render unique banner #{banner_id}, "
            f"found {parser.id_counts[banner_id]}"
        )

    # Model Settings: 1 switch + 12 validated numeric inputs linked to 3 alert banners.
    model_settings_controls = {
        "ms-field-a8-prefill": ("a8_prefill_enabled", "ms-error-a8-prefill"),
        "ms-field-a8-prefill-min-tokens": (
            "a8_prefill_min_tokens",
            "ms-error-a8-prefill",
        ),
        "ms-field-gpu-power-limit-w": (
            "gpu_power_limit_w",
            "ms-error-gpu-power-limit",
        ),
        "ms-field-qwen35-ane-seq-len": (
            "qwen35_ane_prefill_sequence_length",
            "ms-error-qwen35-ane",
        ),
        "ms-field-qwen35-ane-tail-padding": (
            "qwen35_ane_prefill_tail_padding_min_tokens",
            "ms-error-qwen35-ane",
        ),
        "ms-field-qwen35-ane-fraction": (
            "qwen35_ane_prefill_fraction",
            "ms-error-qwen35-ane",
        ),
        "ms-field-qwen35-ane-max-layers": (
            "qwen35_ane_prefill_max_layers",
            "ms-error-qwen35-ane",
        ),
        "ms-field-qwen35-ane-cpu-fraction": (
            "qwen35_ane_prefill_cpu_fraction",
            "ms-error-qwen35-ane",
        ),
        "ms-field-qwen35-ane-cpu-down-fraction": (
            "qwen35_ane_prefill_cpu_down_fraction",
            "ms-error-qwen35-ane",
        ),
        "ms-field-qwen35-ane-cpu-gdn-fraction": (
            "qwen35_ane_prefill_cpu_gdn_fraction",
            "ms-error-qwen35-ane",
        ),
        "ms-field-qwen35-ane-cpu-threads": (
            "qwen35_ane_prefill_cpu_threads",
            "ms-error-qwen35-ane",
        ),
        "ms-field-qwen35-ane-gdn-fraction": (
            "qwen35_ane_prefill_gdn_fraction",
            "ms-error-qwen35-ane",
        ),
        "ms-field-qwen35-ane-gdn-max-layers": (
            "qwen35_ane_prefill_gdn_max_layers",
            "ms-error-qwen35-ane",
        ),
    }
    for ctrl_id, (field_name, banner_id) in model_settings_controls.items():
        assert ctrl_id in parser.by_id, f"missing #{ctrl_id}"
        attrs = parser.by_id[ctrl_id][1]
        assert (
            attrs[":aria-invalid"]
            == f"modelSettingsValidation.field === '{field_name}' ? 'true' : 'false'"
        )
        assert (
            attrs[":aria-describedby"]
            == f"modelSettingsValidation.field === '{field_name}' ? '{banner_id}' : null"
        )

    # Cluster Setup: 4 rendered peer IP inputs and 3 pairing code inputs.
    manual_inputs = [
        attrs
        for tag, attrs, _ in parser.elements
        if tag == "input" and attrs.get("x-model") == "manualAddr"
    ]
    assert len(manual_inputs) == 4
    assert {attrs[":aria-describedby"] for attrs in manual_inputs} == {
        "manualError ? 'cluster-manual-error-empty' : null",
        "manualError ? 'cluster-manual-error-discovering' : null",
        "manualError ? 'cluster-plan-manual-error' : null",
        "manualError ? 'cluster-membership-manual-error' : null",
    }
    for attrs in manual_inputs:
        assert attrs[":aria-invalid"] == "manualError ? 'true' : 'false'"

    pairing_inputs = [
        attrs
        for tag, attrs, _ in parser.elements
        if tag == "input" and attrs.get("x-model") == "pairing.code"
    ]
    assert len(pairing_inputs) == 3
    assert {attrs[":aria-describedby"] for attrs in pairing_inputs} == {
        "pairing.error ? ('cluster-pending-pair-error-' + deviceRowKey(device)) : null",
        "pairing.error ? 'cluster-target-pair-error' : null",
        "pairing.error ? 'cluster-membership-pair-error' : null",
    }
    for attrs in pairing_inputs:
        assert attrs[":aria-invalid"] == "pairing.error ? 'true' : 'false'"

    dynamic_pairing_banners = [
        (attrs, ancestors)
        for tag, attrs, ancestors in parser.elements
        if tag == "div"
        and attrs.get(":id") == "'cluster-pending-pair-error-' + deviceRowKey(device)"
    ]
    assert len(dynamic_pairing_banners) == 1
    assert any(
        anc.get("role") == "alert" and anc.get("aria-live") == "assertive"
        for anc in dynamic_pairing_banners[0][1]
    )

    target_pairing_banners = [
        ancestors
        for tag, attrs, ancestors in parser.elements
        if tag == "div" and attrs.get("id") == "cluster-target-pair-error"
    ]
    assert len(target_pairing_banners) == 1
    assert any(
        anc.get("role") == "alert" and anc.get("aria-live") == "assertive"
        for anc in target_pairing_banners[0]
    )

    # Global Settings: sub-key name + credential_input, Splash path, and theme hex inputs.
    sub_key_names = [
        attrs
        for tag, attrs, _ in parser.elements
        if tag == "input" and attrs.get("x-model") == "newSubKeyName"
    ]
    assert len(sub_key_names) == 1
    assert sub_key_names[0][":aria-invalid"] == "subKeyError ? 'true' : 'false'"
    assert (
        sub_key_names[0][":aria-describedby"]
        == "subKeyError ? 'settings-sub-key-error' : null"
    )

    assert "settings-new-sub-key-value" in parser.by_id
    sub_key_val = parser.by_id["settings-new-sub-key-value"][1]
    assert sub_key_val["autocomplete"] == "off"
    assert sub_key_val[":aria-invalid"] == "subKeyError ? 'true' : 'false'"
    assert (
        sub_key_val[":aria-describedby"]
        == "subKeyError ? 'settings-sub-key-error' : null"
    )

    splash_inputs = [
        attrs
        for tag, attrs, _ in parser.elements
        if tag == "input" and attrs.get("x-model") == "splashPath.draft"
    ]
    assert len(splash_inputs) == 1
    assert splash_inputs[0][":aria-invalid"] == "splashPath.error ? 'true' : 'false'"
    assert (
        splash_inputs[0][":aria-describedby"]
        == "splashPath.error ? 'settings-splash-path-error' : null"
    )

    theme_hex_inputs = [
        attrs
        for tag, attrs, _ in parser.elements
        if tag == "input" and attrs.get("x-model") == "customThemeDraft[mode][token]"
    ]
    assert len(theme_hex_inputs) == 1
    assert (
        theme_hex_inputs[0][":aria-invalid"]
        == "themeTokenFlagged(mode, token) ? 'true' : 'false'"
    )
    assert (
        theme_hex_inputs[0][":aria-describedby"]
        == "themeTokenFlagged(mode, token) ? 'settings-custom-theme-validation-error' : null"
    )

    # Model Downloads: HuggingFace and ModelScope repo ID and token inputs.
    for repo_id, token_id, error_expr, banner_id in (
        (
            "models-hf-repo-id",
            "models-hf-token",
            "hfError",
            "models-hf-repo-id-error",
        ),
        (
            "models-ms-repo-id",
            "models-ms-token",
            "msError",
            "models-ms-repo-id-error",
        ),
    ):
        repo_attrs = parser.by_id[repo_id][1]
        assert repo_attrs[":aria-invalid"] == f"{error_expr} ? 'true' : 'false'"
        assert repo_attrs[":aria-describedby"] == f"{error_expr} ? '{banner_id}' : null"
        token_attrs = parser.by_id[token_id][1]
        assert token_attrs["autocomplete"] == "off"
        assert token_attrs[":aria-invalid"] == f"{error_expr} ? 'true' : 'false'"
        assert (
            token_attrs[":aria-describedby"] == f"{error_expr} ? '{banner_id}' : null"
        )


def test_shared_target_size_css_and_macro_contracts():
    log_action = re.search(r"\.log-action\s*\{([^}]*)\}", DASHBOARD, re.DOTALL)
    assert log_action is not None
    assert "min-width: 24px;" in log_action.group(1)
    assert "min-height: 24px;" in log_action.group(1)

    feedback_js = (ROOT / "omlx_web/static/js/feedback.js").read_text(encoding="utf-8")
    assert "min-w-6 min-h-6" in feedback_js

    for macro_name in ("section_copy", "icon_button", "sort_th", "sort_button"):
        macro = re.search(
            rf"\{{%-?\s*macro\s+{macro_name}\(.*?\)\s*-?%\}}(.*?)\{{%-?\s*endmacro\s*-?%\}}",
            UI_MACROS,
            re.DOTALL,
        )
        assert macro is not None, f"ui.{macro_name} macro missing"
        body = macro.group(1)
        assert "min-w-6" in body, f"ui.{macro_name} must enforce min-w-6"
        assert "min-h-6" in body, f"ui.{macro_name} must enforce min-h-6"


def test_modals_and_narrow_viewport_reflow_contracts():
    assert ".max-w-\\[800px\\]{max-width:800px}" in TAILWIND

    models_html = (ROOT / "omlx_web/templates/dashboard/_models.html").read_text(
        encoding="utf-8"
    )
    assert "w-full max-w-[800px]" in models_html
    assert not re.search(r'style="[^"]*\bwidth:\s*800px', models_html)

    # Ban hardcoded wide pixel widths (>320px) on inline styles inside modal dialogs.
    fixed_modal_widths = []
    for page in PAGES:
        if page.suffix != ".html":
            continue
        source = page.read_text(encoding="utf-8")
        for modal_match in re.finditer(
            r"\{%\s*call\s+ui\.modal_dialog\(.*?\{%\s*endcall\s*%\}",
            source,
            re.DOTALL,
        ):
            for width_match in re.finditer(
                r'style="[^"]*(?<!min-)(?<!max-)\bwidth:\s*(\d+)px',
                modal_match.group(0),
            ):
                if int(width_match.group(1)) > 320:
                    fixed_modal_widths.append(
                        f"{page.relative_to(ROOT)}: width: {width_match.group(1)}px"
                    )
    assert (
        not fixed_modal_widths
    ), "modal dialogs must not hardcode fixed pixel widths > 320px:\n" + "\n".join(
        fixed_modal_widths
    )

    serving_stats = (
        ROOT / "omlx_web/templates/dashboard/blocks/_serving_stats.html"
    ).read_text(encoding="utf-8")
    select_tag = re.search(
        r'<select\b[^>]*x-model="selectedStatsModel"[^>]*>', serving_stats, re.DOTALL
    )
    assert select_tag is not None
    for cls in ("w-full", "sm:w-auto", "max-w-full", "min-w-0"):
        assert cls in select_tag.group(0), f"serving stats select missing {cls}"

    toolbar = re.search(r'<div\b[^>]*class="[^"]*composer-toolbar[^"]*"[^>]*>', CHAT)
    assert toolbar is not None
    assert "flex-wrap" in toolbar.group(0)

    right_sidebar = re.search(r"\.right-sidebar-width\s*\{([^}]*)\}", CHAT, re.DOTALL)
    assert right_sidebar is not None
    assert "width: min(320px, 100vw);" in right_sidebar.group(1)
    assert "min-width: 0;" in right_sidebar.group(1)

    inline_edit = re.search(r"\.inline-edit-textarea\s*\{([^}]*)\}", CHAT, re.DOTALL)
    assert inline_edit is not None
    assert "min-width: 0;" in inline_edit.group(1)
    assert "max-width: 100%;" in inline_edit.group(1)


def test_segmented_macros_fail_fast_without_accessible_group_name():
    env = Environment(
        loader=FileSystemLoader(str(ROOT / "omlx_web/templates")),
        undefined=StrictUndefined,
    )
    with pytest.raises(UndefinedError, match="missing_aria_label_on_segmented"):
        env.from_string(
            '{% import "components/ui.html" as ui %}'
            "{{ ui.segmented([('a', 'A')], 'tab', \"tab = '{value}'\") }}"
        ).render()

    with pytest.raises(UndefinedError, match="missing_aria_label_on_segmented_group"):
        env.from_string(
            '{% import "components/ui.html" as ui %}'
            '{% call ui.segmented_group() %}<button type="button" class="segmented__item">A</button>{% endcall %}'
        ).render()

    rendered = env.from_string(
        '{% import "components/ui.html" as ui %}'
        "{{ ui.segmented([('a', 'A')], 'tab', \"tab = '{value}'\", aria_labelledby='lbl', size='sm', extra_cls='w-fit', disabled_expr='busy') }}"
    ).render()
    assert 'class="segmented segmented--sm w-fit"' in rendered
    assert 'role="group"' in rendered
    assert 'aria-labelledby="lbl"' in rendered
    assert ':disabled="busy"' in rendered
    assert ":aria-pressed=\"tab === 'a' ? 'true' : 'false'\"" in rendered


def test_dashboard_templates_have_no_hand_rolled_segmented_containers():
    hand_rolled = []
    for page in sorted((ROOT / "omlx_web/templates/dashboard").rglob("*.html")):
        source = page.read_text(encoding="utf-8")
        for line_no, line in enumerate(source.splitlines(), start=1):
            if re.search(r'<div\b[^>]*class="[^"]*\bsegmented\b', line):
                hand_rolled.append(
                    f"{page.relative_to(ROOT)}:{line_no}: {line.strip()}"
                )
    assert not hand_rolled, (
        "use ui.segmented or ui.segmented_group instead of hand-rolled .segmented divs:\n"
        + "\n".join(hand_rolled)
    )


class _CustomControlAriaParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids: set[str] = set()
        self.segmented_groups: list[dict] = []
        self.composer_switches: list[dict] = []
        self.buttons: list[dict] = []
        self.groups: list[dict] = []
        self._stack: list[tuple[str, dict[str, str], dict | None]] = []

    def handle_starttag(self, tag, attrs):
        attr_map = {k: (v or "") for k, v in attrs}
        line = self.getpos()[0]
        elem_id = attr_map.get("id", "").strip()
        if elem_id:
            self.ids.add(elem_id)

        classes = set(attr_map.get("class", "").split())
        group_record = None
        if "segmented" in classes:
            group_record = {"line": line, "tag": tag, "attrs": attr_map, "items": []}
            self.segmented_groups.append(group_record)
        if attr_map.get("role") == "group":
            self.groups.append(
                {"line": line, "tag": tag, "attrs": attr_map, "classes": classes}
            )

        if tag == "button":
            btn = {"line": line, "attrs": attr_map, "classes": classes}
            self.buttons.append(btn)
            if "segmented__item" in classes:
                for _, _, ancestor_group in reversed(self._stack):
                    if ancestor_group is not None:
                        ancestor_group["items"].append(btn)
                        break

        if "composer-switch" in classes:
            parent_btn = None
            for p_tag, p_attrs, _ in reversed(self._stack):
                if p_tag == "button":
                    parent_btn = p_attrs
                    break
            self.composer_switches.append(
                {"line": line, "attrs": attr_map, "parent_button": parent_btn}
            )

        self._stack.append((tag, attr_map, group_record))

    def handle_endtag(self, tag):
        for idx in range(len(self._stack) - 1, -1, -1):
            if self._stack[idx][0] == tag:
                del self._stack[idx:]
                break


@pytest.mark.parametrize("template_name", ["dashboard.html", "chat.html"])
def test_rendered_segmented_and_custom_controls_expose_aria_semantics(
    template_name: str,
):
    parser = _CustomControlAriaParser()
    parser.feed(_render_template(template_name))

    def _has_group_name(attrs: dict[str, str]) -> bool:
        if (
            attrs.get("aria-label", "").strip()
            or attrs.get(":aria-label", "").strip()
            or attrs.get("x-bind:aria-label", "").strip()
        ):
            return True
        labelledby = attrs.get("aria-labelledby", "").split()
        return bool(labelledby) and all(ref in parser.ids for ref in labelledby)

    for seg in parser.segmented_groups:
        attrs = seg["attrs"]
        assert (
            attrs.get("role") == "group"
        ), f"{template_name}:{seg['line']} .segmented missing role='group'"
        assert _has_group_name(
            attrs
        ), f"{template_name}:{seg['line']} .segmented missing valid aria-label/aria-labelledby"
        assert seg["items"], f"{template_name}:{seg['line']} .segmented has no items"
        for btn in seg["items"]:
            b_attrs = btn["attrs"]
            assert (
                b_attrs.get("type") == "button"
            ), f"{template_name}:{btn['line']} .segmented__item missing type='button'"
            assert (
                ":aria-pressed" in b_attrs or "aria-pressed" in b_attrs
            ), f"{template_name}:{btn['line']} .segmented__item missing aria-pressed"

    if template_name == "dashboard.html":
        assert len(parser.segmented_groups) >= 20
        # Recommendations unlock disclosure exposes :aria-expanded
        unlock_btns = [
            b
            for b in parser.buttons
            if "recUnlockOpen()" in b["attrs"].get("@click", "")
        ]
        assert unlock_btns, "recommendations unlock button not found"
        for b in unlock_btns:
            assert ":aria-expanded" in b["attrs"]
            controls = b["attrs"].get("aria-controls", "")
            assert controls and controls in parser.ids

        # Navbar desktop theme menu items expose role="menuitemradio" + :aria-checked;
        # mobile theme buttons expose :aria-pressed.
        theme_btns = [
            b for b in parser.buttons if "setTheme(" in b["attrs"].get("@click", "")
        ]
        assert len(theme_btns) >= 6
        for b in theme_btns:
            assert b["attrs"].get("type") == "button"
            if b["attrs"].get("role") == "menuitemradio":
                assert ":aria-checked" in b["attrs"]
                assert ":aria-pressed" not in b["attrs"]
            else:
                assert ":aria-pressed" in b["attrs"]

        # Navbar mobile nav buttons expose :aria-current
        mobile_nav_btns = [
            b
            for b in parser.buttons
            if "setMainTab(" in b["attrs"].get("@click", "")
            and "mobileMenuOpen = false" in b["attrs"].get("@click", "")
        ]
        assert len(mobile_nav_btns) >= 6
        for b in mobile_nav_btns:
            assert b["attrs"].get("type") == "button"
            assert ":aria-current" in b["attrs"]

    if template_name == "chat.html":
        assert len(parser.composer_switches) >= 2
        for sw in parser.composer_switches:
            assert sw["attrs"].get("aria-hidden") == "true"
            parent = sw["parent_button"]
            assert (
                parent is not None
            ), f"chat.html:{sw['line']} .composer-switch not inside <button>"
            assert parent.get("type") == "button"
            assert parent.get("role") in ("switch", "menuitemcheckbox")
            assert ":aria-checked" in parent

        # Response variants expose :aria-pressed inside a labeled group
        variant_groups = [g for g in parser.groups if "response-tabs" in g["classes"]]
        assert variant_groups and all(
            _has_group_name(g["attrs"]) for g in variant_groups
        )
        variant_btns = [b for b in parser.buttons if "response-tab" in b["classes"]]
        assert variant_btns and all(":aria-pressed" in b["attrs"] for b in variant_btns)

        # Right sidebar tabs expose :aria-pressed
        sidebar_tab_btns = [
            b
            for b in parser.buttons
            if b["attrs"].get("@click", "")
            in ("rightSidebarTab = 'profile'", "rightSidebarTab = 'chat'")
        ]
        assert len(sidebar_tab_btns) == 2
        for b in sidebar_tab_btns:
            assert b["attrs"].get("type") == "button"
            assert ":aria-pressed" in b["attrs"]

        # Timeline & error details disclosures expose :aria-expanded
        disclosure_selectors = (
            lambda b: "msg._perfVisible = !msg._perfVisible"
            in b["attrs"].get("@click", ""),
            lambda b: "toggleCurrentStreamTimeline()" in b["attrs"].get("@click", ""),
            lambda b: "data-chat-error-details-toggle" in b["attrs"],
        )
        for matcher in disclosure_selectors:
            matched = [b for b in parser.buttons if matcher(b)]
            assert matched, "expected chat disclosure button not found"
            for b in matched:
                assert b["attrs"].get("type") == "button"
                assert ":aria-expanded" in b["attrs"]


def test_dark_neutral_channels_centralized_in_theme_css():
    for channel in (
        "--text-scale-300",
        "--text-scale-400",
        "--text-scale-500",
        "--text-scale-600",
        "--text-scale-700",
        "--text-scale-800",
        "--text-scale-900",
        "--surface-scale-white",
        "--surface-scale-50",
        "--surface-scale-100",
        "--surface-scale-200",
        "--border-scale-100",
        "--border-scale-200",
        "--border-scale-300",
    ):
        assert f"{channel}:" not in DASHBOARD
        _css_palette_channel(THEME, r'\[data-theme="dark"\]', channel)

    dark_bg = _css_color(THEME, r'\[data-theme="dark"\]', "--bg-primary")
    dark_text_500 = _css_palette_channel(
        THEME, r'\[data-theme="dark"\]', "--text-scale-500"
    )
    assert _contrast_ratio(dark_text_500, dark_bg) >= 4.5


def test_control_border_and_switch_tokens_meet_non_text_contrast():
    surfaces = ("--bg-primary", "--bg-secondary", "--bg-tertiary")
    for selector in (r":root", r'\[data-theme="dark"\]'):
        border_ctrl = _css_color(THEME, selector, "--border-control")
        for surface in surfaces:
            bg = _css_color(THEME, selector, surface)
            assert _contrast_ratio(border_ctrl, bg) >= 3.0

    light_bg = _css_color(THEME, r":root", "--bg-primary")
    light_off_track = _css_color(THEME, r":root", "--switch-off-track")
    light_knob_off = _css_color(THEME, r":root", "--switch-knob-off")
    light_knob_on = _css_color(THEME, r":root", "--switch-knob-on")
    light_switch_on = _css_color(THEME, r":root", "--switch-on")
    light_accent = _css_color(THEME, r":root", "--timeline-accent")
    assert _contrast_ratio(light_off_track, light_bg) >= 3.0
    assert _contrast_ratio(light_knob_off, light_off_track) >= 3.0
    assert _contrast_ratio(light_knob_on, light_switch_on) >= 3.0
    assert _contrast_ratio(light_knob_on, light_accent) >= 3.0

    dark_bg = _css_color(THEME, r'\[data-theme="dark"\]', "--bg-primary")
    dark_off_track = _css_color(THEME, r'\[data-theme="dark"\]', "--switch-off-track")
    dark_border_ctrl = _css_color(THEME, r'\[data-theme="dark"\]', "--border-control")
    dark_knob_off = _css_color(THEME, r'\[data-theme="dark"\]', "--switch-knob-off")
    dark_knob_on = _css_color(THEME, r'\[data-theme="dark"\]', "--switch-knob-on")
    dark_switch_on = _css_color(THEME, r'\[data-theme="dark"\]', "--switch-on")
    dark_accent = _css_color(THEME, r'\[data-theme="dark"\]', "--timeline-accent")
    assert _contrast_ratio(dark_border_ctrl, dark_bg) >= 3.0
    assert _contrast_ratio(dark_border_ctrl, dark_off_track) >= 3.0
    assert _contrast_ratio(dark_knob_off, dark_off_track) >= 3.0
    assert _contrast_ratio(dark_knob_on, dark_switch_on) >= 3.0
    assert _contrast_ratio(dark_knob_on, dark_accent) >= 3.0

    assert "border-color: var(--border-control);" in THEME
    assert "border-color: var(--border-control);" not in DASHBOARD
    assert 'button[role="switch"].switch-off' in THEME
    assert 'button[role="switch"].switch-off' not in DASHBOARD
    assert (
        re.search(
            r'\[data-theme="dark"\]\s+input\[type="range"\]\s*\{[^}]*background-color:\s*var\(--border-control\)\s*!important;',
            THEME,
            re.DOTALL,
        )
        is not None
    )
    assert 'input[type="range"]::-webkit-slider-thumb' in THEME
    assert 'input[type="range"]::-moz-range-thumb' in THEME
    assert 'input[type="range"]' not in DASHBOARD

    assert (
        re.search(
            r'\[data-theme="dark"\]\s+input(?:\[type="checkbox"\])?\s*\{[^}]*border-color:\s*var\(--border-faint\)',
            LOGIN,
            re.DOTALL,
        )
        is None
    )

    assert "border: 1px solid var(--border-control);" in CHAT
    assert "background: var(--switch-off-track);" in CHAT
    assert "background: var(--switch-knob-on);" in CHAT
    composer_switch = re.search(r"\.composer-switch\s*\{([^}]*)\}", CHAT, re.DOTALL)
    assert composer_switch is not None
    assert "var(--switch-off-track)" in composer_switch.group(1)
    assert "var(--switch-off-border)" in composer_switch.group(1)
    reasoning_slider = re.search(r"\.reasoning-slider\s*\{([^}]*)\}", CHAT, re.DOTALL)
    assert reasoning_slider is not None
    assert "var(--border-control)" in reasoning_slider.group(1)
    reasoning_auto_fill = re.search(
        r"\.reasoning-slider\.is-auto\s+\.reasoning-slider-fill\s*\{([^}]*)\}",
        CHAT,
        re.DOTALL,
    )
    assert reasoning_auto_fill is not None
    assert "var(--border-control)" in reasoning_auto_fill.group(1)

    assert "switch-off" in UI_MACROS
    models = _render_template("dashboard/_models.html")
    assert models.count("switch-off") >= 5

    forced_colors_idx = THEME.find("@media (forced-colors: active)")
    assert forced_colors_idx != -1
    forced_colors_block = THEME[forced_colors_idx:]
    for expected in (
        ":focus-visible",
        "ButtonText",
        "Highlight",
        "HighlightText",
        "Canvas",
        'button[role="switch"]',
        "::-webkit-slider-thumb",
        "::-moz-range-thumb",
    ):
        assert expected in forced_colors_block


def test_amber_and_red_status_fallbacks_meet_aa_contrast():
    light_amber = _status_fallback_color(r"\.text-amber-500")
    amber_50 = _palette_hex("amber-50")
    assert _contrast_ratio(light_amber, amber_50) >= 4.5

    dark_amber = _status_fallback_color(r'\[data-theme="dark"\] \.text-amber-500')
    dark_bg = _css_color(THEME, r'\[data-theme="dark"\]', "--bg-primary")
    assert _contrast_ratio(dark_amber, dark_bg) >= 4.5

    light_red = _status_fallback_color(r"\.text-red-400")
    light_bg = _css_color(THEME, r":root", "--bg-primary")
    assert _contrast_ratio(light_red, light_bg) >= 4.5

    dark_red = _status_fallback_color(r'\[data-theme="dark"\] \.text-red-400')
    assert _contrast_ratio(dark_red, dark_bg) >= 4.5


def test_remediated_templates_do_not_dim_text_with_opacity():
    bench_acc = (ROOT / "omlx_web/templates/dashboard/_bench_accuracy.html").read_text(
        encoding="utf-8"
    )
    cluster = (ROOT / "omlx_web/templates/dashboard/_cluster.html").read_text(
        encoding="utf-8"
    )
    assert "opacity-70" not in bench_acc
    assert "opacity-60" not in cluster
    assert "opacity:0.5;" not in CHAT


class _NestedInteractiveParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.interactive_stack: list[tuple[int, str]] = []
        self.nested: list[str] = []
        self.log_rows: list[dict[str, str]] = []
        self.log_triggers: list[dict[str, str]] = []
        self.log_actions: list[dict[str, str]] = []

    def handle_starttag(self, tag, attrs):
        attr_map = {k: (v or "") for k, v in attrs}
        classes = set(attr_map.get("class", "").split())
        if "log-row" in classes:
            self.log_rows.append(attr_map)
        if "log-row__trigger" in classes:
            self.log_triggers.append(attr_map)
        if "log-action" in classes:
            self.log_actions.append(attr_map)
        is_interactive = tag in INTERACTIVE_TAGS or attr_map.get("role") == "button"
        if is_interactive:
            if self.interactive_stack:
                parent_line, parent_tag = self.interactive_stack[-1]
                self.nested.append(
                    f"line {self.getpos()[0]}: <{tag}> nested inside <{parent_tag}> from line {parent_line}"
                )
            if tag != "input":
                self.interactive_stack.append((self.getpos()[0], tag))

    def handle_endtag(self, tag):
        if self.interactive_stack and self.interactive_stack[-1][1] == tag:
            self.interactive_stack.pop()


def test_log_rows_separate_disclosure_button_from_action_controls():
    logs_html = _render_template("dashboard/_logs.html")
    parser = _NestedInteractiveParser()
    parser.feed(logs_html)

    assert (
        not parser.nested
    ), "nested interactive controls in _logs.html:\n" + "\n".join(parser.nested)
    assert len(parser.log_rows) == 1
    assert parser.log_rows[0].get("role") != "button"
    assert "tabindex" not in parser.log_rows[0]
    assert len(parser.log_triggers) == 1
    trigger = parser.log_triggers[0]
    assert trigger.get("type") == "button"
    assert ":aria-expanded" in trigger
    assert trigger.get("@click") == "selectLogRow(row, $event.currentTarget)"
    assert trigger.get("aria-controls") == "logs-detail-panel"
    assert len(parser.log_actions) == 1
    assert parser.log_actions[0].get("type") == "button"

    log_row_rule = re.search(r"\.log-row\s*\{([^}]*)\}", DASHBOARD, re.DOTALL)
    assert log_row_rule is not None
    assert "height: 30px;" in log_row_rule.group(1)
    assert ".log-row__trigger {" in DASHBOARD
    assert (
        ".log-grid { grid-template-columns: 10.75rem 5.5rem minmax(0, 1fr); }"
        in DASHBOARD
    )


def test_shared_fieldset_and_checkbox_chip_macros_adopted():
    settings = (ROOT / "omlx_web/templates/dashboard/_settings.html").read_text(
        encoding="utf-8"
    )
    bench = (ROOT / "omlx_web/templates/dashboard/_bench.html").read_text(
        encoding="utf-8"
    )
    bench_acc = (ROOT / "omlx_web/templates/dashboard/_bench_accuracy.html").read_text(
        encoding="utf-8"
    )

    assert "macro fieldset_group(" in UI_MACROS
    assert "<fieldset" in UI_MACROS and "<legend" in UI_MACROS
    assert "macro checkbox_chip(" in UI_MACROS
    assert 'class="checkbox-chip' in UI_MACROS
    assert 'type="checkbox" class="sr-only"' in UI_MACROS

    assert "ui.fieldset_group(" in settings
    assert "settings.integrations.websearch.ddgs_backends" in settings
    assert "ui.checkbox_chip(" in settings
    assert "ui.fieldset_group('bench.config.single_request'" in bench
    assert "ui.fieldset_group('bench.config.batch_tests'" in bench
    assert "ui.fieldset_group('acc_bench.config.batch_size'" in bench_acc

    assert ".checkbox-chip:has(input:focus-visible)" in DASHBOARD
    assert ".checkbox-chip:focus-within" in DASHBOARD
    assert "var(--focus-ring-color)" in DASHBOARD

    rendered = _render_template("dashboard.html")
    assert rendered.count("<fieldset") >= 4
    assert rendered.count("<legend") >= 4


def test_custom_theme_controls_and_default_model_radios_expose_unique_names_and_roles():
    settings = (ROOT / "omlx_web/templates/dashboard/_settings.html").read_text(
        encoding="utf-8"
    )

    reset_btn = re.search(
        r'<button[^>]*@click="resetThemeToken\(mode, token\)"[^>]*>',
        settings,
        re.DOTALL,
    )
    assert reset_btn is not None
    assert "settings.theme.token." in reset_btn.group(0)
    assert "settings.theme.light" in reset_btn.group(0)
    assert "settings.theme.dark" in reset_btn.group(0)

    color_input = re.search(
        r'<input type="color"[^>]*customThemeDraft\[mode\]\[token\][^>]*>',
        settings,
        re.DOTALL,
    )
    assert color_input is not None
    assert "settings.theme.token." in color_input.group(0)
    assert "settings.theme.light" in color_input.group(0)
    assert "settings.theme.dark" in color_input.group(0)

    models = _render_template("dashboard/_models.html")
    default_btns = re.findall(
        r"<button[^>]*updateModelSetting\(model\.name, 'is_default', true\)[^>]*>",
        models,
        re.DOTALL,
    )
    assert len(default_btns) == 2
    for default_btn in default_btns:
        assert 'role="radio"' not in default_btn
        assert 'role="switch"' in default_btn
        assert ":aria-checked=\"model.is_default ? 'true' : 'false'\"" in default_btn
        assert "model.name" in default_btn


class _OrphanedLabelParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.label_stack: list[tuple[int, bool, bool]] = []
        self.orphaned: list[int] = []

    def handle_starttag(self, tag, attrs):
        attr_map = {k: (v or "") for k, v in attrs}
        if tag == "label":
            has_for = bool(
                attr_map.get("for", "").strip() or attr_map.get(":for", "").strip()
            )
            self.label_stack.append((self.getpos()[0], has_for, False))
        elif tag in ("input", "select", "textarea") and self.label_stack:
            line, has_for, _ = self.label_stack[-1]
            self.label_stack[-1] = (line, has_for, True)

    def handle_endtag(self, tag):
        if tag == "label" and self.label_stack:
            line, has_for, has_control = self.label_stack.pop()
            if not has_for and not has_control:
                self.orphaned.append(line)


def test_no_orphaned_labels_in_remediated_templates():
    for rel_path in (
        "omlx_web/templates/dashboard/blocks/_api_endpoints.html",
        "omlx_web/templates/dashboard/blocks/_engine_versions.html",
    ):
        parser = _OrphanedLabelParser()
        parser.feed((ROOT / rel_path).read_text(encoding="utf-8"))
        assert (
            not parser.orphaned
        ), f"{rel_path} has orphaned <label> at lines {parser.orphaned}"

    parser = _OrphanedLabelParser()
    parser.feed(CHAT)
    assert (
        not parser.orphaned
    ), f"chat.html has orphaned <label> at lines {parser.orphaned}"


def test_scrollable_region_macro_enforces_accessible_name_and_supports_role_override():
    env = Environment(
        loader=FileSystemLoader(str(ROOT / "omlx_web/templates")),
        undefined=StrictUndefined,
    )
    with pytest.raises(UndefinedError, match="missing_aria_label_on_scrollable_region"):
        env.from_string(
            '{% import "components/ui.html" as ui %}'
            "{% call ui.scrollable_region() %}<p>Body</p>{% endcall %}"
        ).render()

    rendered_region = env.from_string(
        '{% import "components/ui.html" as ui %}'
        "{% call ui.scrollable_region(aria_label='Heatmap', cls='overflow-auto', style='max-height: 300px') %}"
        "<span>Inner</span>{% endcall %}"
    ).render()
    assert 'tabindex="0"' in rendered_region
    assert 'role="region"' in rendered_region
    assert 'aria-label="Heatmap"' in rendered_region
    assert 'class="overflow-auto"' in rendered_region
    assert 'style="max-height: 300px"' in rendered_region
    assert "<span>Inner</span>" in rendered_region

    rendered_log = env.from_string(
        '{% import "components/ui.html" as ui %}'
        "{% call ui.scrollable_region(aria_labelledby='log-title', role='log', id_attr='chat-log') %}"
        "{% endcall %}"
    ).render()
    assert 'id="chat-log"' in rendered_log
    assert 'tabindex="0"' in rendered_log
    assert 'role="log"' in rendered_log
    assert 'aria-labelledby="log-title"' in rendered_log


def test_chat_and_usage_scrollable_regions_and_heatmap_a11y_contracts():
    usage_html = (ROOT / "omlx_web/templates/dashboard/_usage.html").read_text(
        encoding="utf-8"
    )
    usage_js = (ROOT / "omlx_web/static/js/usage.js").read_text(encoding="utf-8")
    common_js = (ROOT / "omlx_web/static/js/common.js").read_text(encoding="utf-8")

    # Shared JS helper exported on window.omlxCommon
    assert "function makeScrollableRegion(" in common_js
    assert "makeScrollableRegion," in common_js

    # Chat: all 5 scrollable containers expose tabindex="0", semantic role, and localized labels
    assert re.search(
        r'id="messagesContainer"[^>]*tabindex="0"[^>]*role="log"[^>]*aria-label="\{\{\s*t\(\'chat\.messages_log_label\'\)\s*\}\}"',
        CHAT,
        re.DOTALL,
    )
    assert re.search(
        r'class="thinking-content markdown-content thinking-markdown"[^>]*tabindex="0"[^>]*role="region"[^>]*aria-label="\{\{\s*t\(\'chat\.thinking_region_label\'\)\s*\}\}"',
        CHAT,
        re.DOTALL,
    )
    assert (
        'id="thinking-content-${id}" tabindex="0" role="region" aria-label="${this.escapeHtml(window.t(\'chat.thinking_region_label\'))}"'
        in CHAT
    )
    assert (
        'id="thinking-content-${streamThinkId}" tabindex="0" role="region" aria-label="${this.escapeHtml(window.t(\'chat.thinking_region_label\'))}"'
        in CHAT
    )
    assert re.search(
        r'class="chat-error-card-details"[^>]*tabindex="0"[^>]*role="region"[^>]*aria-label="\{\{\s*t\(\'chat\.error_card\.details_region_label\'\)\s*\}\}"',
        CHAT,
        re.DOTALL,
    )
    assert "window.omlxCommon?.makeScrollableRegion(pre," in CHAT
    assert "this.wrapMarkdownTables(chunkEl);" in CHAT
    assert "this.wrapMarkdownTables(container);" in CHAT

    # Native Markdown table semantics preserved (no display: block on table)
    table_rule = re.search(r"\.markdown-content table\s*\{([^}]*)\}", CHAT, re.DOTALL)
    assert table_rule is not None
    assert "display: block" not in table_rule.group(1)
    assert "overflow-x: auto" not in table_rule.group(1)
    wrapper_rule = re.search(r"\.markdown-table-scroll\s*\{([^}]*)\}", CHAT, re.DOTALL)
    assert wrapper_rule is not None
    assert "overflow-x: auto;" in wrapper_rule.group(1)

    # Usage heatmap: shared scrollable_region macro, scale legend, non-color tiers, roving tabindex, Escape dismissal
    assert "ui.scrollable_region(aria_label=t('usage.heatmap')" in usage_html
    assert 'class="heat-legend"' in usage_html
    assert 'id="usage-heatmap-readout"' in usage_html
    assert 'role="grid"' in usage_html
    assert 'role="gridcell"' in usage_html
    assert (
        ':tabindex="(rowIdx === activeRow && hour === activeCol) ? 0 : -1"'
        in usage_html
    )
    assert ':tabindex="activeTrendHour === hour ? 0 : -1"' in usage_html
    assert '@keydown="handleGridKeydown($event, rowIdx, hour)"' in usage_html
    assert '@keydown="handleTrendKeydown($event, hour)"' in usage_html
    assert "intensityTier(tokens)" in usage_js
    assert "event.key === 'Escape'" in usage_js

    for tier in range(5):
        assert f".heat-cell--tier-{tier}" in DASHBOARD
    assert '[data-theme="dark"] .heat-swatch' in DASHBOARD

    rendered_dashboard = _render_template("dashboard.html")
    assert (
        'role="region" aria-label="Token Usage by Day and Hour"' in rendered_dashboard
    )
    assert 'aria-label="Token usage intensity scale"' in rendered_dashboard

    en_data = json.loads((ROOT / "omlx_web/i18n/en.json").read_text(encoding="utf-8"))
    for key in (
        "chat.thinking_region_label",
        "chat.error_card.details_region_label",
        "chat.code_block_region_label",
        "chat.table_region_label",
        "usage.heatmap_legend_label",
        "usage.heatmap_tier_0",
        "usage.heatmap_tier_1",
        "usage.heatmap_tier_2",
        "usage.heatmap_tier_3",
        "usage.heatmap_tier_4",
        "usage.heatmap_cell_label",
        "usage.heatmap_hint",
    ):
        assert en_data.get(key), f"Missing i18n key {key} in en.json"


def test_unified_menus_and_popovers_contract():
    navbar = (ROOT / "omlx_web/templates/dashboard/_navbar.html").read_text(
        encoding="utf-8"
    )
    bench_acc = (ROOT / "omlx_web/templates/dashboard/_bench_accuracy.html").read_text(
        encoding="utf-8"
    )
    modal_ms = (
        ROOT / "omlx_web/templates/dashboard/_modal_model_settings.html"
    ).read_text(encoding="utf-8")
    menu_js = (ROOT / "omlx_web/static/js/menu_tooltip.js").read_text(encoding="utf-8")

    # Shared controller exports menu and popover helpers
    assert "function omlxMenu(" in menu_js
    assert "function omlxPopover(" in menu_js
    assert "function handlePopoverKeydown(" in menu_js
    assert "global.omlxMenu = omlxMenu;" in menu_js
    assert "global.omlxPopover = omlxPopover;" in menu_js

    # ui.dropdown_panel supports dynamic Alpine loop expressions and custom panel classes
    assert "id_expr=" in UI_MACROS
    assert "aria_labelledby_expr=" in UI_MACROS
    assert "trigger_ref_expr=" in UI_MACROS
    assert "panel_cls=" in UI_MACROS

    # All migrated menus use ui.dropdown_panel
    assert "ui.dropdown_panel(" in navbar
    assert "ui.dropdown_panel(" in bench_acc
    assert "ui.dropdown_panel(" in modal_ms
    assert CHAT.count("ui.dropdown_panel(") >= 5

    allowed_menu_child_roles = {
        "menuitem",
        "menuitemcheckbox",
        "menuitemradio",
        "separator",
        "group",
        "none",
        "presentation",
    }
    void_tags = {
        "area",
        "base",
        "br",
        "col",
        "embed",
        "hr",
        "img",
        "input",
        "link",
        "meta",
        "param",
        "source",
        "track",
        "wbr",
    }

    class _MenuAuditParser(HTMLParser):
        def __init__(self):
            super().__init__()
            self.invalid_menuitem_pressed: list[tuple[int, dict[str, str]]] = []
            self.invalid_menu_children: list[tuple[int, str, str, str]] = []
            self.menus: list[dict[str, str]] = []
            self.triggers_by_controls: dict[str, dict[str, str]] = {}
            self.dialogs_by_id: dict[str, dict[str, str]] = {}
            self.menu_descendants: dict[str, list[tuple[str, dict[str, str]]]] = {}
            self._stack: list[tuple[str, str, bool]] = []
            self._active_menus: list[str] = []

        def handle_starttag(self, tag, attrs):
            attr_map = {k: (v or "") for k, v in attrs}
            role = attr_map.get("role", "")
            if role == "menuitem" and (
                "aria-pressed" in attr_map or ":aria-pressed" in attr_map
            ):
                self.invalid_menuitem_pressed.append((self.getpos()[0], attr_map))
            if self._active_menus:
                menu_key = self._active_menus[-1]
                self.menu_descendants.setdefault(menu_key, []).append((tag, attr_map))
                if tag != "template":
                    parent_role = ""
                    for p_tag, p_role, _ in reversed(self._stack):
                        if p_tag != "template":
                            parent_role = p_role
                            break
                    if (
                        parent_role in {"menu", "group", "none"}
                        and role not in allowed_menu_child_roles
                    ):
                        self.invalid_menu_children.append(
                            (self.getpos()[0], menu_key, tag, role)
                        )
            is_managed_menu = False
            if role == "menu":
                self.menus.append(attr_map)
                menu_id = attr_map.get("id") or attr_map.get(":id")
                if menu_id and "handleMenuKeydown(" in attr_map.get("@keydown", ""):
                    is_managed_menu = True
                    self._active_menus.append(menu_id)
            if role == "dialog" and attr_map.get("id"):
                self.dialogs_by_id[attr_map["id"]] = attr_map
            controls = attr_map.get("aria-controls") or attr_map.get(":aria-controls")
            if controls and tag == "button":
                self.triggers_by_controls[controls] = attr_map
            if tag not in void_tags:
                self._stack.append((tag, role, is_managed_menu))

        def handle_endtag(self, tag):
            while self._stack:
                open_tag, _, is_managed_menu = self._stack.pop()
                if is_managed_menu and self._active_menus:
                    self._active_menus.pop()
                if open_tag == tag:
                    break

    for template_name in ("dashboard.html", "chat.html"):
        parser = _MenuAuditParser()
        parser.feed(_render_template(template_name))
        assert not parser.invalid_menuitem_pressed, (
            f"{template_name} pairs role='menuitem' with aria-pressed: "
            f"{parser.invalid_menuitem_pressed}"
        )
        assert not parser.invalid_menu_children, (
            f"{template_name} has invalid ARIA owned children inside role='menu': "
            f"{parser.invalid_menu_children}"
        )
        menus_by_id = {
            (m.get("id") or m.get(":id")): m
            for m in parser.menus
            if m.get("id") or m.get(":id")
        }

        if template_name == "dashboard.html":
            for menu_key in (
                "dashboard-theme-menu",
                "mms-add-kwarg-menu",
                "'acc-download-menu-' + idx",
            ):
                trigger = parser.triggers_by_controls.get(menu_key)
                assert trigger is not None, f"Missing trigger for {menu_key}"
                assert trigger.get("type") == "button"
                assert trigger.get("aria-haspopup") == "menu"
                assert ":aria-expanded" in trigger
                menu = menus_by_id.get(menu_key)
                assert menu is not None, f"Missing role='menu' panel for {menu_key}"
                assert "handleMenuKeydown(" in menu.get("@keydown", "")
        else:
            for menu_key in (
                "'chat-history-menu-' + chat.id",
                "'user-msg-menu-' + index",
                "'assistant-msg-menu-' + index",
                "chat-attach-menu",
                "chat-model-picker-menu",
            ):
                trigger = parser.triggers_by_controls.get(menu_key)
                assert trigger is not None, f"Missing trigger for {menu_key}"
                assert trigger.get("type") == "button"
                assert trigger.get("aria-haspopup") == "menu"
                assert ":aria-expanded" in trigger
                menu = menus_by_id.get(menu_key)
                assert menu is not None, f"Missing role='menu' panel for {menu_key}"
                assert "handleMenuKeydown(" in menu.get("@keydown", "")

            attach_descendants = parser.menu_descendants.get("chat-attach-menu", [])
            doc_buttons = [
                attrs
                for tag, attrs in attach_descendants
                if tag == "button"
                and attrs.get("role") == "menuitem"
                and attrs.get("aria-describedby") == "chat-attach-doc-hint"
            ]
            assert len(doc_buttons) == 1, (
                "chat-attach-menu must link Upload document menuitem to "
                "chat-attach-doc-hint via aria-describedby"
            )
            assert doc_buttons[0].get("aria-labelledby") == "chat-attach-doc-label"
            attach_ids = {attrs.get("id") for _, attrs in attach_descendants}
            assert "chat-attach-doc-label" in attach_ids
            assert "chat-attach-doc-hint" in attach_ids

            regen_descendants = parser.menu_descendants.get(
                "'assistant-msg-menu-' + index", []
            )
            regen_groups = [
                attrs
                for _, attrs in regen_descendants
                if attrs.get("role") == "group"
                and attrs.get(":aria-labelledby")
                == "'assistant-msg-regen-label-' + index"
            ]
            assert len(regen_groups) == 1, (
                "assistant-msg-menu must wrap model regeneration items in "
                "role='group' labelled by assistant-msg-regen-label-{index}"
            )
            regen_labels = [
                attrs
                for _, attrs in regen_descendants
                if attrs.get(":id") == "'assistant-msg-regen-label-' + index"
                and attrs.get("role") == "presentation"
            ]
            assert len(regen_labels) == 1, (
                "assistant-msg-menu regeneration heading must use "
                "role='presentation' with matching :id"
            )

            for pop_id in ("chat-settings-popover", "chat-reasoning-popover"):
                trigger = parser.triggers_by_controls.get(pop_id)
                assert trigger is not None, f"Missing trigger for {pop_id}"
                assert trigger.get("type") == "button"
                assert trigger.get("aria-haspopup") == "dialog"
                assert ":aria-expanded" in trigger
                panel = parser.dialogs_by_id.get(pop_id)
                assert panel is not None, f"Missing role='dialog' panel for {pop_id}"
                assert panel.get("aria-label")


def test_bench_completed_rows_avoid_nested_summary_buttons():
    rendered_bench = _render_template("dashboard/_bench.html")
    parser = _NestedInteractiveParser()
    parser.feed(rendered_bench)

    assert (
        not parser.nested
    ), "nested interactive controls in _bench.html:\n" + "\n".join(parser.nested)
    assert "<summary" not in rendered_bench
    assert "ui.disclosure_button('open', 'open = !open'" in BENCH
    assert (
        "ui.disclosure_button('benchShowText', 'benchShowText = !benchShowText'"
        in BENCH
    )
    assert (
        "ui.disclosure_button('benchShowMetrics', 'benchShowMetrics = !benchShowMetrics'"
        in BENCH
    )
    assert ":aria-expanded=\"(open) ? 'true' : 'false'\"" in rendered_bench
    assert ":aria-expanded=\"(benchShowText) ? 'true' : 'false'\"" in rendered_bench
    assert ":aria-expanded=\"(benchShowMetrics) ? 'true' : 'false'\"" in rendered_bench
    copy_btn = re.search(
        r'<button[^>]*@click="benchCopyText\(c\.text, idx\)"[^>]*>',
        rendered_bench,
        re.DOTALL,
    )
    assert copy_btn is not None
    assert 'type="button"' in copy_btn.group(0)


def test_disclosure_toggle_and_step_aria_states_in_remediated_templates():
    rendered_acc = _render_template("dashboard/_bench_accuracy.html")
    assert ":aria-expanded=\"(r._showCategories) ? 'true' : 'false'\"" in rendered_acc
    assert ":aria-expanded=\"(accShowText) ? 'true' : 'false'\"" in rendered_acc
    dl_trigger = re.search(
        r'<button[^>]*:aria-controls="\'acc-download-menu-\' \+ idx"[^>]*>',
        rendered_acc,
        re.DOTALL,
    )
    assert dl_trigger is not None
    assert 'type="button"' in dl_trigger.group(0)
    assert ":aria-expanded=\"open ? 'true' : 'false'\"" in dl_trigger.group(0)
    assert 'aria-haspopup="menu"' in dl_trigger.group(0)
    for fmt in ("json", "csv", "txt"):
        menu_btn = re.search(
            rf'<button[^>]*@click="accDownloadResult\(r, \'{fmt}\'\); closeMenu\(true\)"[^>]*>',
            rendered_acc,
            re.DOTALL,
        )
        assert menu_btn is not None
        assert 'type="button"' in menu_btn.group(0)
        assert 'role="menuitem"' in menu_btn.group(0)

    rendered_cluster = _render_template("dashboard/_cluster.html")
    assert (
        ":aria-current=\"step.state === 'active' ? 'step' : null\"" in rendered_cluster
    )
    membership_btns = re.findall(
        r'<button[^>]*@click="toggleMembershipPanel\(\)"[^>]*>',
        rendered_cluster,
        re.DOTALL,
    )
    assert len(membership_btns) == 2
    assert any("data-cluster-plan-add-mac" in btn for btn in membership_btns)
    assert any("data-cluster-add-mac" in btn for btn in membership_btns)
    for btn in membership_btns:
        assert 'type="button"' in btn
        assert ":aria-expanded=\"(membershipPanelOpen) ? 'true' : 'false'\"" in btn

    model_btn = re.search(
        r'<button[^>]*@click="selectModel\(model\)"[^>]*>',
        rendered_cluster,
        re.DOTALL,
    )
    assert model_btn is not None
    assert (
        ":aria-pressed=\"selectedModelPath === model.model_path ? 'true' : 'false'\""
        in model_btn.group(0)
    )

    cuda_guide = (
        ROOT / "omlx_web/templates/dashboard/_cluster_cuda_guide.html"
    ).read_text(encoding="utf-8")
    os_btn = re.search(
        r'<button[^>]*@click="cudaGuideOs = os"[^>]*>',
        cuda_guide,
        re.DOTALL,
    )
    assert os_btn is not None
    assert ":aria-pressed=\"cudaGuideOs === os ? 'true' : 'false'\"" in os_btn.group(0)
    assert " id=" not in cuda_guide

    setup_toggle = re.search(
        r'<button[^>]*@click="showSetupKey = !showSetupKey"[^>]*>',
        LOGIN,
        re.DOTALL,
    )
    assert setup_toggle is not None
    assert ":aria-pressed=\"showSetupKey ? 'true' : 'false'\"" in setup_toggle.group(0)


def test_model_manager_accessible_names_focus_states_and_badge_tooltips():
    models = _render_template("dashboard/_models.html")
    visible_label = json.loads(
        (ROOT / "omlx_web/i18n/en.json").read_text(encoding="utf-8")
    )["settings.models.table.visible"]

    mobile_api_switch = re.search(
        rf"<button[^>]*updateModelSetting\(model\.name, 'is_hidden', !model\.is_hidden\)[^>]*>\s*{re.escape(visible_label)}\s*</button>",
        models,
        re.DOTALL,
    )
    assert mobile_api_switch is not None
    assert (
        ":aria-label=\"window.t('settings.models.table.visible') + ': ' + (!model.is_hidden ? window.t('settings.models.table.visible_on_tooltip') : window.t('settings.models.table.visible_off_tooltip')) + ' (' + model.name + ')'\""
        in mobile_api_switch.group(0)
    )

    loaded_btn = re.search(
        r"<button[^>]*unloadModel\(model\.name\)[^>]*>.*?</button>",
        models,
        re.DOTALL,
    )
    assert loaded_btn is not None
    loaded_markup = loaded_btn.group(0)
    assert '@click.stop="hover = false; unloadModel(model.name)"' in loaded_markup
    assert '@focus="hover = true"' in loaded_markup
    assert '@blur="hover = false"' in loaded_markup
    assert "settings.models.table.status_loaded" in loaded_markup
    assert "settings.models.table.status_unload" in loaded_markup
    aria_label_match = re.search(r':aria-label="([^"]+)"', loaded_markup)
    assert aria_label_match is not None
    aria_label_expr = aria_label_match.group(1)
    assert "settings.models.table.status_loaded" in aria_label_expr
    assert "settings.models.table.status_unload" in aria_label_expr
    assert "model.name" in aria_label_expr

    badge_expressions = (
        "window.t('settings.models.table.external_engine_tooltip').replace('{engine}', engine.label)",
        "window.t('settings.models.table.helper_tooltip')",
        "window.t('settings.models.table.hidden_tooltip')",
        "profileTooltip(profile)",
    )
    for expr in badge_expressions:
        badge = re.search(
            rf'<span\b[^>]*@mouseenter="showTip\(\$event\.currentTarget, {re.escape(expr)}\)"[^>]*>',
            models,
            re.DOTALL,
        )
        assert badge is not None, f"Missing badge for tooltip expression: {expr}"
        tag = badge.group(0)
        assert 'tabindex="0"' in tag
        assert f'@focus="showTip($event.currentTarget, {expr})"' in tag
        assert '@blur="hideTip(true)"' in tag
        assert f':title="{expr}"' in tag


def test_shared_focus_helpers_and_macros_cover_all_11_self_hiding_surfaces():
    dialog_focus = (ROOT / "omlx_web/static/js/dialog_focus.js").read_text(
        encoding="utf-8"
    )
    dashboard_js = (ROOT / "omlx_web/static/js/dashboard.js").read_text(
        encoding="utf-8"
    )
    assert "function omlxRestoreFocus(" in dialog_focus
    assert "global.omlxRestoreFocus = omlxRestoreFocus;" in dialog_focus
    assert (
        "module.exports = { syncModalDialog, trapDialogFocus, omlxRestoreFocus };"
        in dialog_focus
    )

    # Shared macros in components/ui.html
    assert "{% macro inline_confirm(" in UI_MACROS
    assert "{% macro clearable_search(" in UI_MACROS
    assert "dismiss_focus_fallback=" in UI_MACROS
    assert "data-inline-confirm-cancel" in UI_MACROS
    assert "data-inline-confirm-trigger" in UI_MACROS
    assert "data-clearable-search-input" in UI_MACROS

    # 1. Serving Stats inline confirm
    serving_stats = (
        ROOT / "omlx_web/templates/dashboard/blocks/_serving_stats.html"
    ).read_text(encoding="utf-8")
    assert "ui.inline_confirm(" in serving_stats
    assert "clearStats($el)" in serving_stats
    assert "clearAlltimeStats($el)" in serving_stats

    # 2. Runtime Cache Observability (Memory & SSD) inline confirm
    cache_obs = (
        ROOT / "omlx_web/templates/dashboard/blocks/_cache_observability.html"
    ).read_text(encoding="utf-8")
    assert '{% import "components/ui.html" as ui %}' in cache_obs
    assert "ui.inline_confirm(" in cache_obs
    assert "clear_fn ~ '($el)'" in cache_obs

    # 3 & 5. Models Manager search clear and hfDeleteConfirm inline confirm
    models = (ROOT / "omlx_web/templates/dashboard/_models.html").read_text(
        encoding="utf-8"
    )
    assert "ui.clearable_search(" in models
    assert "ui.inline_confirm(" in models
    assert "deleteHFModel(model.name, $el)" in models
    assert "data-model-list" in models
    assert "data-model-row" in models

    # 4 & 6. Chat sidebar search clear and prompt profile deletion inline confirm
    assert "ui.clearable_search(" in CHAT
    assert "ui.inline_confirm(" in CHAT
    assert "deletePromptProfile(p.name)" in CHAT
    assert "data-prompt-profile-list" in CHAT
    assert "data-prompt-profile-row" in CHAT
    assert "window.omlxRestoreFocus?." in CHAT

    # 7. Settings custom theme token reset
    settings = (ROOT / "omlx_web/templates/dashboard/_settings.html").read_text(
        encoding="utf-8"
    )
    assert "data-theme-token-reset" in settings
    assert "data-theme-token-color" in settings
    assert "window.omlxRestoreFocus?." in dashboard_js

    # 8. Dashboard status banner dismiss fallback via status_banner macro
    dashboard_tpl = (ROOT / "omlx_web/templates/dashboard.html").read_text(
        encoding="utf-8"
    )
    assert "dismiss_expr='dismissDashboardStatusBanner()'" in dashboard_tpl
    assert "dismiss_focus_fallback=\"'#main-content'\"" in dashboard_tpl

    # 9. Status tab dismissible banners (kernel warning + onboarding first & ready)
    status_tpl = (ROOT / "omlx_web/templates/dashboard/_status.html").read_text(
        encoding="utf-8"
    )
    for state_var in (
        "kernelWarningDismissed = true",
        "onboardingDismissed = true",
        "onboardingReadyDismissed = true",
    ):
        assert re.search(
            rf"{re.escape(state_var)};\s*window\.omlxRestoreFocus\?\.\(\['#main-content'\]",
            status_tpl,
        ), f"Missing omlxRestoreFocus handoff for {state_var}"

    # 10. Benchmark other-active banner dismiss handoff
    assert re.search(
        r"dismissOtherBench\(\);\s*window\.omlxRestoreFocus\?\.\(\['#bench-model-select', '#main-content'\]",
        BENCH,
    )

    # 11. Rendered dashboard and chat templates contain scoped focus markers
    rendered_dashboard = _render_template("dashboard.html")
    assert "data-inline-confirm" in rendered_dashboard
    assert "data-inline-confirm-cancel" in rendered_dashboard
    assert "data-clearable-search" in rendered_dashboard
    assert "clearModelActionError(" in rendered_dashboard
    assert "window.omlxRestoreFocus?." in rendered_dashboard

    rendered_chat = _render_template("chat.html")
    assert "data-inline-confirm" in rendered_chat
    assert "data-inline-confirm-cancel" in rendered_chat
    assert "data-clearable-search" in rendered_chat


def test_dashboard_read_only_scrollable_regions_adopt_macro_and_inset_focus():
    # _cache_observability.html must render cleanly standalone via its own ui import.
    cache_block = _render_template("dashboard/blocks/_cache_observability.html")
    assert (
        '<div tabindex="0" role="region" aria-label="Runtime Cache Observability" '
        'class="overflow-x-auto border border-neutral-100 rounded-lg" '
        'x-show="stats.runtime_cache?.models && stats.runtime_cache.models.length > 0" x-cloak>'
        in cache_block
    )

    rendered_dashboard = _render_template("dashboard.html")
    expected_snippets = (
        '<div tabindex="0" role="region" aria-label="Runtime Cache Observability" '
        'class="overflow-x-auto border border-neutral-100 rounded-lg" '
        'x-show="stats.runtime_cache?.models && stats.runtime_cache.models.length > 0" x-cloak>',
        '<h4 id="oq-about-oqe-heading"',
        '<div tabindex="0" role="region" aria-labelledby="oq-about-oqe-heading" class="mt-3 overflow-x-auto">',
        '<h4 id="oq-about-sym-heading"',
        '<div tabindex="0" role="region" aria-labelledby="oq-about-sym-heading" class="mt-3 overflow-x-auto">',
        '<div tabindex="0" role="region" aria-label="Category" class="max-h-60 overflow-y-auto">',
        '<div tabindex="0" role="region" aria-label="Model Card" class="flex-1 min-h-0 overflow-y-auto" x-show="hfDetailTab === \'card\'">',
        '<div tabindex="0" role="region" aria-label="Tags" class="flex-1 min-h-0 overflow-y-auto" x-show="hfDetailTab === \'tags\'">',
        '<div tabindex="0" role="region" aria-label="Model Card" class="flex-1 min-h-0 overflow-y-auto" x-show="detailTab === \'card\'">',
        '<div tabindex="0" role="region" aria-label="Tags" class="flex-1 min-h-0 overflow-y-auto" x-show="detailTab === \'tags\'">',
    )
    for snippet in expected_snippets:
        assert snippet in rendered_dashboard, f"Missing expected markup: {snippet}"

    inset_rule = re.search(
        r'\[tabindex="0"\]\[role="region"\]:focus-visible[^{]*\{([^}]*)\}',
        THEME,
        re.DOTALL,
    )
    assert inset_rule is not None
    assert "outline-offset: -2px;" in inset_rule.group(1)


def test_dashboard_overflow_auto_containers_require_scrollable_region_or_allowlist():
    """Guardrail: every overflow-*-auto container in dashboard templates must use
    ui.scrollable_region unless explicitly allowlisted as having guaranteed
    focusable interactive descendants.
    """
    html_open_tag_re = re.compile(
        r"<[a-zA-Z][\w-]*(?:\s*(?:\{%.*?%\}|\{\{.*?\}\}|\"[^\"]*\"|'[^']*'|[^<>\"']))*>",
        re.DOTALL,
    )
    class_attr_re = re.compile(r'\bclass="([^"]*)"', re.DOTALL)
    overflow_auto_re = re.compile(r"(?:^|[\s:])overflow-(?:x-|y-)?auto(?=$|\s)")

    # Explicit allowlist: (relative_path, identifying_substring, expected_count, rationale)
    allowlist: tuple[tuple[str, str, int, str], ...] = (
        (
            "dashboard/_cluster.html",
            "max-h-56 overflow-y-auto",
            1,
            "Cluster model picker rows are focusable <button> controls",
        ),
        (
            "dashboard/_bench.html",
            'class="overflow-x-auto"',
            2,
            "Benchmark tables include focusable ui.tooltip_button controls in <thead>",
        ),
        (
            "dashboard/_modal_model_settings.html",
            'role="tablist"',
            1,
            "Model settings tab bar contains focusable role=tab buttons",
        ),
        (
            "dashboard/_modal_model_settings.html",
            'x-ref="modelSettingsBody"',
            1,
            "Model settings modal body contains interactive form controls",
        ),
        (
            "dashboard/_models.html",
            'x-show="unifiedManagerModels.length > 0"',
            1,
            "Model manager table contains sort buttons and per-row interactive controls",
        ),
        (
            "dashboard/_models.html",
            'x-show="hfSearchResults.length > 0"',
            1,
            "HF browse/search table contains sort buttons and model detail buttons",
        ),
        (
            "dashboard/_models.html",
            "x-show=\"hfDetailTab === 'files'\"",
            1,
            "HF files tab contains file checkboxes and gated token form controls",
        ),
    )

    templates_dir = ROOT / "omlx_web/templates"
    dashboard_templates = sorted((templates_dir / "dashboard").rglob("*.html"))
    assert dashboard_templates

    matched_counts: Counter[tuple[str, str]] = Counter()
    unallowlisted: list[str] = []

    for template_path in dashboard_templates:
        rel_path = template_path.relative_to(templates_dir).as_posix()
        content = template_path.read_text(encoding="utf-8")
        for match in html_open_tag_re.finditer(content):
            tag = match.group(0)
            class_match = class_attr_re.search(tag)
            if class_match is None or not overflow_auto_re.search(class_match.group(1)):
                continue
            line_no = content.count("\n", 0, match.start()) + 1
            allow_hit = next(
                (
                    (entry_path, marker)
                    for entry_path, marker, _count, _reason in allowlist
                    if entry_path == rel_path and marker in tag
                ),
                None,
            )
            if allow_hit is None:
                unallowlisted.append(
                    f"{rel_path}:{line_no}: { ' '.join(tag.split())[:140] }"
                )
            else:
                matched_counts[allow_hit] += 1

    assert not unallowlisted, (
        "Dashboard overflow-*-auto containers must use ui.scrollable_region "
        "(or be explicitly allowlisted if they contain guaranteed focusable "
        "interactive descendants):\n" + "\n".join(unallowlisted)
    )

    for entry_path, marker, expected_count, _reason in allowlist:
        actual = matched_counts[(entry_path, marker)]
        assert actual == expected_count, (
            f"Allowlist count mismatch for {entry_path} ({marker!r}): "
            f"expected {expected_count}, found {actual}"
        )


def test_copy_button_and_inline_confirm_macros_preserve_accessibility_contracts():
    env = Environment(
        loader=FileSystemLoader(str(ROOT / "omlx_web/templates")),
        undefined=StrictUndefined,
    )

    # 1. ui.copy_button default and customized rendering contracts
    default_copy = env.from_string(
        '{% import "components/ui.html" as ui %}'
        '{{ ui.copy_button("apiModelName(row.model_id)", "window.t(\'usage.copy_model_name_tooltip\')") }}'
    ).render()
    assert 'type="button"' in default_copy
    assert 'x-data="{ copied: false }"' in default_copy
    assert "min-w-6 min-h-6" in default_copy
    assert "text-green-500" in default_copy
    assert '@click="copyToClipboard(apiModelName(row.model_id));' in default_copy
    assert ":title=\"window.t('usage.copy_model_name_tooltip')\"" in default_copy
    assert ":aria-label=\"window.t('usage.copy_model_name_tooltip')\"" in default_copy
    assert default_copy.count('aria-hidden="true" focusable="false"') == 2
    assert 'x-show="model' not in default_copy

    custom_copy = env.from_string(
        '{% import "components/ui.html" as ui %}'
        '{{ ui.copy_button("copyExpr", "window.t(\'models.queue.copy_model_name_tooltip\')", '
        'cls="p-1.5 rounded-lg", idle_cls="text-neutral-400", icon_cls="w-4 h-4", '
        "click_stop=True, show_expr=\"task.status === 'completed'\", cloak=True) }}"
    ).render()
    assert 'type="button"' in custom_copy
    assert "min-w-6 min-h-6" in custom_copy
    assert "text-green-500" in custom_copy
    assert '@click.stop="copyToClipboard(copyExpr);' in custom_copy
    assert "x-show=\"task.status === 'completed'\"" in custom_copy
    assert " x-cloak" in custom_copy
    assert custom_copy.count('class="w-4 h-4"') == 2

    # 2. All five consolidated dashboard templates adopt ui.copy_button
    expected_call_counts = {
        "dashboard/_models.html": 2,
        "dashboard/_usage.html": 1,
        "dashboard/blocks/_active_models.html": 2,
        "dashboard/blocks/_api_endpoints.html": 2,
        "dashboard/blocks/_applications.html": 1,
    }
    for rel_path, expected_count in expected_call_counts.items():
        source = (ROOT / "omlx_web/templates" / rel_path).read_text(encoding="utf-8")
        assert (
            source.count("ui.copy_button(") == expected_count
        ), f"Expected {expected_count} ui.copy_button() call(s) in {rel_path}"

    assert "{% macro copy_button(" not in APPLICATIONS
    rendered_apps = _render_template("dashboard/blocks/_applications.html")
    assert "text-green-500" in rendered_apps
    assert "text-green-600" not in rendered_apps

    rendered_usage = _render_template("dashboard/_usage.html")
    assert 'type="button" x-data="{ copied: false }"' in rendered_usage

    # 3. ui.inline_confirm preserves data-inline-confirm* attributes in both modes
    inline_confirm_tpl = env.from_string(
        '{% import "components/ui.html" as ui %}'
        '{{ ui.inline_confirm("confirming", "confirming = true", "doDelete()", "confirming = false", '
        'trigger_label="Delete", confirm_label="Yes", cancel_label="No", use_if=use_if) }}'
    )
    rendered_if = inline_confirm_tpl.render(use_if=True)
    rendered_show = inline_confirm_tpl.render(use_if=False)

    for mode_name, html in (
        ("use_if=True", rendered_if),
        ("use_if=False", rendered_show),
    ):
        for marker in (
            "data-inline-confirm",
            "data-inline-confirm-trigger",
            "data-inline-confirm-yes",
            "data-inline-confirm-cancel",
            "window.omlxRestoreFocus?.",
            "min-w-6 min-h-6 inline-flex items-center justify-center",
        ):
            assert marker in html, f"Missing {marker} in inline_confirm ({mode_name})"
        assert (
            html.count("min-w-6 min-h-6 inline-flex items-center justify-center") == 3
        )

    assert '<template x-if="!(confirming)">' in rendered_if
    assert '<template x-if="confirming">' in rendered_if
    assert "x-show=" not in rendered_if
    assert "x-cloak" not in rendered_if

    assert "<template x-if=" not in rendered_show
    assert 'x-show="!(confirming)"' in rendered_show
    assert 'x-show="confirming" x-cloak' in rendered_show

    # inline_confirm defines its trigger and confirm buttons once in ui.html
    inline_confirm_src = re.search(
        r"\{% macro inline_confirm\(.*?\{%- endmacro %\}", UI_MACROS, re.DOTALL
    )
    assert inline_confirm_src is not None
    macro_body = inline_confirm_src.group(0)
    assert macro_body.count('<button type="button" data-inline-confirm-trigger') == 1
    assert macro_body.count('<button type="button" data-inline-confirm-yes') == 1
    assert macro_body.count('<button type="button" data-inline-confirm-cancel') == 1

    # 4. ui.inline_switch enforces min-w-6 min-h-6 on its interactive button
    rendered_switch = env.from_string(
        '{% import "components/ui.html" as ui %}'
        '{{ ui.inline_switch("allowSvg", "setAllowSvg(!allowSvg)", '
        'track_cls="svg-allow-switch", knob_cls="svg-allow-switch-knob", '
        'aria_label="Allow SVG") }}'
    ).render()
    assert 'class="min-w-6 min-h-6 svg-allow-switch"' in rendered_switch

    # 5. ui.icon_button supports optional caller() block alongside Lucide fallback
    rendered_icon_caller = env.from_string(
        '{% import "components/ui.html" as ui %}'
        '{% call ui.icon_button(click_expr="doCopy()", aria_label="Copy") %}'
        '<svg aria-hidden="true"></svg>'
        "{% endcall %}"
    ).render()
    assert (
        "min-w-6 min-h-6 inline-flex items-center justify-center"
        in rendered_icon_caller
    )
    assert '<svg aria-hidden="true"></svg>' in rendered_icon_caller
    assert "data-lucide=" not in rendered_icon_caller


def test_cluster_ane_and_cache_observability_status_banners_render_persistent_live_regions():
    rendered_cluster = _render_template("dashboard/_cluster.html")
    assert (
        '<div role="status" aria-live="polite" aria-atomic="true">\n'
        '    <div x-show="accelerator.running" x-cloak class="mt-4 text-xs text-neutral-500">'
    ) in rendered_cluster
    assert (
        '<div role="alert" aria-live="assertive" aria-atomic="true">\n'
        '    <div x-show="accelerator.error" x-cloak class="mt-4 text-xs text-red-700" x-text="accelerator.error"></div>'
    ) in rendered_cluster

    rendered_modal = _render_template("dashboard/_modal_model_settings.html")
    assert (
        '<div role="alert" aria-live="assertive" aria-atomic="true">\n'
        "    <div x-show=\"aneTuningForSelectedModel() && !aneTuning.running && aneTuning.status?.termination_reason && aneTuning.status?.status === 'error'\""
        ' x-cloak class="text-xs text-red-600" x-text="aneTuning.status?.termination_reason"></div>'
    ) in rendered_modal
    assert (
        '<div role="status" aria-live="polite" aria-atomic="true">\n'
        "    <div x-show=\"aneTuningForSelectedModel() && !aneTuning.running && aneTuning.status?.termination_reason && aneTuning.status?.status !== 'error'\""
        ' x-cloak class="text-xs text-amber-700" x-text="aneTuning.status?.termination_reason"></div>'
    ) in rendered_modal
    assert (
        '<div role="alert" aria-live="assertive" aria-atomic="true">\n'
        '    <div x-show="aneTuningForSelectedModel() && aneTuning.error" x-cloak class="text-xs text-red-600" x-text="aneTuning.error"></div>'
    ) in rendered_modal

    rendered_cache = _render_template("dashboard/blocks/_cache_observability.html")
    assert (
        '<div role="alert" aria-live="assertive" aria-atomic="true">\n'
        '    <div x-show="stats.runtime_cache?.ssd_cache_unavailable" x-cloak'
        ' class="px-4 py-2.5 bg-amber-50 border border-amber-200 text-amber-800 text-sm rounded-xl flex items-center gap-2">'
    ) in rendered_cache
    assert (
        '<i data-lucide="alert-triangle" class="w-4 h-4 shrink-0" aria-hidden="true"></i>'
    ) in rendered_cache


def test_chat_workflows_adopt_shared_focus_helpers():
    """Verify chat recovery banners and dynamic workflows reuse ui.status_banner and omlxRestoreFocus."""
    env = Environment(loader=FileSystemLoader(str(ROOT / "omlx_web/templates")))
    banner = env.from_string(
        '{% import "components/ui.html" as ui %}'
        "{% call ui.status_banner('err', kind='alert', dismiss_expr=\"err = ''\", "
        "dismiss_label='Dismiss', dismiss_focus_targets=\"['#picker', '#main-content']\") %}"
        "Error{% endcall %}"
    ).render()
    assert (
        "window.omlxRestoreFocus(['#picker', '#main-content'], { nextTick: $nextTick })"
        in banner
    )
    assert (
        "window.omlxCommon?.focusFirstAvailable(['#picker', '#main-content'])" in banner
    )

    # Recovery banners in chat.html use ui.status_banner with dismiss_focus_targets
    for banner_expr in ("'chatLoadError'", "'legacyMigrationError'"):
        match = re.search(
            rf"\{{% call ui\.status_banner\({re.escape(banner_expr)},([^%]*?)%\}}",
            CHAT,
        )
        assert match is not None, f"Missing ui.status_banner for {banner_expr}"
        args = match.group(1)
        assert "dismiss_expr=" in args
        assert "dismiss_label=" in args
        assert "dismiss_focus_targets=" in args

    # Prompt profile rename uses $nextTick focus+select instead of HTML autofocus
    profile_rename_block = re.search(
        r'<template x-if="editingPromptProfileName && activePromptProfile === p\.name">.*?</template>',
        CHAT,
        re.DOTALL,
    )
    assert profile_rename_block is not None
    assert "autofocus" not in profile_rename_block.group(0)
    assert (
        'x-init="$nextTick(() => { $el.focus(); $el.select(); })"'
        in profile_rename_block.group(0)
    )

    # Required hooks and shared focus helper wrapper exist in chat.html
    for marker in (
        "_restoreChatFocus(candidates)",
        ':data-message-edit-trigger="index"',
        ":id=\"'chat-history-select-' + chat.id\"",
        ':data-prompt-profile-name="p.name"',
        'data-attachment-remove="image"',
        'data-attachment-remove="document"',
        'data-attachment-remove="audio"',
        ':data-variant-tab="variant.id"',
    ):
        assert (
            marker in CHAT
        ), f"Missing focus restoration marker in chat.html: {marker}"


def test_dynamic_row_removal_restores_focus_and_binds_native_disabled():
    settings = (ROOT / "omlx_web/templates/dashboard/_settings.html").read_text(
        encoding="utf-8"
    )
    modal_ms = (
        ROOT / "omlx_web/templates/dashboard/_modal_model_settings.html"
    ).read_text(encoding="utf-8")
    dashboard_js = (ROOT / "omlx_web/static/js/dashboard.js").read_text(
        encoding="utf-8"
    )

    # 1. Global Settings Model Directories: native disabled + focus handoff markers
    assert 'type="button" data-model-dir-add' in settings
    assert "data-model-dir-list" in settings
    assert "data-model-dir-row" in settings
    assert 'data-model-dir-remove @click="removeModelDir(index, $el)"' in settings
    assert ':disabled="globalSettings.model.model_dirs.length <= 1"' in settings
    assert "globalSettings.model.model_dirs.splice(" not in settings

    # 2. Model Settings modal Chat Template Kwargs: focus handoff markers + dialog fallback
    assert 'id="mms-add-kwarg-trigger"' in modal_ms
    assert "data-ct-kwarg-row" in modal_ms
    assert 'data-ct-kwarg-remove @click="removeCtKwargEntry(idx, $el)"' in modal_ms
    assert "modelSettings.ctKwargEntries.splice(" not in modal_ms

    # 3. Dashboard JS helpers wire both removals through window.omlxRestoreFocus
    remove_dir_match = re.search(
        r"\n([ \t]*)removeModelDir\(index,\s*sourceEl\s*=\s*null\)\s*\{.*?\n\1\},",
        dashboard_js,
        re.DOTALL,
    )
    assert remove_dir_match is not None
    remove_dir_body = remove_dir_match.group(0)
    assert "window.omlxRestoreFocus?." in remove_dir_body
    assert "[data-model-dir-remove]" in remove_dir_body
    assert "[data-model-dir-add]" in remove_dir_body
    assert "#main-content" in remove_dir_body
    assert "loadGlobalSettings" not in remove_dir_body

    remove_kwarg_match = re.search(
        r"\n([ \t]*)removeCtKwargEntry\(idx,\s*sourceEl\s*=\s*null\)\s*\{.*?\n\1\},",
        dashboard_js,
        re.DOTALL,
    )
    assert remove_kwarg_match is not None
    remove_kwarg_body = remove_kwarg_match.group(0)
    assert "window.omlxRestoreFocus?." in remove_kwarg_body
    assert "[data-ct-kwarg-remove]" in remove_kwarg_body
    assert "#mms-add-kwarg-trigger" in remove_kwarg_body
    assert "#main-content" not in remove_kwarg_body
    assert "buildModelSettingsState" not in remove_kwarg_body

def test_shared_inline_markdown_link_styles_contract():
    # Shared base rule for inline Markdown links across chat and model cards (WCAG 1.4.1 / G182)
    base_rule = re.search(
        r"\.markdown-content a,\s*\.model-card-content a\s*\{([^}]*)\}",
        THEME,
        re.DOTALL,
    )
    assert base_rule is not None
    base_body = base_rule.group(1)
    assert "color: var(--link-color);" in base_body
    assert "text-decoration: underline;" in base_body
    assert "text-underline-offset: 0.15em;" in base_body
    assert "text-decoration-thickness: 1px;" in base_body

    # Interactive hover/focus-visible feedback thickens underline while keeping global focus ring
    interactive_rule = re.search(
        r"\.markdown-content a:hover,\s*\.markdown-content a:focus-visible,\s*"
        r"\.model-card-content a:hover,\s*\.model-card-content a:focus-visible\s*\{([^}]*)\}",
        THEME,
        re.DOTALL,
    )
    assert interactive_rule is not None
    assert "text-decoration-thickness: 2px;" in interactive_rule.group(1)
    assert "outline: none" not in interactive_rule.group(1)

    # Linked inline code inherits link color and underline decoration
    code_rule = re.search(
        r"\.markdown-content a code,\s*\.model-card-content a code\s*\{([^}]*)\}",
        THEME,
        re.DOTALL,
    )
    assert code_rule is not None
    assert "color: inherit;" in code_rule.group(1)
    assert "text-decoration: inherit;" in code_rule.group(1)

    dark_code_rule = re.search(
        r'\[data-theme="dark"\] \.markdown-content a code,\s*'
        r'\[data-theme="dark"\] \.model-card-content a code\s*\{([^}]*)\}',
        THEME,
        re.DOTALL,
    )
    assert dark_code_rule is not None
    assert "color: inherit !important;" in dark_code_rule.group(1)

    # dashboard.css must not duplicate or strip underlines from .model-card-content links
    assert not re.search(r"\.model-card-content\s+a\b", DASHBOARD)

    # forced-colors block must not disable native system link styling
    forced_colors_idx = THEME.find("@media (forced-colors: active)")
    assert forced_colors_idx != -1
    forced_colors_section = THEME[forced_colors_idx:]
    assert ".markdown-content a" not in forced_colors_section
    assert ".model-card-content a" not in forced_colors_section

import re
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).parents[1]
BASE = (ROOT / "omlx_web/templates/base.html").read_text(encoding="utf-8")
THEME = (ROOT / "omlx_web/static/css/theme.css").read_text(encoding="utf-8")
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
    focus_rule = re.search(
        r"\[data-enhanced-readability\] :focus-visible[^{]*\{([^}]*)\}",
        BASE,
        re.DOTALL,
    )
    assert focus_rule is not None
    assert "outline: 2px solid var(--focus-ring-color) !important" in focus_rule.group(
        1
    )
    assert "var(--text-primary" not in focus_rule.group(1)


def test_focus_ring_contrasts_with_login_backgrounds():
    light_ring = _css_color(THEME, r":root", "--focus-ring-color")
    dark_ring = _css_color(THEME, r'\[data-theme="dark"\]', "--focus-ring-color")
    dark_page = _css_color(THEME, r'\[data-theme="dark"\]', "--bg-primary")
    dark_control = _css_color(THEME, r'\[data-theme="dark"\]', "--bg-secondary")
    assert _contrast_ratio(light_ring, "#ffffff") >= 3
    assert _contrast_ratio(dark_ring, dark_page) >= 3
    assert _contrast_ratio(dark_ring, dark_control) >= 3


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


def test_toggle_controls_expose_their_state():
    # Switches and the dtype buttons paint their state in colour only, so a
    # screen reader hears "button" whatever their state.
    unexposed = []
    for page in PAGES:
        source = page.read_text(encoding="utf-8")
        tags = [tag for tag in SWITCH.findall(source) if "aria-checked" not in tag]
        tags += [tag for tag in DTYPE.findall(source) if "aria-pressed" not in tag]
        unexposed += [
            f"{page.relative_to(ROOT)} {' '.join(tag.split())}" for tag in tags
        ]
    assert not unexposed, "state is not exposed for:\n" + "\n".join(unexposed)


def test_base_defines_global_live_regions_and_announcer():
    assert ".sr-only{" in TAILWIND
    assert 'id="omlx-live-polite"' in BASE
    assert 'role="status" aria-live="polite" aria-atomic="true"' in BASE
    assert 'id="omlx-live-assertive"' in BASE
    assert 'role="alert" aria-live="assertive" aria-atomic="true"' in BASE
    assert "window.omlxAnnounce" in BASE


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
        "omlx_web/templates/dashboard/_settings.html": [
            "ui.status_banner('subKeyError'",
            "ui.status_banner('saveSuccess'",
            "ui.status_banner('saveError'",
            "ui.status_banner('restartServer.message'",
            "ui.status_banner('splashPath.error'",
            "ui.status_banner('splashOptionsError'",
            "ui.status_banner('transformersError'",
            "ui.status_banner('webSearchTest.message'",
            "ui.status_banner('customThemeJsonError'",
            "ui.status_banner('customThemeSaved'",
            "ui.status_banner('customThemeError'",
            "ui.status_banner('!customThemeInputsValid'",
        ],
        "omlx_web/templates/dashboard/_models.html": [
            "ui.status_banner('hfError'",
            "ui.status_banner('hfSuccess'",
            "ui.status_banner('msError'",
            "ui.status_banner('msSuccess'",
            "ui.status_banner('oqError'",
            "ui.status_banner('oqSuccess'",
            "ui.status_banner('uploadError'",
            "ui.status_banner('uploadSuccess'",
        ],
        "omlx_web/templates/dashboard/_modal_settings_apply.html": [
            'ui.status_banner("settingsApply.phase === \'error\'"',
        ],
        "omlx_web/templates/dashboard/_modal_model_settings.html": [
            "ui.status_banner('profileError'",
        ],
        "omlx_web/templates/dashboard/_bench.html": ["ui.status_banner('benchError'"],
        "omlx_web/templates/dashboard/_bench_context.html": [
            "ui.status_banner('ctxBenchError'"
        ],
        "omlx_web/templates/dashboard/_bench_accuracy.html": [
            "ui.status_banner('accError'"
        ],
    }
    for rel_path, snippets in expected_banners.items():
        source = (ROOT / rel_path).read_text(encoding="utf-8")
        for snippet in snippets:
            assert snippet in source, f"{rel_path} missing {snippet}"


def test_cluster_toasts_use_region_without_duplicate_live_roles():
    cluster_html = (ROOT / "omlx_web/templates/dashboard/_cluster.html").read_text(
        encoding="utf-8"
    )
    toast_block = re.search(
        r"<div[^>]*data-cluster-toasts[^>]*>.*?</template>\s*</div>",
        cluster_html,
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
    assert "window.omlxAnnounce(message, type === 'error' ? 'assertive' : 'polite')" in cluster_js
    assert cluster_js.count("window.omlxAnnounce(window.t('cluster.common.copied'), 'polite')") >= 2


def test_benchmark_progress_bars_and_milestones():
    class _ProgressBarParser(HTMLParser):
        def __init__(self):
            super().__init__()
            self.bars = []

        def handle_starttag(self, tag, attrs):
            attr_map = dict(attrs)
            if attr_map.get("role") == "progressbar":
                self.bars.append(attr_map)

    for rel_path in (
        "omlx_web/templates/dashboard/_bench.html",
        "omlx_web/templates/dashboard/_bench_context.html",
        "omlx_web/templates/dashboard/_bench_accuracy.html",
    ):
        parser = _ProgressBarParser()
        parser.feed((ROOT / rel_path).read_text(encoding="utf-8"))
        assert parser.bars, f"{rel_path} missing role=progressbar"
        attrs = parser.bars[0]
        assert attrs.get("aria-valuemin") == "0"
        assert attrs.get("aria-valuemax") == "100"
        assert ":aria-valuenow" in attrs
        assert "aria-label" in attrs

    dashboard_js = (ROOT / "omlx_web/static/js/dashboard.js").read_text(encoding="utf-8")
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
        "cluster.common.copied",
    ):
        assert f"window.omlxAnnounce(window.t('{key}'), 'polite')" in dashboard_js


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
    assert "window.omlxAnnounce(window.t('chat.status.starting'), 'polite')" in chat_html
    assert "window.omlxAnnounce(window.t('chat.status.completed'), 'polite')" in chat_html
    assert "window.omlxAnnounce(window.t('chat.status.stopped'), 'polite')" in chat_html
    assert "window.omlxAnnounce(error.message || 'Error', 'assertive')" in chat_html
    assert "window.omlxAnnounce(window.t('cluster.common.copied'), 'polite')" in chat_html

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


def test_shared_sort_macros_render_native_buttons():
    ui = (ROOT / "omlx_web/templates/components/ui.html").read_text(encoding="utf-8")
    models = (ROOT / "omlx_web/templates/dashboard/_models.html").read_text(
        encoding="utf-8"
    )
    settings = (ROOT / "omlx_web/templates/dashboard/_settings.html").read_text(
        encoding="utf-8"
    )

    assert ":aria-sort=" in ui
    assert 'macro sort_button(' in ui
    assert '<button type="button" @click="toggleTableSort(' in ui
    assert "{{ ui.sort_button('name'" in models
    assert "{{ ui.sort_button('type'" in models
    assert "{{ ui.sort_button('size'" in models
    assert not re.search(r"<div\b[^>]*toggleManagerSort", models)
    assert "{{ ui.sort_button(sort_col," in settings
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
    assert len(re.findall(r'<button type="button"[^>]*class="thinking-header"', chat)) == 4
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
    canvas = re.search(r'<canvas\b[^>]*class="theme-preview"[^>]*>', settings, re.DOTALL)
    assert canvas is not None
    assert 'aria-hidden="true"' in canvas.group(0)
    assert "tabindex" not in canvas.group(0)


# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the Playwright failure-artifact helper."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from playwright_helpers import ARTIFACT_DIR_ENV, traced_page


class _FakeTracing:
    def __init__(self) -> None:
        self.started_kwargs: list[dict[str, object]] = []
        self.stopped_paths: list[str | None] = []

    def start(self, **kwargs: object) -> None:
        self.started_kwargs.append(kwargs)

    def stop(self, *, path: str | None = None) -> None:
        self.stopped_paths.append(path)
        if path is not None:
            Path(path).write_bytes(b"PK\x03\x04fake-trace")


class _FakePage:
    def __init__(self) -> None:
        self.screenshots: list[tuple[str, bool]] = []
        self.closed = False

    def screenshot(self, *, path: str, full_page: bool = False) -> None:
        self.screenshots.append((path, full_page))
        Path(path).write_bytes(b"\x89PNG\r\n\x1a\nfake-png")

    def close(self) -> None:
        self.closed = True


class _FakeContext:
    def __init__(self) -> None:
        self.tracing = _FakeTracing()
        self.page = _FakePage()
        self.closed = False

    def new_page(self) -> _FakePage:
        return self.page

    def close(self) -> None:
        self.closed = True


class _FakeBrowser:
    def __init__(self) -> None:
        self.context_kwargs: list[dict[str, object]] = []
        self.contexts: list[_FakeContext] = []

    def new_context(self, **kwargs: object) -> _FakeContext:
        self.context_kwargs.append(kwargs)
        ctx = _FakeContext()
        self.contexts.append(ctx)
        return ctx


def test_traced_page_saves_screenshot_and_trace_on_exception(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    artifact_dir = tmp_path / "artifacts"
    monkeypatch.setenv(ARTIFACT_DIR_ENV, str(artifact_dir))
    browser = _FakeBrowser()

    with (
        pytest.raises(AssertionError, match="boom"),
        traced_page(
            browser,
            name="apps/omlx-web/tests/ui/test_demo.py::test_fail[dark]",
            viewport={"width": 1280, "height": 900},
        ) as page,
    ):
        assert page is browser.contexts[0].page
        raise AssertionError("boom")

    ctx = browser.contexts[0]
    assert browser.context_kwargs == [{"viewport": {"width": 1280, "height": 900}}]
    assert ctx.tracing.started_kwargs == [
        {"screenshots": True, "snapshots": True, "sources": True}
    ]
    assert len(ctx.page.screenshots) == 1
    shot_path, full_page = ctx.page.screenshots[0]
    assert full_page is True
    assert Path(shot_path).exists()
    assert len(ctx.tracing.stopped_paths) == 1
    trace_path = ctx.tracing.stopped_paths[0]
    assert trace_path is not None and Path(trace_path).exists()
    assert Path(shot_path).parent == artifact_dir
    assert Path(trace_path).parent == artifact_dir
    assert ctx.page.closed is True
    assert ctx.closed is True


def test_traced_page_discards_trace_on_pass(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    artifact_dir = tmp_path / "artifacts"
    monkeypatch.setenv(ARTIFACT_DIR_ENV, str(artifact_dir))
    browser = _FakeBrowser()

    with traced_page(browser, name="test_pass") as page:
        assert page is browser.contexts[0].page

    ctx = browser.contexts[0]
    assert ctx.tracing.started_kwargs == [
        {"screenshots": True, "snapshots": True, "sources": True}
    ]
    assert ctx.tracing.stopped_paths == [None]
    assert ctx.page.screenshots == []
    assert not artifact_dir.exists()
    assert ctx.page.closed is True
    assert ctx.closed is True


def test_traced_page_skips_tracing_when_env_unset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(ARTIFACT_DIR_ENV, raising=False)
    browser = _FakeBrowser()

    with (
        pytest.raises(RuntimeError, match="failure"),
        traced_page(browser, name="test_no_env"),
    ):
        raise RuntimeError("failure")

    ctx = browser.contexts[0]
    assert ctx.tracing.started_kwargs == []
    assert ctx.tracing.stopped_paths == []
    assert ctx.page.screenshots == []
    assert ctx.page.closed is True
    assert ctx.closed is True


def test_traced_page_saves_artifacts_when_fixture_test_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    artifact_dir = tmp_path / "fixture-artifacts"
    monkeypatch.setenv(ARTIFACT_DIR_ENV, str(artifact_dir))
    browser = _FakeBrowser()
    fake_request = SimpleNamespace(
        session=SimpleNamespace(testsfailed=0),
        node=SimpleNamespace(nodeid="test_admin_a11y_changes.py::test_keyboard"),
    )

    with traced_page(browser, request=fake_request):
        # Simulate pytest incrementing session.testsfailed during test call phase
        # before resuming fixture teardown without throwing into the generator.
        fake_request.session.testsfailed = 1

    ctx = browser.contexts[0]
    assert len(ctx.page.screenshots) == 1
    assert ctx.tracing.stopped_paths[0] is not None
    assert Path(ctx.tracing.stopped_paths[0]).exists()

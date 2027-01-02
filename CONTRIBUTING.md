# Contributing to GoMLX

GoMLX is a performance-focused fork of [jundot/omlx](https://github.com/jundot/omlx) for faster, smaller local AI inference on Apple Silicon (M1-M6, tuned for M5/M6 Metal 4 NAX). Thank you for contributing! Bug fixes, kernel optimizations, quantization improvements, model support, UI updates, and docs are all welcome.

## Project Goals

1. **Apple Silicon performance** - M5/M6 Metal 4 NAX kernels, avoiding unnecessary host-device GPU syncs, lazy imports, and O(1)/O(N) hot paths verified with real hardware benchmarks.
2. **SymBlock quantization & minimalism** - keep `omlx/sym_block_int.py` and `omlx/custom_kernels/quant_matmul/` as the primary quantization stack, delete dead code, and reuse shared helpers instead of duplicating logic.
3. **Property-based & formal safety** - add Hypothesis properties (`tests/property/`) for bug classes and Z3 proofs (`tests/formal/`) for core invariants.

## AI-Assisted Contributions

**AI PRs are very welcome!**

- **Double-check your work:** If **Anthropic/Claude models** helped author a PR or contribution, please double-check your work carefully (logic, edge cases, diffs, tests, and claims) before submitting.
- **Required for Claude models:** If you are using Claude models, you **MUST** open a pull request (do not push or commit directly to `main`), and you **MUST** state clearly in the pull request that it was **written by Claude** (use the `## AI Disclosure` section of the PR template).
- You remain responsible for every change you submit: understand what changed, explain it in review, and report what you actually tested and what remains untested.

## Getting Started

Requires Apple Silicon, macOS 15.0+ (macOS 26.2+ and full Xcode Metal Toolchain for M5 NAX kernels), and Python 3.11-3.13:

```bash
git clone https://github.com/<your-username>/GoMLX.git
cd GoMLX
git checkout -b fix/describe-the-change
make dev        # Editable install + dev tools + native kernels (or make dev-no-kernels)
make hooks      # Install pre-commit hooks
git config commit.template .gitmessage
```

See [docs/custom-kernels.md](docs/custom-kernels.md) for custom kernel layout and [docs/TESTING.md](docs/TESTING.md) for full test setup.

## Commit Message Template

Configure git to use the repo template:

```bash
git config commit.template .gitmessage
```

Follow this consistent format (defined in [.gitmessage](.gitmessage)):

```text
<type>(<scope>): <imperative summary, max 72 chars>

# Types: feat | fix | perf | refactor | test | docs | build | ci | chore
# Scope (optional): kernels, quant, cache, scheduler, server, cli, web, mac, tests, ci

Why this change is needed and what approach was taken:
- ...

Validation:
- Commands run (e.g., python -m pytest tests/...)
- Hardware / model (when applicable)

Refs / Fixes: #123
```

Example:

```text
fix(cache): avoid extra copy during SSD LRU eviction

Iterate with itertools.islice instead of materializing the full key list
on each eviction pass.

Validation:
- python -m pytest tests/test_paged_ssd_cache.py
- Apple M5 Pro 64 GB, Qwen4-35B-A3B-GoMLX-V4-4bpw

Fixes: #123
```

## Pull Request Body Template

GitHub pre-fills [.github/pull_request_template.md](.github/pull_request_template.md) for new PRs. Keep all section headings consistent:

```markdown
## TL;DR

<!-- 1-3 sentences summarizing what this PR changes and why. -->

## AI Disclosure

<!-- Check all that apply. If using Anthropic/Claude models, you MUST open a PR and clearly state that it was written by Claude. -->

- [ ] No AI was used
- [ ] Written by Claude (Anthropic) — double-checked before opening
- [ ] Assisted by Claude (Anthropic) — double-checked before opening
- [ ] Assisted by another AI tool (specify below)

<!-- Details (model/tool used and what was double-checked, or "None"): -->

## Summary

<!-- What problem does this solve, and why this approach? Link related issues/PRs. -->

## Changes

- <!-- Key change 1 -->
- <!-- Key change 2 -->

## Validation

<!-- Commands run, Mac chip/RAM, model, and what remains untested. -->

| Metric | Before (`main`) | After |
| --- | --- | --- |
| <!-- Optional for perf/size changes --> | | |

- Tests run:
- Hardware / model:
- Untested / limitations:

## Checklist

- [ ] I read [CONTRIBUTING.md](https://github.com/arnavprabhu/GoMLX/blob/main/CONTRIBUTING.md).
- [ ] I understand every change in this PR and can explain it in review.
- [ ] I double-checked my work (required if Anthropic/Claude models helped author this PR).
- [ ] I used the consistent commit message format (see `.gitmessage`).
- [ ] For UI or UX changes, I attached before and after screenshots.
```

## Checks & Testing

Run the checks relevant to your change before opening a PR:

```bash
make lint && make format-check && make typecheck && make check-guardrails
make pre-commit                        # Hygiene, workflow schema, shellcheck, and staged static/governance hooks
python -m pytest tests/test_<area>.py  # Affected tests
python -m pytest tests/formal/         # Z3 SMT proofs and live conformance
python -m pytest tests/property/       # Hypothesis property tests
python -m pytest                       # Default suite (excludes slow/integration)
```

Area-specific and CI parity checks (run when editing matching files; optional tools noted below may require extra local setup):

- **Native kernels (`omlx/custom_kernels/`):** run `make kernels && make test-kernels` (tag new non-NAX native extension tests with `@pytest.mark.native_kernel`, enforced by `tests/test_custom_kernel_ci.py`).
- **Web UI (`apps/omlx-web/`):** run `make web`, `make lint-js`, `make format-check-js`, `make test-web`, and `make test-web-py`, and attach before/after screenshots. For browser and accessibility parity, run `make test-web-browser` (requires one-time Playwright setup: `python3 -m pip install --group web-ui && python3 -m playwright install chromium`).
- **macOS app (`apps/omlx-mac/`):** run `make lint-swift`, `make format-check-swift`, and `make app`, and attach before/after screenshots. To run the macOS app XCTest suite locally with the same flags and `.xcresult` bundle as CI:

  ```bash
  rm -rf /tmp/oMLX.xcresult
  xcodebuild \
    -project apps/omlx-mac/oMLX.xcodeproj \
    -scheme oMLX \
    -configuration Debug \
    -destination 'platform=macOS,arch=arm64' \
    -clonedSourcePackagesDirPath apps/omlx-mac/build/SourcePackages \
    -onlyUsePackageVersionsFromResolvedFile \
    -testLanguage en \
    -testRegion US \
    -quiet \
    -resultBundlePath /tmp/oMLX.xcresult \
    CODE_SIGNING_ALLOWED=NO \
    test
  ```

  Inspect failures with `xcrun xcresulttool get build-results --path /tmp/oMLX.xcresult`, `xcrun xcresulttool get test-results summary --path /tmp/oMLX.xcresult`, or `python3 .github/scripts/summarize_xcresult.py --xcresult /tmp/oMLX.xcresult`.
- **Packaging & release metadata (`pyproject.toml`, `setup.py`, `RELEASE_VERSION`, etc.):** run `python scripts/check_packaging_parity.py` and `python scripts/check_release_version.py`.
- **Homebrew formula (`Formula/omlx.rb`):** run `ruby -c Formula/omlx.rb` (requires `ruby`).
- **CUDA helper Dockerfile (`apps/omlx-cuda-helper/`):** run `docker buildx build --check apps/omlx-cuda-helper` (requires Docker with `buildx`).
- **Shell scripts (`*.sh`):** run syntax and lint checks across tracked shell scripts (requires `shellcheck`):
  ```bash
  git ls-files -z '*.sh' | xargs -0 -n 1 bash -n
  git ls-files -z '*.sh' | xargs -0 shellcheck
  ```
- **Performance PRs:** include before/after numbers from `main` and your branch on the same Mac, model, and settings, plus the exact reproduction command.

## Scope & Upstream Notes

- Keep each PR focused on one problem or feature. For changes over 1,000 lines or a new subsystem from first-time contributors, open an issue or discussion first.
- GoMLX supports oQh format version 1 only; do not merge upstream `jundot/omlx` oQh v2 trellis commits or introduce `omlx/custom_kernels/trellis/`. When syncing upstream fixes, cherry-pick non-trellis commits onto `main`.
- Report security vulnerabilities privately following [SECURITY.md](SECURITY.md).

## Issue and PR Lifecycle

- `bug`, `planned`, and `has-pr` issues are never auto-closed. Other issues go `stale` after 60 days idle (closed 14 days later), and `needs-info` issues close after 14 days without reply.
- PRs without new commits close after 30 days (with conflicts or as drafts) or 60 days (otherwise), unless labeled `planned`.
- PRs opened without a `## TL;DR` section are closed with `needs-tldr` and reopen automatically once updated; PRs with required checklist boxes unticked are moved to draft.

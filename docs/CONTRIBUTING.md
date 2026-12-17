# Contributing to GoMLX

GoMLX is a performance-focused fork of [jundot/omlx](https://github.com/jundot/omlx). Thank you for contributing! Bug fixes, Apple Silicon / M5 NAX kernel optimizations, quantization improvements, model support, UI improvements, translations, and documentation are welcome.

## Engineering Priorities

GoMLX prioritizes:
1. **Apple Silicon performance** (M5/M6 Metal 4 NAX kernels, zero unnecessary host-device GPU syncs, fast lazy imports, O(1)/O(N) cache/scheduler/streaming hot paths, verified with real hardware benchmarks).
2. **Codebase minimalism** (deleting dead code, preferring thin monkey-patches over vendored forks, and reusing shared helpers in `omlx/patches/_shared_{metal,layers}.py`, `omlx/engine/base.py`, `omlx/eval/mc.py`, and `apps/omlx-web/omlx_web/templates/components/ui.html`).
3. **Property-based regression safety** (`tests/property/` Hypothesis suites and `RuleBasedStateMachine`s covering historical bug classes via `tests/property/bug_catalog_manifest.json`).
4. **Formal verification of core invariants** (`tests/formal/` Z3 SMT proofs and live conformance checks covering runtime, cache, memory, quantization, Metal kernels, and streaming state machines).

## Issues and Feature Requests

- Report GoMLX-specific bugs or kernel/quantization proposals in [GoMLX Issues](https://github.com/arnavprabhu/GoMLX/issues). Include your macOS version, Mac chip and RAM, model, steps to reproduce, and logs.
- For upstream oMLX questions and discussions, see [jundot/omlx Discussions](https://github.com/jundot/omlx/discussions).

## Getting Started

GoMLX requires Apple Silicon, macOS 15.0+ (macOS 26.2+ & Xcode Metal Toolchain for M5 NAX kernels), and Python 3.11–3.13. Fork the repository and create a branch from current `main`:

```bash
git clone https://github.com/<your-username>/GoMLX.git
cd GoMLX
git checkout -b fix/describe-the-change
make dev        # Editable install with dev tools and the native custom kernels
make hooks      # Install git pre-commit hooks from .pre-commit-config.yaml
```

`make dev` builds the native custom kernels, which needs full Xcode with the Metal toolchain. Use `make dev-no-kernels` on a machine without it. Both development targets require pip 25.1+ to install the PEP 735 `dev` dependency group. See [Custom kernels](custom-kernels.md) for how the kernels are laid out and how to add one.

See [Development](../README.md#development) for the other `make` targets and app builds, and [installation instructions](../README.md#from-source) for native kernel requirements.

## Keep Changes Focused

- Check existing issues and PRs first. Discuss large features, new dependencies, and changes to default behavior before starting a substantial implementation.
- If you haven't had a PR merged here before, open an issue or discussion before sending a PR with over 1,000 changed lines or a new subsystem, so I can check the approach before you put in the work. I move such PRs to draft until that discussion happens.
- Keep each PR focused on one problem or coherent feature. Include the settings, API, and UI integration it needs, but separate unrelated changes. For stacked PRs, explain the dependency and merge order.
- Fix the underlying problem and reuse existing code paths. Preserve supported behavior; explain any compatibility changes or performance tradeoffs.
- Format the lines you change with Black and follow the Ruff and Mypy configuration. Run `make lint`, `make format-check`, `make typecheck`, and `make check-guardrails` (or pass `FILES="path/to/file.py"` for targeted full-file static checks) to match the diff-scoped CI gate. Keep unrelated formatting and development artifacts out of the diff. Preserve third-party license notices and use Apache-2.0 SPDX headers for new original code. After installing the pinned dev tools with `make dev` or `make dev-no-kernels`, run `make hooks` once so `git commit` runs diff-scoped Ruff, Black, Mypy, and governance guardrails on staged changes automatically (full checks on newly added Python files, modified lines only on existing files). Run `pre-commit run` to check staged files manually or `make pre-commit` (`pre-commit run --all-files`) to run all hooks. CI also enforces the diff-scoped hygiene and workflow schema hooks from `.pre-commit-config.yaml` on changed files; to run the same check locally against `origin/main`, run `SKIP=gomlx-static-checks,gomlx-governance-guardrails,omlx-web-i18n,omlx-web-css pre-commit run --from-ref origin/main --to-ref HEAD --show-diff-on-failure`.
- GoMLX keeps SymBlock (`omlx/sym_block_int.py` and `omlx/custom_kernels/quant_matmul/`) as its primary quantization stack and supports oQh format version 1 only. Do not merge upstream `jundot/omlx` oQh v2 trellis commits (`d9ee525c`, `1179a5a5`, `337b3d96`, `2797855e`, `58f6304d`) or introduce `omlx/custom_kernels/trellis/`. When syncing upstream `jundot/omlx` fixes, cherry-pick individual non-trellis commits onto GoMLX `main` (skipping the excluded oQh v2 commits) and run `python -m pytest tests/test_oqh.py`.

## Test Your Change

For bug fixes, provide a reproduction and a regression test where practical. The test should fail before the fix and pass afterward through the affected production code, rather than a copy of the implementation inside the test.

Run the relevant tests, then the default suite for code changes:

```bash
python -m pytest tests/test_config.py  # Replace with the affected test files
python -m pytest tests/formal/         # Z3 SMT invariant proofs and live conformance
python -m pytest tests/property/       # Hypothesis property tests and bug-catalog coverage
python -m pytest                       # Excludes slow and integration tests
```

See [TESTING.md](TESTING.md) for additional checks (including `z3-solver`, `hypothesis`, and `pytest-asyncio` setup). For inference or cache changes, include a representative real-model check when possible, covering affected features such as prefix reuse, streaming, or concurrent requests. State what you ran and what remains untested; CI or mocked tests do not replace hardware validation.

UI and UX changes, in the admin dashboard or the macOS app, must include before and after screenshots of the actual screen in the PR description. Use a short screen recording when the change is about interaction. UI PRs are reviewed once screenshots are attached. Run relevant JavaScript tests and build the macOS app (`make app`) when those components change. The web UI lives in `apps/omlx-web/omlx_web/` and its tests in `apps/omlx-web/tests/`. After editing its templates, JavaScript, or translation keys (`apps/omlx-web/omlx_web/i18n/en.json` is the source), rebuild the CSS and normalize the catalogs:

```bash
make web
```

Use the existing translation catalogs and preserve placeholders.

## Performance PRs

Include a before-and-after benchmark against the relevant implementation on `main`, using the same hardware, model, input, and settings. Provide:

- **Setup:** commit IDs, Mac chip/RAM, model and quantization, input/output lengths, and relevant sampling, concurrency, cache, and acceleration settings.
- **Results:** relevant throughput, time to first token, and memory measurements, including regressions or tradeoffs. State the run count and warm-up/cache conditions.
- **Reproduction:** commands or a small harness. Verify that the changed path runs and rebuild native kernels when they change.
- **Correctness:** appropriate output or quality checks when numerical behavior changes. A speedup alone is not enough; exact token equality is not required for every optimization.

Hardware-specific improvements are welcome. If you cannot run representative benchmarks, explain the limitation and what you verified. Keep concise results in the PR description; link or attach large logs and one-off experiment files instead of committing them.

## AI-Assisted Contributions

AI-assisted contributions are welcome. You are responsible for the change however it was produced: understand it, be able to explain it in review, and show how you validated it.

The one part you write yourself is the TL;DR at the top of the PR. Write 1 to 3 sentences in any language. An AI may translate it into English and do nothing else to it. I close PRs without review when the TL;DR is missing, empty or written by an AI. The code rules in [AGENTS.md](../AGENTS.md) apply to every change, however it was written.

## Submit for Review

Describe the problem, your approach, related issues, and validation results. Update documentation for user-facing changes. Keep unfinished work in Draft; mark it ready when you want review, or ask a specific question for early feedback.

Address review comments or explain your disagreement, then request another review. After resolving conflicts, preserve fixes already on `main` and rerun relevant checks. CI must pass before merge.

GoMLX is maintained independently and PRs are normally squash-merged. Review timing depends on scope and the validation needed; focused, reproducible changes help reviews move faster.

For suspected vulnerabilities, follow [SECURITY.md](../SECURITY.md) and report privately.

## Issue and PR Lifecycle

I use labels and scheduled automation to keep the tracker focused on reports and PRs I can act on.

- `bug` marks a confirmed bug. Issues labeled `bug` or `planned`, and issues linked to an open PR (`has-pr`), are never closed automatically.
- Issues without activity for 60 days get the `stale` label and are closed 14 days later. Any new comment removes the label.
- When I ask for more information, I add `needs-info`. A reply from the reporter removes it. If there is no reply within 14 days, the issue is closed.
- When a new release line ships, issues whose last activity was before the previous line's first release are closed with the `outdated` label. For example, when 0.8.0 ships, issues last active before 0.7.0 are closed.
- PRs are closed when they have merge conflicts and no new commits for 30 days, have no new commits for 60 days, or are drafts with no new commits for 30 days. PRs labeled `planned` are exempt.
- A PR opened without its TL;DR, or without the box that says you wrote it, is closed with the `needs-tldr` label. Fix the description and it reopens automatically. A PR with the other checklist boxes unticked is moved to draft.

Closing is not a judgment on the work. If a closed issue still happens on the latest release, open a new issue and link the old one. To continue a closed PR, rebase on current `main` and open a new PR.

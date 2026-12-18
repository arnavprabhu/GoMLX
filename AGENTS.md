# Instructions for GoMLX

These rules are for coding agents that work in this repository (GoMLX, a performance-focused fork of `jundot/omlx`). The guide for people is [docs/CONTRIBUTING.md](docs/CONTRIBUTING.md). Read it before you open a pull request.

These rules apply to the lines you add or change. Older code in this repository does not always follow them, and it is not a model to copy.

## Goals and Priorities

Every change in GoMLX should advance four core engineering priorities:

1. **Performance first on Apple Silicon (M5/M6 Metal 4 NAX & unified memory)**
   - Eliminate host-device GPU syncs (`mx.eval`, `.item()`) inside per-layer, per-token, or per-slice hot loops; mirror small scalar metadata on the host when safe (e.g. `_left_padding_host`, `_offset_host`).
   - Keep cold imports fast via PEP 562 `__getattr__` or explicit lazy loaders for heavy packages (`mlx_vlm`, `mlx_audio`, `torch`, `transformers`, `turboquant_kv`).
   - Keep hot CPU paths O(1) or O(N): avoid O(N^2) prefix slicing, avoid full-key copies for LRU slices (`itertools.islice`), avoid per-token Pydantic roundtrips on SSE streams (while keeping monkeypatch fallback hooks), parse model configs once per model, and use `os.scandir` over recursive globs.
   - Verify Metal/NAX dispatch thresholds against stock MLX on real hardware so custom kernels never regress smaller shapes (see `m5_gather_qmm` crossover).
   - Measure before and after on the same Mac, model, and settings; do not ship speculative perf changes without numbers.

2. **Codebase minimalism and anti-bloat**
   - Prefer deleting dead code, collapsing vendored forks into thin monkey-patches against pinned `mlx-lm`/`mlx-vlm`, and extracting shared abstractions over adding copy-pasted code.
   - Reuse the shared modules that already exist instead of duplicating logic:
     - `omlx/patches/_shared_metal.py` (shared MSL header loading and Metal kernel builders)
     - `omlx/patches/_shared_layers.py` (shared model patch/adapter/MoE/sparse helpers)
     - `omlx/engine/base.py` (`_BatchedEngineBase` shared by `BatchedEngine` and `VLMBatchedEngine`)
     - `omlx/eval/mc.py` and `omlx/eval/sandbox.py` (shared evaluation runners and sandbox)
     - `omlx/admin/_bench_shared.py` and table-driven settings/downloader helpers in `omlx/admin/`
     - `apps/omlx-cuda-helper/omlx_cuda_helper/families/{_stage_base,_kernel_base}.py`
     - Jinja macros in `apps/omlx-web/omlx_web/templates/components/ui.html`
   - When refactoring methods on large classes (`Scheduler`, `_BatchedEngineBase`), preserve compatibility with unit-test stubs (`SimpleNamespace`/`MagicMock`) by invoking internal helpers via the class (`Scheduler._helper(self, ...)`) where tests call unbound methods directly.

3. **Property-based regression coverage (`tests/property/`)**
   - Turn bugs into universal **Hypothesis** properties or `RuleBasedStateMachine` invariants under `tests/property/` against real production code, not just single hardcoded inputs.
   - Keep `tests/property/bug_catalog_manifest.json` and `tests/property/test_catalog_coverage.py` at 100% coverage (0 unmapped bug-fix commits, 0 `xfail`s). Fix any real bug Hypothesis uncovers rather than weakening the property.

4. **Formal verification of implicit invariants (`tests/formal/`)**
   - Encode critical invariants (bit-packing bijectivity, FWHT involution, kernel/threadgroup bounds, memory watermarks and ceilings, cache refcount/budget conservation, scheduler admission/fairness, layer sharding, streaming and stop-sequence state machines) as **Z3 SMT proofs** in `tests/formal/test_formal_runtime_invariants.py` and `tests/formal/test_formal_math_api_invariants.py`.
   - Pair every discovered counterexample with a live conformance test in `tests/formal/test_formal_live_conformance.py` that runs the Z3-synthesized input against real production Python and rebuilt Metal kernels, fix the root cause, and prove the post-fix model `unsat`.

5. **Workspace and disk hygiene**
   - Disk space is a premium resource. Clean up dead/old/merged files, stray test artifacts (such as leaked `MagicMock/` directories), temporary CMake build trees (`build/temp.*`, keeping runtime `.so`/`.metallib` artifacts), and temporary scratch files as you go.
   - For parallel agent work, prefer strictly disjoint file ownership on the shared checkout instead of creating multiple full git worktrees. If a temporary worktree or branch is needed, merge and delete it immediately once done. Never touch unrelated unmerged user worktrees.

## Commands

- `make dev` installs the server, the web UI, the pinned dev/test tools (`--group dev`, including `ruff`, `black`, `mypy`, and `pre-commit`), and the pinned grammar packages (`--no-deps`), then builds the native custom kernels. On a Mac without full Xcode, use `make dev-no-kernels`. To match CI without extra dev tools, run `python -m pip install -e ".[mcp]" --group test` and install `[project.optional-dependencies].grammar` with `--no-deps`.
- `make hooks` installs the git pre-commit hooks from `.pre-commit-config.yaml` (run once after `make dev` or `make dev-no-kernels`, which provide the pinned `ruff`, `black`, and `mypy` executables used by the local hooks). On Python commits, hooks run diff-scoped `scripts/check_static.py --check all --staged` and `.github/scripts/check_guardrails.py --staged --skip-tools` against staged changes only (checking newly added Python files in full and modified lines in existing files without reformatting untouched legacy lines). Run `pre-commit run` to check staged files manually or `make pre-commit` (`pre-commit run --all-files`) to run all hooks (Python hooks still inspect staged changes only). CI's `lint` job runs the eight remote hygiene and workflow schema hooks from `.pre-commit-config.yaml` on changed files for pull requests and pushes (and runs `check-github-workflows` across all `.github/workflows/*.yml` files on scheduled and manual runs); run the exact same diff-scoped check locally with `SKIP=gomlx-static-checks,gomlx-governance-guardrails,omlx-web-i18n,omlx-web-css pre-commit run --from-ref origin/main --to-ref HEAD --show-diff-on-failure`.
- After editing C++/Metal/header files under `omlx/custom_kernels/`, rebuild and verify the native extensions with the same flow used by CI: run `make kernels` and `make test-kernels` (which runs `scripts/verify_custom_kernels.py`, the exact CI native pytest suite with `-m "not slow and not integration" -n 3 --dist loadgroup --no-loadscope-reorder --junitxml=custom-kernels-test-results.xml`, and `scripts/verify_custom_kernels.py --property-junit custom-kernels-test-results.xml`), then remove intermediate `build/temp.*` directories while keeping built `.so`/`.metallib` binaries.
- `python -m pytest tests/test_<area>.py` runs the tests for the code you changed. Run those first, then `python -m pytest tests/formal/`, `python -m pytest tests/property/`, and `python -m pytest`. The default run skips tests marked `slow` and `integration` and discovers all four directories in `pytest.ini`. Full verification requires the `test` group (`pytest-asyncio`, `hypothesis`, `z3-solver`), optional `mcp`, and the `--no-deps` grammar pins (installed by `make dev-no-kernels` or the CI commands above). In CI, the Linux `formal` job runs `python -m pytest -o addopts="" --noconftest -v tests/formal --ignore=tests/formal/test_formal_live_conformance.py`, the Linux `web-ui` job runs `make test-web-py`, and the macOS `test` job runs `python -m pytest -m "not slow and not integration" --ignore=apps/omlx-web/tests --ignore=tests/formal/test_formal_math_api_invariants.py --ignore=tests/formal/test_formal_registry_coverage.py --ignore=tests/formal/test_formal_runtime_invariants.py --ignore=tests/formal/test_formal_speculative_invariants.py -n 3 --dist loadgroup --no-loadscope-reorder --durations=50 --junitxml=test-results.xml`.
- `make lint`, `make format-check`, `make typecheck`, and `make check-guardrails` run the diff-scoped Ruff, Black, Mypy, and governance guardrail checks enforced by CI (checking newly added Python files in full and modified lines in existing files). Pass `FILES="path/to/file.py"` to `lint`/`format-check`/`typecheck` to check specific files in full, or `BASE=<ref>` to override the git diff base.
- `ruby -c Formula/omlx.rb` validates Homebrew formula Ruby syntax locally (matching the check run in CI and the release formula-update workflow).
- `make web` rebuilds the web UI CSS, normalizes the translation files, and populates the verified Tailwind CLI cache used by `omlx-web-css`. Run it after you edit a template, JavaScript or `apps/omlx-web/omlx_web/i18n/en.json`. Run `python apps/omlx-web/build_css.py --check` to verify Tailwind CSS freshness locally without modifying files.
- `make test-web` runs the web UI JavaScript tests (`node --test` in `apps/omlx-web/tests`).
- `make test-web-py` runs the non-integration web UI Python test suite (`apps/omlx-web/tests`) matching the Linux `web-ui` CI job.
- `make test-web-browser` runs the web UI Playwright browser integration suite (`apps/omlx-web/tests/test_admin_a11y_changes.py`, `apps/omlx-web/tests/test_feedback_and_chat_errors.py`, and `apps/omlx-web/tests/ui/test_target_size_and_reflow.py`) matching the `web-ui-browser` CI job. Install its dependencies once with `python -m pip install --group web-ui && python -m playwright install chromium` (on Linux, use `python -m playwright install --with-deps chromium`).
- `make app` builds the macOS app locally using the tracked SwiftPM lockfile (`apps/omlx-mac/oMLX.xcodeproj/project.xcworkspace/xcshareddata/swiftpm/Package.resolved`). Run it when you change `apps/omlx-mac/`. Release DMGs are built and attested automatically by `.github/workflows/build-dmg.yml` on GitHub Releases and `workflow_dispatch`.
- To run the locked macOS app tests locally matching CI: `xcodebuild -project apps/omlx-mac/oMLX.xcodeproj -scheme oMLX -configuration Debug -destination 'platform=macOS,arch=arm64' -clonedSourcePackagesDirPath apps/omlx-mac/build/SourcePackages -onlyUsePackageVersionsFromResolvedFile -testLanguage en -testRegion US CODE_SIGNING_ALLOWED=NO test`.
- To intentionally refresh `Package.resolved` within the version ranges in `apps/omlx-mac/oMLX.xcodeproj/project.pbxproj`, run `apps/omlx-mac/Scripts/build.sh --refresh-spm` (or remove `Package.resolved` and run `xcodebuild -resolvePackageDependencies -project apps/omlx-mac/oMLX.xcodeproj -scheme oMLX -clonedSourcePackagesDirPath apps/omlx-mac/build/SourcePackages`), review the diff in `Package.resolved`, and commit the updated lockfile.
- `docker buildx build --check apps/omlx-cuda-helper`, `bash -n apps/omlx-cuda-helper/mlx-build/*.sh`, and `shellcheck apps/omlx-cuda-helper/mlx-build/*.sh` validate the CUDA helper Dockerfile and build scripts locally (matching the CI `lint` job); `docker buildx build --platform linux/amd64 --build-arg CMAKE_BUILD_PARALLEL_LEVEL=2 -t omlx-cuda-helper apps/omlx-cuda-helper` builds the CUDA helper container locally (use `--platform linux/arm64` on arm64 hosts such as Apple silicon or DGX Spark).
- `python scripts/check_packaging_parity.py` verifies that wheel and macOS packaging pins stay derived from `pyproject.toml`, that `packaging/build.py` renders `_venvstacks_resolved.toml` cleanly, and that `mlx-base` PyPI requirements resolve for `macosx_arm64` Python 3.11 under `[tool.uv].exclude-newer` in `packaging/venvstacks.toml` (enforced in CI on pull requests; requires `uv` on `PATH` and network access). Pass `--offline` to run only the local parity, template rendering, and cutoff syntax checks without invoking `uv`.
- `python packaging/build.py --verify-bundle apps/omlx-mac/build/Stage/oMLX.app` verifies that a locally staged `oMLX.app` bundle (or `site-packages` directory) contains non-empty post-export packages (`mlx_audio`, `paroquant`, `xgrammar`, `tvm_ffi`, `en_core_web_sm`), the matching `xgrammar` sentinel, and zero surviving `torch` artifacts.
- `python scripts/check_release_version.py --tag v<version>` verifies that a release tag matches `omlx/_version.py` (omit `--tag` to validate that `omlx/_version.py` is parseable, or pass `--wheel <path>` / `--info-plist <path>` to verify built artifact versions; enforced in release workflows and tested in CI).

## Layout

- `omlx/` is the server package. It runs without `apps/` and then serves the API only.
- `omlx/sym_block_int.py`, `omlx/affine4.py`, `omlx/turboquant_kv.py`, `omlx/oq.py`, and `omlx/custom_kernels/` hold GoMLX quantization formats and native C++/Metal/NAX kernels. GoMLX SymBlock (`omlx/sym_block_int.py` and `omlx/custom_kernels/quant_matmul/`) is the primary quantization stack.
- `omlx/oqh/` supports oQh format version 1 (`FORMAT_VERSION = 1`) only. Upstream `jundot/omlx` oQh v2 trellis commits (`d9ee525c`, `1179a5a5`, `337b3d96`, `2797855e`, `58f6304d`, `19338430`, `9e339e05`, `11abaca8`, `7adb28e7`) and `omlx/custom_kernels/trellis/` are intentionally excluded. Future upstream syncs must cherry-pick non-trellis commits onto GoMLX `main` rather than merging oQh v2 trellis changes.
- `omlx/patches/` holds runtime patches for the pinned `mlx-lm` and `mlx-vlm` (shared kernel and layer helpers live in `_shared_metal.py` and `_shared_layers.py`). Prefer thin monkey-patches over vendored file forks.
- `apps/omlx-web/` is the web UI. It reaches the server only through the admin API.
- `apps/omlx-mac/` is the SwiftUI app. It starts the server as a subprocess and uses the same admin API.
- `apps/omlx-cuda-helper/` is the CUDA prefill helper package (shared family bases live in `families/_stage_base.py` and `families/_kernel_base.py`).
- `tests/formal/` holds Z3 SMT formal invariant proofs and live conformance checks.
- `tests/property/` holds Hypothesis property-based tests, stateful machines, and `bug_catalog_manifest.json` mapping historical bug-fix commits to property tests.

## Before you write code

- Read the callers and the tests of the code you change before you edit it.
- Find the cause first. Fix the place where the behavior first goes wrong, not the place where the symptom shows.
- Do not ship a fix for a cause you have not confirmed. A change that might help does not belong in the diff.
- Make the smallest change that fixes the cause. Reuse the code path that already exists.
- Do not fix a bug by turning a feature off, skipping it for one model, or adding a switch that disables it.
- Do not fix a bug by tuning a constant, such as a chunk size, a retry count, a timeout or a buffer size, unless you have confirmed that the constant is the cause.
- Do not add a setting, a fallback, a retry or a cooldown as extra defense around a fix. Do not add a guard for a state that cannot occur.
- Do not add an `OMLX_*` environment variable that switches behavior. If the user needs a toggle, make it a setting with an entry in the settings UI.
- Do not rewrite a hot path for a small gain.
- Do not remove an existing recovery or fallback branch before you read the commit that added it.
- Do not mix unrelated cleanup into the change.
- CONTRIBUTING.md asks for an issue or a discussion before a change over 1,000 lines or a new subsystem. Tell the user before you start one.

## Comments

- Do not add a comment that restates the code or explains your change. Keep a comment only for behavior that an external dependency forces, or for an invariant the code cannot check. Keep it to one or two lines.
- The comments already in a file are not a model to copy. Match the file in naming and idiom, not in comment density.
- Do not write "do not remove" or "keep in sync" in a comment. Enforce that constraint with a test or an assert.
- Do not mention the conversation, the request or the review in code, names or messages.
- Add a docstring only to a public function or class.
- Use ASCII punctuation in comments and docstrings.

## Code

- Put normal imports at the top of the file (with optional dependencies inside `try` and `except ImportError`). For heavy startup-sensitive modules (`mlx_vlm`, `mlx_audio`, `torch`, `transformers`, `turboquant_kv`), use PEP 562 module `__getattr__` or explicit lazy loaders so cold imports stay fast.
- Validate input where it enters, such as an API request, a config file or the CLI. Inside, do not check again. Write no `None` check, `hasattr` or `getattr` default for a value the caller always sets.
- Do not catch an exception to hide it. Write no `except: pass`, and no `except Exception` around code that cannot raise.
- Do not use `# noqa`, `# ruff: noqa`, `# type: ignore`, `# pyright: ignore`, `# fmt: off`, `# fmt: skip`, `cast` or `Any` to get a line you wrote past the linter, formatter, or type checker. Fix the line.
- Return early instead of nesting.
- Do not add a wrapper with one caller, a helper that only forwards a call, or a second copy of a helper that exists.
- When you replace an internal function, move its callers and delete the old one. Leave no compatibility layer and no parallel old and new path.
- Keep one rule or value in one place.
- Leave no `TODO` or `FIXME` marker, commented-out code, unused import, debug print or scratch file in the diff.
- Do not reformat lines you did not change.
- Do not copy code or text from another project unless its license allows it. Keep the license notice and add the source to an Acknowledgements section in the pull request.

## Tests

- A bug fix gets a regression test (and, where it represents a general invariant or historical failure class, a Hypothesis property test in `tests/property/` and/or a Z3 proof + live conformance check in `tests/formal/`). It fails without the fix and passes with it.
- Put the test in the existing test file for that code, and reuse its fixtures and helpers. Do not create a test file when one already covers the module.
- Assert what a caller can observe, with the exact value. Do not assert only that something is set or was called, and do not copy the implementation into the test.
- Do not add tests for trivial behavior, or several cases that check the same thing.
- Do not skip, loosen or delete an existing test to make your change pass. Do not add `sleep` or retries.
- A bug fix that has to rework the test harness or restructure how modules import each other is too big. Look for a smaller one.

## Pull requests

- Search open pull requests for the same fix before you start. If one exists, tell the user and stop.
- Keep one problem in one pull request.
- A performance change needs numbers from `main` and from the change, on the same Mac, model and settings.
- A UI change needs before and after screenshots of the real screen.
- Do not commit work logs, personal test notes or benchmark scripts.

## Pull request text

Start the description from `.github/pull_request_template.md` and keep its headings.

The first section, `TL;DR`, belongs to the user.

- Never write this section.
- Never suggest wording for it, draft it for the user to edit, or rewrite what the user wrote.
- Never fill it from the diff, the commits or the rest of the description.
- You may translate the user's text into English, sentence for sentence. Add nothing and drop nothing. If the user wrote it in English, paste it unchanged.
- If the user gives you no text for this section, do not open the pull request.
- Never tick a box in the checklist. The user ticks them.

The maintainer closes a pull request without review when this section is missing, empty or written by an AI.

You may write the other sections. Under Validation, list what was run, with the Mac and the model, and what remains untested. Leave out test counts, lint results and CI status. Put numbers in a table and add no diagram.

### Examples

User: Open the PR for me.
Agent: I need your TL;DR first. Write one to three sentences on what this change fixes and why. Any language works, and I can translate it. This project does not accept an AI-written TL;DR.

User: Just write the TL;DR, I will check it.
Agent: I cannot write or suggest that section. Tell me in your own words and I will put your text in.

User: 캐시 히트인데 TTFT가 두 배로 늘어나는 문제를 고쳤습니다.
Agent: Here is your text in English, sentence for sentence. "I fixed the problem where TTFT doubles on a cache hit." I added nothing.

User: Make my TL;DR sound better.
Agent: I cannot edit that section. I can translate it as written, or you can change it yourself.

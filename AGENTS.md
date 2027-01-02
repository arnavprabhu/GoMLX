# GoMLX

GoMLX is a performance-focused fork of `jundot/omlx` for faster, smaller local AI inference on Apple Silicon (M1-M6, tuned for M5/M6 Metal 4 NAX). Its goals are:

1. **Performance first** - custom Metal 4 NAX kernels, zero unnecessary GPU syncs, fast lazy imports, and benchmark-backed changes.
2. **SymBlock quantization & minimalism** - compact, high-quality quantization (`omlx/sym_block_int.py`, `omlx/custom_kernels/quant_matmul/`), deleting dead code, and reusing shared helpers.
3. **Reliability** - Hypothesis property tests (`tests/property/`) and Z3 formal invariant proofs (`tests/formal/`).

## Rules for Claude / Anthropic Models

- If you are using **Claude / Anthropic** models to make changes, you **MUST** open a pull request (do not push or commit directly to `main`).
- You **MUST** state clearly in the pull request that it was **written by Claude**.
- Double-check all changes, edge cases, and validation claims before opening the PR.

## Local Verification

Run the relevant checks locally before committing or opening a PR:

```bash
make lint && make format-check && make typecheck && make check-guardrails
make pre-commit
python -m pytest tests/test_<area>.py  # Affected tests
python -m pytest tests/formal/         # Z3 SMT proofs and live conformance
python -m pytest tests/property/       # Hypothesis property tests
```

For Swift changes under `apps/omlx-mac/`, also run `make lint-swift && make format-check-swift` (uses `scripts/check_swift.py` with `.swiftlint.yml` and `.swift-format` matching macOS CI). See the [Checks & Testing](CONTRIBUTING.md#checks--testing) section in `CONTRIBUTING.md` for area-specific checks (native kernels, Web UI, macOS app) and full CI parity commands.

## Local Secret Scanning (Gitleaks)

Before committing or opening a PR, run the SHA-pinned Gitleaks pre-commit hook locally to catch accidental API keys, certificates, or credentials:

```bash
pre-commit run gitleaks              # Scan staged changes (also runs automatically on git commit)
pre-commit run gitleaks --all-files  # Scan all tracked files across the repository
```

- Do **not** skip `gitleaks` (`SKIP=gitleaks`) to bypass a finding.
- For synthetic test keys or benign placeholders, either add a narrowly scoped `condition = "AND"` entry (matching both file path and regex) in `.gitleaks.toml` or append an inline `# gitleaks:allow` comment on the specific line.

## Web UI Browser Tests

To run the Playwright browser integration suite locally (matching the `web-ui-browser` CI job):

```bash
# One-time setup
python3 -m pip install --group web-ui
python3 -m playwright install chromium

# Run browser tests
make test-web-browser

# Optional: save full-page failure screenshots and Playwright trace zips locally
OMLX_PW_ARTIFACT_DIR=/tmp/web-ui-browser-artifacts make test-web-browser
```

## Workflow Linting

When modifying `.github/workflows/*.yml`, run both semantic and schema workflow checks locally (requires `pre-commit` and `shellcheck` on `PATH`):

```bash
pre-commit run actionlint --all-files
pre-commit run check-github-workflows --all-files
python3 .github/scripts/check_guardrails.py
```

## Templates & Guidelines

- Contribution guide: [CONTRIBUTING.md](CONTRIBUTING.md)
- PR body template: [.github/pull_request_template.md](.github/pull_request_template.md)
- Commit message template: [.gitmessage](.gitmessage)

## Formal Verification

Run the formal registry gate and Z3 proof suite locally with the same flags as CI:

```bash
python -m pytest -o addopts="" --noconftest -v --timeout=60 --durations=25 --junitxml=formal-test-results.xml tests/formal --ignore=tests/formal/test_formal_live_conformance.py
```

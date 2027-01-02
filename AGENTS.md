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

See the [Checks & Testing](CONTRIBUTING.md#checks--testing) section in `CONTRIBUTING.md` for area-specific checks (native kernels, Web UI, macOS app) and full CI parity commands.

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

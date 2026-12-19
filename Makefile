# Developer shortcuts. The server itself builds with plain pip and needs none of these.
PYTHON ?= python3
# setuptools, cmake, and nanobind pins from [build-system]; the kernels must use MLX's nanobind.
KERNEL_BUILD_DEPS = $(shell $(PYTHON) -c "import tomllib; \
	reqs = tomllib.load(open('pyproject.toml', 'rb'))['build-system']['requires']; \
	print(' '.join(repr(r) for r in reqs if r.startswith(('setuptools', 'cmake', 'nanobind'))))")
# Grammar pins from [project.optional-dependencies].grammar; installed --no-deps to avoid pulling torch.
GRAMMAR_DEPS = $(shell $(PYTHON) -c "import tomllib; \
	reqs = tomllib.load(open('pyproject.toml', 'rb'))['project']['optional-dependencies']['grammar']; \
	print(' '.join(repr(r) for r in reqs))")

.PHONY: install install-no-kernels mcp dev dev-no-kernels hooks pre-commit kernels test-kernels clean-kernels lint format-check typecheck lint-js format-check-js web test-web test-web-browser app check-guardrails

# Editable install of the server and the web UI, then the native custom kernels.
install: install-no-kernels
	$(MAKE) kernels

# Editable install without the kernels, for machines without full Xcode. The affected
# model families then fall back to much slower generic paths.
install-no-kernels:
	$(PYTHON) -m pip install -e .

# Add MCP (Model Context Protocol) support to the editable install.
mcp:
	$(PYTHON) -m pip install -e ".[mcp]"

# Same as install, with dev tools (requires pip 25.1+ for dependency groups).
dev: dev-no-kernels
	$(MAKE) kernels

dev-no-kernels:
	$(PYTHON) -m pip install -e . --group dev
	$(PYTHON) -m pip install --no-deps $(GRAMMAR_DEPS)

# Install diff-scoped git pre-commit hooks from .pre-commit-config.yaml
# (requires dev tools from make dev or make dev-no-kernels).
hooks:
	$(PYTHON) -m pre_commit install

# Run pre-commit hooks across the repository (Python static and governance hooks
# check staged changes only via scripts/check_static.py and .github/scripts/check_guardrails.py).
pre-commit:
	$(PYTHON) -m pre_commit run --all-files

# Rebuild every native custom kernel in place from scratch, then check that each one loads.
# Needs full Xcode for the Metal compiler.
kernels: clean-kernels
	$(PYTHON) -m pip install --quiet $(KERNEL_BUILD_DEPS)
	OMLX_WITH_CUSTOM_KERNEL=1 $(PYTHON) setup.py build_ext --inplace --force
	$(PYTHON) -c "from omlx.custom_kernels import native_kernel_status; \
	failed = {k: v['import_error'] for k, v in native_kernel_status().items() if not v['available']}; \
	print(failed or 'All native custom kernels are available.'); raise SystemExit(1 if failed else 0)"

# Verify compiled native custom kernels and run the CI native kernel test suite.
test-kernels:
	$(PYTHON) scripts/verify_custom_kernels.py
	$(PYTHON) -m pytest -m "not slow and not integration" -n 3 --dist loadgroup --no-loadscope-reorder \
		--junitxml=custom-kernels-test-results.xml \
		tests/test_custom_kernel_abi_probe.py \
		tests/test_custom_kernel_import_warning.py \
		tests/test_oqh.py \
		tests/formal/test_formal_live_conformance.py \
		tests/test_sym_block_int.py \
		tests/test_decode_fast_sdpa.py \
		tests/test_qwen4_qsa_native_indexer.py \
		tests/test_qwen4_qsa_native_topk.py \
		tests/test_qwen4_qsa_sparse_gqa.py \
		tests/test_dsa_indexer_scores_mma.py \
		tests/test_deepseek_v41_native_attention.py \
		tests/property/test_prop_quantization_and_kernels.py
	$(PYTHON) scripts/verify_custom_kernels.py --property-junit custom-kernels-test-results.xml

# Delete compiled custom kernels and their CMake build trees.
clean-kernels:
	rm -f omlx/custom_kernels/*/*.so omlx/custom_kernels/*/*.dylib omlx/custom_kernels/*/*.metallib
	rm -rf build/temp.*/omlx.custom_kernels.* build/lib*/omlx/custom_kernels

# Diff-scoped static checks matching CI. Pass FILES="path ..." for full checks on specific files,
# or BASE=<ref> to override the git diff base.
STATIC_ARGS = $(if $(BASE),--base $(BASE),) $(FILES)

lint:
	$(PYTHON) scripts/check_static.py --check ruff $(STATIC_ARGS)

format-check:
	$(PYTHON) scripts/check_static.py --check black $(STATIC_ARGS)

typecheck:
	$(PYTHON) scripts/check_static.py --check mypy $(STATIC_ARGS)

lint-js:
	$(PYTHON) scripts/check_js.py --check syntax $(FILES)
	$(PYTHON) scripts/check_js.py --check lint $(STATIC_ARGS)

format-check-js:
	$(PYTHON) scripts/check_js.py --check syntax $(FILES)
	$(PYTHON) scripts/check_js.py --check format $(STATIC_ARGS)

# Rebuild the web UI CSS and normalize its translation files.
web:
	cd apps/omlx-web && $(PYTHON) build_css.py && $(PYTHON) normalize_i18n.py

# Run web UI JavaScript tests with Node.
test-web:
	cd apps/omlx-web/tests && node --test

# Run web UI Playwright browser tests (install once via:
# python3 -m pip install --group web-ui && python3 -m playwright install chromium).
test-web-browser:
	$(PYTHON) -m pytest -o addopts="" --noconftest -v -m integration \
		apps/omlx-web/tests/test_admin_a11y_changes.py \
		apps/omlx-web/tests/test_feedback_and_chat_errors.py \
		apps/omlx-web/tests/ui/test_target_size_and_reflow.py

# Build a runnable macOS app bundle with freshly compiled native custom kernels.
app:
	apps/omlx-mac/Scripts/build.sh release --with-custom-kernel

# Run PR governance guardrails locally (same checker used by CI).
check-guardrails:
	$(PYTHON) .github/scripts/check_guardrails.py $(if $(BASE),--base $(BASE),)

.PHONY: help deps build web web-check protocol protocol-check fmt fmt-check lint type test test-all check clean release

# The tests `make check` runs: `test`, or `test-all` for a release.
CHECK_TESTS ?= test

help:
	@echo "Targets:"
	@echo "  deps    Install frozen dev dependencies and git hooks"
	@echo "  build   Build local pipeline dependencies for runs without Docker"
	@echo "  web     Build the app's web pages and export template (needs Node)"
	@echo "  web-check Lint, type-check and test the web app (needs Node)"
	@echo "  protocol Regenerate the app's schemas and TypeScript types (needs Node)"
	@echo "  fmt     Format (ruff)"
	@echo "  fmt-check Check formatting without changing files (ruff)"
	@echo "  lint    Lint (shellcheck + ruff)"
	@echo "  type    Type check (pyright)"
	@echo "  test    Quick tests, without those marked slow (pytest)"
	@echo "  test-all All tests, with the coverage gate (pytest)"
	@echo "  check   fmt-check + lint + type + web-check + protocol-check + test (modifies no files)"
	@echo "  release Run checks and push release tag (VERSION optional)"

deps:
	@bash scripts/deps.sh

build:
	@if command -v direnv >/dev/null 2>&1 && [ -f .envrc ]; then \
		direnv exec . bash scripts/build.sh; \
	else \
		bash scripts/build.sh; \
	fi

web: viewer/web/node_modules
	@npm run build --prefix viewer/web

web-check: viewer/web/node_modules
	@npm run check --prefix viewer/web

protocol: viewer/web/node_modules
	@viewer/protocol/generate.sh

protocol-check: viewer/web/node_modules
	@viewer/protocol/generate.sh --check

viewer/web/node_modules: viewer/web/package-lock.json
	@npm ci --prefix viewer/web && touch viewer/web/node_modules

fmt:
	@uv run ruff format .

fmt-check:
	@uv run ruff format --check .

lint:
	@echo "== shellcheck ==" && shellcheck -x -P SCRIPTDIR -e SC2034 scripts/*.sh scripts/generators/*/*.sh docker/*.sh && \
	echo "== ruff ==" && uv run ruff check .

type:
	@uv run pyright

test:
	@uv run pytest -m 'not slow' -n auto --no-cov

test-all:
	@uv run pytest -n auto --cov=mini_mesh_viewer --cov-report=term-missing --cov-report=html

check: fmt-check lint type web-check protocol-check $(CHECK_TESTS)

clean:
	@rm -rf dist/ htmlcov/ .pytest_cache/ .ruff_cache/

release:
	@bash scripts/release.sh "$(VERSION)"

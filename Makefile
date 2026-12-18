.PHONY: help deps build fmt fmt-check lint type test check clean release

help:
	@echo "Targets:"
	@echo "  deps    Install frozen dev dependencies and git hooks"
	@echo "  build   Build local pipeline dependencies for webui local mode"
	@echo "  fmt     Format (ruff)"
	@echo "  fmt-check Check formatting without changing files (ruff)"
	@echo "  lint    Lint (shellcheck + ruff)"
	@echo "  type    Type check (pyright)"
	@echo "  test    Tests (pytest)"
	@echo "  check   fmt-check + lint + type + test (modifies no files)"
	@echo "  release Run checks and push release tag (VERSION optional)"

deps:
	@bash scripts/deps.sh

build:
	@if command -v direnv >/dev/null 2>&1 && [ -f .envrc ]; then \
		direnv exec . bash scripts/build.sh; \
	else \
		bash scripts/build.sh; \
	fi

fmt:
	@uv run ruff format .

fmt-check:
	@uv run ruff format --check .

lint:
	@echo "== shellcheck ==" && shellcheck -x -P SCRIPTDIR -e SC2034 scripts/*.sh docker/*.sh && \
	echo "== ruff ==" && uv run ruff check .

type:
	@uv run pyright

test:
	@uv run pytest

check: fmt-check lint type test

clean:
	@rm -rf dist/ htmlcov/ .pytest_cache/ .ruff_cache/

release:
	@bash scripts/release.sh "$(VERSION)"

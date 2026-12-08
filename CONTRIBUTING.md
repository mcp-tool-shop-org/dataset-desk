# Contributing to dataset-desk

Contributions to `dataset-desk` are welcome. Keep changes focused, CPU-testable with offline stand-ins, and free of private fixtures or home paths.

## Development Setup

Requirements:
- Python 3.11 or 3.12 (`requires-python = ">=3.11"`)
- [`uv`](https://docs.astral.sh/uv/) for locked environment management
- Node.js 22+ (only if editing `site/` or running Atlas boundary checks)

```bash
git clone https://github.com/mcp-tool-shop-org/dataset-desk.git
cd dataset-desk
uv sync --frozen --extra dev --group ci
```

## Linting, Testing, and Verification

Run lint, tests, and the full smoke check before opening a pull request:

```bash
uv run ruff check .
uv run pytest -W error
bash verify.sh
```

Run coverage (90% line coverage floor) and package/dependency audits:

```bash
uv run coverage run -m pytest
uv run coverage report --fail-under=90
uv run pip-audit --strict .
```

Run the Atheris fuzz harness (or its deterministic CPU corpus tests in `tests/test_fuzz_corpus.py`):

```bash
uv run pytest -W error tests/test_fuzz_corpus.py
```

If you add or reorganize top-level directories, update `atlas/boundaries.yaml` and verify:

```bash
npx --yes @dogfood-lab/atlas@1.28.0 check
```

## Security and Privacy Rules

- **Never commit secrets or local paths:** Do not commit tokens, private project datasets, or local home paths.
- **Keep `uv.lock` and `site/package-lock.json` in sync** with dependency updates.
- **Report vulnerabilities privately:** See [SECURITY.md](SECURITY.md) or open a [private security advisory](https://github.com/mcp-tool-shop-org/dataset-desk/security/advisories/new).

## Pull Request Process

1. Branch from `main` and keep changes scoped to one concern.
2. Add or update unit tests in `tests/` for bug fixes and new behavior.
3. Ensure `ruff check .`, `pytest -W error`, `atlas check`, and all GitHub Actions workflows pass cleanly.

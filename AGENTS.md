# Repository Guidelines

## Project Structure & Module Organization

ReviewBuddy is a Python 3.15 service. Under `src/reviewbuddy/`, `domain/` holds review rules and revision models, `application/` runs the workflow through interfaces, and `infrastructure/` implements Git, GitLab, SQLite, and LangChain/LangGraph/DeepAgents adapters. `interfaces/` serves HTTP endpoints and `bootstrap.py` wires the service together. Keep dependencies pointing toward the domain.

Tests live in `tests/`. Review prompts live in `configuration.yaml`, and review skills live in `skills/` (or the directory set in `REVIEWBUDDY_SKILLS_DIR`). Compose mounts `./skills` (or `REVIEWBUDDY_SKILLS_DIR`) read-only. The Docker quickstart and documentation site live in `docs/`, and Kubernetes manifests are in `deploy/`.

## Build, Test, and Development Commands

- `uv sync --locked` installs the locked dependencies.
- `uv run --locked pytest` runs the test suite.
- `uv tool run ruff@0.17.6 format src tests` formats Python files with the same Ruff version as CI.
- `REVIEWBUDDY_CONFIG=configuration.yaml uv run --locked reviewbuddy` starts the service locally. Export the required credentials first.
- `docker compose up --build` builds and runs the default polling deployment using `.env`. Follow `docs/user-guide.md` for a test run.
- `uv build` creates the source distribution and wheel.

## Coding Style & Naming Conventions

Use four spaces for indentation, `snake_case` for functions and modules, and `PascalCase` for classes. Follow existing patterns for type hints and short docstrings. Keep SQLite queries in the SQLite adapter and repository checkout logic in the Git adapter. Run `git diff --check` before submitting changes.

## Testing Guidelines

Use pytest with `test_*.py` files and `test_*` functions. Group tests by layer under `tests/unit/` and `tests/integration/`. Share setup with pytest fixtures. Use temporary databases and simulated GitLab or OpenAI responses so tests run without live credentials. Add focused regression cases for changed behavior, especially around retries, revision deduplication, or concurrent jobs.

## Documentation, README & Models

Whenever new features or code changes affect user-facing behavior, architecture, configuration, or data structures, update the corresponding documentation and models in the same change:

- **README (`README.md`)**: Keep setup steps, feature descriptions, configuration examples, environment variables, and provider/model snippets accurate.
- **Docs (`docs/`)**: Update the documentation site (`docs/index.html`, `docs/guide.html`, `docs/providers.html`, `docs/app.js`) and `docs/user-guide.md` whenever features, architecture, configuration keys, deployment flows, or provider options change.
- **Models**: Keep both domain/configuration models (`src/reviewbuddy/domain/`, `src/reviewbuddy/config.py`) and LLM provider/model definitions, defaults, and examples (`src/reviewbuddy/infrastructure/llm_models.py`, `src/reviewbuddy/infrastructure/schemas.py`, `configuration.yaml`, `.env.example`, `README.md`, `docs/providers.html`, `docs/app.js`) synchronized with the code.

## Commit & Pull Request Guidelines

Use short imperative commit subjects, such as `Refactor ReviewBuddy into onion architecture`. In pull requests, describe the change, list the verification commands you ran, and link related issues when available. Call out changes to configuration or persisted data when they affect upgrades.

## Configuration & Secrets

Keep real tokens in the ignored `.env` file and use `.env.example` to document variables. Polling is the default and serves health checks on loopback. Webhook deployments explicitly enable `gitlab.mode: webhook` and use `compose.webhook.yaml` to publish a port.

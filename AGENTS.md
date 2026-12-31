# AGENTS.md

## Setup Commands
- Clone the repository
- Use `uv` for package management
- Install dependencies: `uv sync --all-extras`
- Run tests: `uv run pytest`
- Run pre-commit checks: `uv run pre-commit run --all-files`

## Code Style
- Follow PEP 8 for Python code
- Use type hints for all functions
- Write docstrings for all public functions and classes
- Make sure pre-commit checks pass before committing

## Testing Guidelines
- Write unit tests for all new functions
- Give every assertion a descriptive message (`assert cond, "Expected ..."`, or `err_msg="Expected ..."` for `np.testing` helpers)
- Aim for >80% code coverage
- Run tests before committing

## Project Structure
- `/src` - Main application code
- `/tests` - Test files
- `/demos` - Demo Jupyter notebooks

## Development Workflow
- Unless specified otherwise, create feature branches from `main`
- Use pull requests for code review
- Use Conventional Commit PR titles (`feat:`, `fix:`, `chore:`, `docs:`, `build:`, `refactor:`, etc.). For breaking changes, use `feat!:` (or another type with `!`) or include a `BREAKING CHANGE:` footer in the squash commit body. PR titles become squash commit subjects, which `release-please` uses to compute versions and generate `CHANGELOG.md`.
- Squash commits before merging
- Use the branch naming convention `<agent-name>/<ticket>-<description>`

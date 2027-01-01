# Development

## Building the documentation

To build the Sphinx documentation, first install the documentation dependencies:

```bash
uv sync --extra docs
```

Then build the HTML documentation:

```bash
uv run make html
```

The built HTML documentation will be in `build/html/`. You can view available build targets with:

```bash
uv run make help
```

## Testing

Use pytest to run the unit checks:

```bash
uv run pytest
```

## Coverage

Use pytest-cov to generate coverage reports:

```bash
uv run pytest --cov=svdrom
```

You can generate a HTML coverage report that you can open in your browser by running:

```bash
uv run coverage html
```

## Pre-commit

This project uses pre-commit for all style checking. Install pre-commit and run:

```bash
uv run pre-commit run --all-files
```

to check all files.

## Pull requests

Use a [Conventional Commit](https://www.conventionalcommits.org/) title,
such as `fix: handle empty inputs`, so the **Validate PR title** check passes.
When using **Squash and merge**, keep the PR title as the squash commit
subject. Release Please reads squash commits on `main` to determine the
next version and update the changelog. See the
[release instructions](https://github.com/SVDROM/svdrom/blob/main/CONTRIBUTING.md#releases)
for breaking changes and maintainer setup.

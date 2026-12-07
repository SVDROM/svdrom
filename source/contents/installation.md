# Installation

It is strongly recommended to use [uv](https://docs.astral.sh/uv/) to install SVD-ROM. Please [install uv](https://docs.astral.sh/uv/getting-started/installation/) before proceeding.

Install the package from source by cloning the GitHub repository:

```bash
git clone https://github.com/SVDROM/svdrom
cd svdrom
uv venv
source .venv/bin/activate
uv pip install .
```

## Optional dependencies

You can install additional optional dependencies specified under `project.optional-dependencies` in `pyproject.toml`. The available extras are:

- `weather`: dependencies for weather and climate analysis (Cartopy, gcsfs, properscoring).
- `dev`: development and testing dependencies (pytest, pre-commit).
- `docs`: documentation build dependencies (Sphinx, MyST-Parser).

For example, to install dependencies for weather and climate analysis:

```bash
uv pip install ".[weather]"
```

To install development dependencies:

```bash
uv pip install ".[dev]"
```

You can combine multiple extras in a single command:

```bash
uv pip install ".[dev,weather]"
```

## Features that use unreleased upstream code

- Standard OptDMD (including sequential, unseeded bagging) works with the
  PyDMD release on PyPI. To use parallel or seeded bagging, install the
  pinned PyDMD development build into the same environment:

  ```bash
  uv pip install "pydmd @ git+https://github.com/PyDMD/PyDMD.git@3e3f7f91125b02688328eb312f7576630c530d15"
  ```

- `compute_energy_spectrum()` uses WeatherBench2, which is not published to
  PyPI and is not installed by the `weather` extra. Install it separately:

  ```bash
  uv pip install "weatherbench2 @ git+https://github.com/google-research/weatherbench2.git@8b55eb3680a4862565fdbffd26dec76201fdad2d"
  ```

When working in a source checkout, `uv sync --extra weather --group weatherbench`
installs both pinned development dependencies and the weather extra.

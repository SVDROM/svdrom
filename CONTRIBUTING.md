See the [Scientific Python Developer Guide][spc-dev-intro] for a detailed
description of best practices for developing scientific packages.

[spc-dev-intro]: https://learn.scientific-python.org/development/

# Prerequisites

This project uses **[uv]** for dependency management and virtual-environment
handling. Please [install uv][uv-install] before proceeding.

[uv]: https://docs.astral.sh/uv/
[uv-install]: https://docs.astral.sh/uv/getting-started/installation/

# Setting up a development environment

You can set up a development environment by running:

```bash
uv sync --extra dev
```

This creates a `.venv` virtualenv, resolves dependencies, and installs the
project in editable mode with the `dev` extras (pytest, pytest-cov,
pre-commit, etc.).

Some tests exercise optional weather-scoring functionality. To run the full
test suite, include the `weather` extra and the `weatherbench` dependency group:

```bash
uv sync --extra dev --extra weather --group weatherbench
```

# Post setup

You should prepare pre-commit, which will help you by checking that commits pass
required checks (`pre-commit` is already included in the `dev` extras):

```bash
uv run pre-commit install # this will install a pre-commit hook into the git repo
```

You can also/alternatively run `uv run pre-commit run` (changes only) or
`uv run pre-commit run --all-files` to check even without installing the hook.

# Testing

Use pytest to run the unit checks:

```bash
uv run pytest
```

Tests that require the optional weather dependencies are skipped if those
dependencies are not installed.

Give every assertion a descriptive message so failures are self-explanatory,
e.g. `assert x.shape == y.shape, "Expected the shapes to match."`. For
`np.testing` helpers, pass `err_msg="Expected ..."`.

# Coverage

Use pytest-cov to generate coverage reports:

```bash
uv run pytest --cov=svdrom
```

You can generate a HTML coverage report that you can open in your browser by running:

```bash
uv run coverage html
```

# Pre-commit

This project uses pre-commit for all style checking. Run:

```bash
uv run pre-commit run -a
```

to check all files.

# Testing GitHub Actions locally

You can run this repo's GitHub Actions workflows locally with
[`nektos/act`][nektos-act], via the `gh` CLI extension:

```bash
gh extension install nektos/gh-act
```

`act` runs workflows in Docker containers, so make sure Docker is installed
and running, and that your user can access the Docker socket (on Linux,
`sudo usermod -aG docker $USER`, then start a new session).

```bash
gh act --list          # show all jobs act can see across .github/workflows
gh act -j pre-commit   # run a specific job
gh act -j checks
gh act pull_request    # run all jobs for a given event
```

Notes:

- The `publish` job in `cd.yml` uses OIDC (`id-token: write`) to authenticate
  to PyPI via trusted publishing, which `act` cannot emulate locally. Only
  `dist` (the build/check job) is meaningful to run locally.
- The `release` event has no local equivalent, so testing jobs that trigger
  on it requires a fake event payload, e.g. `gh act release -e event.json -j dist`
  with `event.json` containing `{ "action": "published" }`.

[nektos-act]: https://nektosact.com/installation/gh.html

# Releases

Use [Conventional Commits](https://www.conventionalcommits.org/) in PR titles
(for example, `fix: handle empty inputs` or `feat(svd): add a solver`). The
**Validate PR title** check runs when a PR is opened, edited, or reopened,
and when new commits are pushed. If the check fails, edit the PR title.

Use **Squash and merge** and keep the PR title as the squash commit subject.
For a breaking change, add `!` to the title (for example,
`feat(svd)!: change the solver API`) or include a `BREAKING CHANGE:` footer
in the squash commit body. Release Please reads squash commits on `main`
to compute the next version and updates a release PR with `CHANGELOG.md` and
the release manifest. After a maintainer reviews and merges it, Release Please
creates a GitHub release and a `vMAJOR.MINOR.PATCH` tag. setuptools-scm derives
the package version from that tag; don't bump versions in `pyproject.toml` or `uv.lock`.
Builds from a Git checkout need the tags and history.

Maintainer setup:

- Set the default squash commit message to use the pull request title. To
  run **Validate PR title**, ensure the repository's Actions policy allows
  `pull_request_target`. The workflow runs from the default branch and does
  not check out PR code. To block merges on invalid titles, require the check
  in the branch protection rules or ruleset after it has run.
- Add a repository Actions secret named `RELEASE_PLEASE_TOKEN`: a fine-grained
  PAT scoped to `SVDROM/svdrom` with **Contents**, **Pull requests**, and
  **Issues** set to **Read and write**. Use an automation account or another
  identity distinct from the maintainer who will approve and merge release PRs.
  Check any organization PAT approval and tag creation rules. Do not substitute
  the default `GITHUB_TOKEN`: its release events do not start the CD workflow.
- On TestPyPI, configure Trusted Publishing for owner `SVDROM`, repository
  `svdrom`, workflow `cd.yml`, and GitHub environment `pypi`. Keep CD pointed at
  TestPyPI until a clean release has been verified there. Before the first
  upload, replace the existing direct Git dependencies in package metadata
  with index-installable dependencies; TestPyPI rejects direct dependency URLs.

# Dependency and security maintenance

The Bot opens weekly dependency-bump PRs instead of Dependabot version updates. Three pieces handle known vulnerabilities:

1. **Dependabot** is a security backstop. Keep the dependency graph, Dependabot alerts, Dependabot security updates, and grouped security updates enabled in the repository's security settings. No `.github/dependabot.yml` is needed; the grouping setting combines eligible security fixes per package ecosystem. `.github/workflows/dependabot-auto-merge.yml` only handles PRs opened by Dependabot that have its security-update footer. It compares every package version in the base and head `uv.lock` and does not enable squash auto-merge for updates marked as major. Potential downgrades and major `cryptography` bumps found in the lock disable auto-merge and are flagged in a PR comment. Review major `cryptography` bumps manually: `apache-beam` (pulled in by the `weatherbench` dependency group via `weatherbench2`) caps it, and resolving a major bump can downgrade `apache-beam` and `pyarrow` and bring back known vulnerabilities (see #97). A maintainer still approves each PR manually; it then merges automatically once required checks pass. Actions does not approve PRs, so the "Allow GitHub Actions to create and approve pull requests" setting is not needed.
2. **Security audit** (`.github/workflows/security-audit.yml`) runs `uv audit` against `uv.lock` every Monday at 07:23 UTC (off the hour, since GitHub may drop scheduled runs at the start of busy hours), on manual dispatch, and on PRs that change `uv.lock`, `pyproject.toml` or the workflow itself. PR checks fail only on newly introduced advisory IDs, comparing head and base locks with the same ignore list and printing new and pre-existing IDs. Scheduled and manual audits on `main` remain strict full audits. Advisories that can't be fixed yet because of an upstream cap or Python compatibility are skipped with commented `--ignore` flags explaining when to remove them.
3. **Devin Automation** ("Remediate failed uv audit on SVDROM/svdrom main") starts a [Devin](https://devin.ai) session when the audit job fails on `main`. Failures on PR branches don't trigger it. The session:
   - handles only what Dependabot can't: capped or unresolvable advisories and ignores, skipping advisories already covered by an open PR;
   - keeps a single rolling PR on branch `devin/uv-audit-remediation`, updating it if open instead of opening a new one;
   - changes `uv.lock` only for package bumps, without raising floors in `pyproject.toml`;
   - adds commented `--ignore` flags for advisories blocked by an upstream cap or with no fixed release;
   - checks the `uv.lock` diff for downgrades;
   - runs the tests, pre-commit and the audit, then opens or updates the rolling PR for review.

   It never merges, runs at most twice a week, and posts its final report to Slack, including when it can't open a PR.

When reviewing dependency PRs, check the `uv.lock` diff for downgrades, not just the CI result. If you change the remediation rules above, update the automation's prompt to match.

# Getting started

We are always looking for new contributors for this open source project.
Have a look at our open issues to find ways in which you can help.
Reach out to [David on LinkedIn](linkedin.com/in/david-salvador-jasin) for more info.

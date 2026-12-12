# Releasing lblkit

Two packages ship together from this repo:

- **lblkit**: pure Python, one sdist and one `py3-none-any` wheel.
- **lblkit-ot-rs** (`rust/lblkit-ot-rs`): the compiled OT kernels, abi3 wheels for CPython
  3.10+ on Linux (x86_64, aarch64), macOS (arm64, x86_64) and Windows (x64), plus an sdist.
  `pip install "lblkit[rust]"` pulls it in; without it `lblkit.ot` runs the NumPy kernels.

`.github/workflows/release.yml` builds both, tests the Rust wheels against the NumPy kernels,
and publishes with PyPI trusted publishing (no token in the repo). It publishes the kernels
first so that `lblkit[rust]` resolves.

## One-time setup

1. On pypi.org, add a **pending trusted publisher** for each project name (`lblkit`,
   `lblkit-ot-rs`): owner `jgridifier`, repository `lblkit`, workflow `release.yml`,
   environment `pypi`. Do the same on test.pypi.org with environment `testpypi`.
2. In the repository settings, create environments `pypi` and `testpypi`. Adding yourself as a
   required reviewer on `pypi` means nothing publishes without a click.

## Each release

1. Update `__version__` in `lblkit/__init__.py`, move the `[Unreleased]` notes in
   `CHANGELOG.md` under a new `## [X.Y.Z] - YYYY-MM-DD` heading. If the Rust kernels changed,
   bump `version` in both `rust/lblkit-ot-rs/Cargo.toml` and its `pyproject.toml`, and the
   `rust` extra's range in `pyproject.toml` if the minor version moved.
   `tests/test_package.py` fails if these disagree.
2. Merge to `main` with CI green.
3. Dry run: Actions > Release > Run workflow > `testpypi`. Then in a clean venv:
   `pip install -i https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple/ "lblkit[rust]==X.Y.Z"`
   and `lblkit doctor` (should say `ot backend: rust`).
4. Real release: tag `vX.Y.Z` on main and publish a GitHub release. The workflow checks that
   the tag matches `lblkit.__version__`.

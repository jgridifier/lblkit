# ot: CLI registration, result kinds, `rust` extra and wheel CI

Owner of the change: lblkit.ot (partial/unbalanced optimal transport). Everything below touches
shared files, so it is written here instead of applied.

## 1. CLI: register `lblkit ot`

`lblkit/ot/cli.py` defines `register(subparsers)` like the other tools. `lblkit/cli.py` loads a
fixed list, so it needs one more entry:

```diff
-TOOL_MODULES = ["lblkit.gaps.cli", "lblkit.redline.cli", "lblkit.recovery.cli"]
+TOOL_MODULES = ["lblkit.gaps.cli", "lblkit.redline.cli", "lblkit.recovery.cli", "lblkit.ot.cli"]
```

## 2. Result kinds for tool "ot"

`align()` returns `Result(tool="ot")` with kinds that already mean the same thing under "gaps":

```diff
 KINDS: dict[str, set[str]] = {
     "gaps": {...},
+    # partial / unbalanced optimal transport (lblkit.ot); same meanings as under "gaps"
+    "ot": {"uncovered", "unmapped_target", "weak_link"},
```

## 3. Optional Rust core as an extra

The kernels have a NumPy reference, so lblkit installs and runs without Rust. The extension is a
separate package (`rust/lblkit-ot-rs`, maturin + PyO3, abi3 wheel for CPython >= 3.10):

```diff
 [project.optional-dependencies]
+rust = ["lblkit-ot-rs>=0.1"]
```

This only resolves once `lblkit-ot-rs` is on PyPI (publishing waits on Jared's yes). Until then:
`pip install ./rust/lblkit-ot-rs` (needs a Rust toolchain).

## 4. Wheels in CI

A new workflow, `.github/workflows/ot-rust.yml`, on changes under `rust/**` and on tags:

```yaml
name: ot-rust
on:
  push: {paths: ["rust/**", "lblkit/ot/**", "tests/test_ot*.py"]}
  pull_request: {paths: ["rust/**", "lblkit/ot/**", "tests/test_ot*.py"]}
  workflow_dispatch:
jobs:
  wheels:
    strategy:
      matrix: {os: [ubuntu-latest, macos-14, windows-latest]}
    runs-on: ${{ matrix.os }}
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with: {python-version: "3.12"}
      - uses: PyO3/maturin-action@v1
        with:
          working-directory: rust/lblkit-ot-rs
          args: --release --out dist
          manylinux: auto
      - run: pip install -e ".[dev]" && pip install --find-links rust/lblkit-ot-rs/dist lblkit-ot-rs
        shell: bash
      - run: pytest -q tests/test_ot.py tests/test_ot_rust_parity.py
      - uses: actions/upload-artifact@v4
        with: {name: "wheels-${{ matrix.os }}", path: rust/lblkit-ot-rs/dist}
```

The main CI keeps running without Rust, so `tests/test_ot_rust_parity.py` skips there and the
NumPy path is what it tests. Publishing the wheels to PyPI is a separate step for Jared.

## 5. MODULES.md

Add `lblkit/ot` to the tool list and note that `_kernel_*` functions in `lblkit/ot/core.py` have
Rust twins in `rust/lblkit-ot-rs` held to them by `tests/test_ot_rust_parity.py`.

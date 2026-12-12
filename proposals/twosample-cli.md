# twosample: CLI and finding kinds

Owner: the kernel two-sample method (lblkit/twosample). Two shared-file changes, for the scaffold owner.

## 1. Wire the subcommand (lblkit/cli.py)

`lblkit/twosample/cli.py` already has `register(subparsers)`. Until it is wired, it runs as
`python -m lblkit.twosample A B`.

```diff
-TOOL_MODULES = ["lblkit.gaps.cli", "lblkit.redline.cli", "lblkit.recovery.cli"]
+TOOL_MODULES = ["lblkit.gaps.cli", "lblkit.redline.cli", "lblkit.recovery.cli", "lblkit.twosample.cli"]
```

## 2. Register the finding kinds (lblkit/schema.py)

`Result.validate()` only warns on unknown kinds today, so nothing breaks without this; with it the
`twosample` results validate cleanly.

```diff
 KINDS: dict[str, set[str]] = {
     ...
+    "twosample": {"thin_region", "thin_concept", "test_location"},
 }
```

## 3. (Optional) an eval hook for kind "other"

`eval/suite/score.py` has no hook for corpus-level methods, so this method has its own harness,
`python -m eval.suite.twosample`, which writes the usual `eval/scores/kernel_two_sample.json`. If more
corpus-level methods arrive, `score.py` could call `eval.suite.<module>.run()` for any registered method that
names one; not needed for this PR.

## 4. (Optional) an extra for learned encoders (pyproject.toml)

`lblkit/twosample/encoders.py` has `sentence_transformer(model)`, which imports
`sentence-transformers` only when called. Nothing in lblkit depends on it and the eval does not use
it. If the scaffold owner wants a one-line install for it:

```diff
 [project.optional-dependencies]
+embed = ["sentence-transformers>=3"]
```

It pulls in PyTorch (a large install), which is why it stays out of the default dependencies.

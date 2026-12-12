# Contributing to lblkit

Most contributions are a new **method**: a similarity, a calibrator or a link scorer. That is
one module in `lblkit/methods/` plus its score card in `eval/scores/`. The full contract,
with signatures per kind, is in [MODULES.md](MODULES.md#adding-a-method-the-usual-case).

```bash
pip install -e ".[dev]"
python benchmarks/nist_171_53/prepare.py      # NIST catalogs for the eval (not committed)
lblkit methods                                 # what is registered
pytest                                         # includes the per-kind contract tests
python -m eval.suite.score my_method --seeds 3 # writes eval/scores/my_method.json
python docs/build.py && python -m http.server -d site 8000   # preview the docs
```

House rules:

- Polars for tables, Altair for charts, NumPy for numerics. No pandas, no matplotlib.
- Hot loops in small `_kernel_*` functions over NumPy arrays, so they can move to Rust.
- Public documents only. Texts that are paraphrases, not official wording, say so.
- A method's card must be committed with the method, and the docs show it as it is,
  failures included. A number in the README must be reproducible from a script in the repo.
- Keep the hard eval tiers (T4, T5) out of any tuning loop.

# Contributing to OmniVLA

Bug reports, questions and pull requests are welcome. This is research code maintained on a best-effort basis, so we
may not be able to respond to or accept every request.

## Issues

Please search the [existing issues](https://github.com/YanYaoyuan/Omni_VLA/issues) first. When filing a new one,
include:

- your OS, Python version and GPU
- the exact command or a minimal code snippet that reproduces the problem
- the full traceback

## Pull requests

- Give the PR a clear title and description.
- Run `pre-commit` (install it with `pre-commit install`), `ruff check .` and `ruff format .`.
- Make sure the tests pass (`uv run pytest -m "not manual"`).

Code that comes from [openpi](https://github.com/Physical-Intelligence/openpi) is best fixed upstream when the issue
is not specific to OmniVLA.

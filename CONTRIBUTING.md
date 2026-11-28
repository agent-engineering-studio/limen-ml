# Contributing

Issues and pull requests are welcome.

- Run `make check` before pushing: ruff, `mypy --strict` and pytest must be
  clean, the same gate CI runs.
- A function that comes from Limen keeps a test that compares it with Limen's
  code frozen in `tests/limen_reference.py`.
- No feature schema and no thresholds ship here: they are the application's.
- It may use limen-core; it never imports Limen.
- Commits follow [Conventional Commits](https://www.conventionalcommits.org/).
- Contributions are accepted under the project's license, Apache-2.0
  (section 5 of the license: inbound = outbound). No separate CLA.

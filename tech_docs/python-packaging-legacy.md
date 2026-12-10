---
service: developer-tooling
topic: python-packaging
last_updated: 2022-04-15
version: "legacy"
---

# Legacy Python Packaging Notes (2022)

> Note: Historical 2022 team notes; may be superseded by newer tooling.

## Project Setup

Use `setup.py` with `setuptools` and manage virtual environments with `pipenv install --dev`. Pin dependencies in `Pipfile.lock` and run tests via `pipenv run pytest`.

## Typing Conventions

On Python 3.9, import `List`, `Dict`, `Optional`, and `Union` from `typing` rather than built-in generic syntax.

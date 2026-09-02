"""Makes the repository root importable so `pytest -q` works without install.

Without this file pytest would only put `tests/` on `sys.path`, and
`from src import config` would fail unless the package had been installed first.
"""

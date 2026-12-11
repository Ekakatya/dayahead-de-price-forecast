"""Smoke tests (packaging and paths).

- the package imports and has a version
- the project root used to build data paths contains pyproject.toml
"""

import dayahead
from dayahead.config import ROOT


def test_package_is_importable_and_versioned():
    assert dayahead.__version__


def test_project_root_is_found():
    # paths in config.py are built relative to this root
    assert (ROOT / "pyproject.toml").exists()

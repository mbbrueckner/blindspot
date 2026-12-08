"""Every subpackage imports and has a module docstring."""

import importlib

import pytest


@pytest.mark.parametrize("name", ["data", "eval", "models", "alerts", "scaling", "audio", "viz"])
def test_subpackages_import(name):
    assert importlib.import_module(f"blindspot.{name}").__doc__

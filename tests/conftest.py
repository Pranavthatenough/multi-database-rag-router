"""Shared fixtures: one generated dataset per test session."""

import os
import sys

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.config import get_config  # noqa: E402
from src.generate_sample_data import generate_all  # noqa: E402


@pytest.fixture(scope="session")
def data_dir(tmp_path_factory):
    path = tmp_path_factory.mktemp("data")
    generate_all(data_dir=str(path), verbose=False)
    return str(path)


@pytest.fixture
def cfg(data_dir, tmp_path):
    return get_config(data_dir=data_dir, output_dir=str(tmp_path / "outputs"))

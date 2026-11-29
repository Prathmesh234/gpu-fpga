"""Shared pytest fixtures."""
import numpy as np
import pytest


@pytest.fixture
def rng():
    """A seeded generator, so every run tests the same random cases."""
    return np.random.default_rng(0)

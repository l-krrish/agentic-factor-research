import warnings

import pytest

warnings.filterwarnings("ignore")

from afr.data import generate_synthetic_market


@pytest.fixture(scope="session")
def market():
    # Smaller/shorter for fast tests.
    return generate_synthetic_market(n_assets=40, start="2015-01-01", end="2020-12-31", seed=3)

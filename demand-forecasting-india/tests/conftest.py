import sys
import warnings
from pathlib import Path

import pytest

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


@pytest.fixture(scope="session")
def raw():
    from demand_india.data import generate_synthetic
    return generate_synthetic(start="2018-01-01", end="2020-12-31", seed=7)

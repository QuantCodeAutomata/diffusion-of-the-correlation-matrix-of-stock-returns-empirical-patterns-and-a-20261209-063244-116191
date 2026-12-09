"""Shared fixtures: synthetic inputs for the unit tests and the market_data marker."""

import os

import numpy as np
import pytest

from src import config as cfg


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "market_data: uses the QuantX Dataloader / Massive APIs; skipped without keys")


def pytest_collection_modifyitems(config: pytest.Config, items: list) -> None:
    if os.environ.get("DATALOADER_API_KEY") and os.environ.get("MASSIVE_API_KEY"):
        return
    skip = pytest.mark.skip(reason="DATALOADER_API_KEY / MASSIVE_API_KEY not set")
    for item in items:
        if "market_data" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(scope="session")
def omega0() -> np.ndarray:
    return np.array(cfg.OMEGA0_PAPER)


@pytest.fixture(scope="session")
def C0(omega0: np.ndarray) -> np.ndarray:
    """A non-diagonal positive definite matrix with the spectrum Omega_0 (synthetic C_p0)."""
    rng = np.random.default_rng(0)
    Q, _ = np.linalg.qr(rng.normal(size=(len(omega0), len(omega0))))
    return Q.T @ np.diag(omega0) @ Q

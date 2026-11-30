import pytest

from tests.reference import ContractGrid, UpstreamReference


@pytest.fixture(scope="session")
def upstream():
    return UpstreamReference


@pytest.fixture(scope="session")
def contracts():
    return ContractGrid.random()

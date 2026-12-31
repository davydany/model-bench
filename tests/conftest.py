from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _repo_root(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(root)

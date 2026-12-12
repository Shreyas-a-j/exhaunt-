"""Shared integration-test fixtures. OWNER: A."""
from __future__ import annotations

import pytest

from ._fixtures import make_fixture_lc


@pytest.fixture
def stub_loader(monkeypatch):
    """Make starforge.data.loader.load_star serve the committed fixture offline."""
    from starforge.data import loader

    def fake_load_star(star_id, mission, **kwargs):
        return make_fixture_lc(star_id, mission, kwargs.get("max_points"))

    monkeypatch.setattr(loader, "load_star", fake_load_star)
    return fake_load_star

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from unittest.mock import MagicMock

import loaders.argo_loader as argo_loader
from core.profiles import Profiles


def _make_profiles(depths, value=10.0, drop_doxy_at=None, chla=None, n_levels=300) -> Profiles:
    """Profili sintetici in stile argopy: uno per ogni profondità massima in `depths`.
    TEMP/PSAL/DOXY valgono `value`; con `chla` si aggiunge anche CHLA costante."""
    n = len(depths)
    pres = np.stack([np.linspace(0, d, n_levels) for d in depths])
    values = np.full_like(pres, value)
    doxy = values.copy()
    if drop_doxy_at is not None:
        doxy[drop_doxy_at] = np.nan                     # profilo tutto NaN in DOXY
    dims = ("N_PROF", "N_LEVELS")
    data = {"PRES": (dims, pres), "TEMP": (dims, values), "PSAL": (dims, values), "DOXY": (dims, doxy),
            "PLATFORM_NUMBER": ("N_PROF", np.arange(1000, 1000 + n)),
            "CYCLE_NUMBER": ("N_PROF", np.ones(n, dtype=int)),
            "TIME": ("N_PROF", pd.date_range("2026-06-01", periods=n)),
            "LATITUDE": ("N_PROF", np.full(n, 40.0)),
            "LONGITUDE": ("N_PROF", np.full(n, 10.0))}
    if chla is not None:
        data["CHLA"] = (dims, np.full_like(pres, chla))
    return Profiles(xr.Dataset(data))


@pytest.fixture
def make_profiles():
    return _make_profiles


@pytest.fixture
def mocks(monkeypatch):
    idx = MagicMock(name="idx")
    index_cls = MagicMock(return_value=idx)

    fetcher = MagicMock(name="fetcher")
    fetcher.region.return_value = fetcher
    fetcher.profile.return_value = fetcher
    fetcher_cls = MagicMock(return_value=fetcher)

    monkeypatch.setattr(argo_loader, "ArgoIndex", index_cls)
    monkeypatch.setattr(argo_loader, "DataFetcher", fetcher_cls)
    # niente rete nei test unitari: ERDDAP risulta sempre disponibile
    monkeypatch.setattr(argo_loader, "_src_available", lambda: True)
    monkeypatch.setattr(argo_loader.argopy, "reset_options", MagicMock())
    monkeypatch.setattr(argo_loader.argopy, "clear_cache", MagicMock())
    monkeypatch.setattr(argo_loader.argopy, "set_options", MagicMock())
    return dict(idx=idx, index_cls=index_cls, fetcher=fetcher, fetcher_cls=fetcher_cls)

@pytest.fixture(scope="session")
def loader(tmp_path_factory):
    # cache temporanea: non sporca data/argopy-cache
    return argo_loader.ArgopyLoader(cache_dir=str(tmp_path_factory.mktemp("argopy-cache")))
import pytest
from unittest.mock import MagicMock

import loaders.argo_loader as argo_loader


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
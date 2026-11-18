# tests/integration/test_loaders_integration.py
import numpy as np
import pytest

from loaders.argo_loader import ArgopyLoader, Backend, Config

pytestmark = pytest.mark.integration   # marca tutti i test del file

# lon_min, lon_max, lat_min, lat_max, pres_min, pres_max, date_min, date_max
REGION = [-5, 5, 36, 40, 0, 500, "2020-07-01", "2020-07-10"]
BOX = [-5, 5, 36, 40, "2020-07-01", "2020-07-10"]


@pytest.fixture(scope="module")
def loader(tmp_path_factory):
    # scope="module": l'indice è lento da caricare, lo creiamo una volta sola
    cache = tmp_path_factory.mktemp("argopy-cache")
    return ArgopyLoader(cache_dir=str(cache))


def test_index_loaded(loader):
    assert loader.idx is not None


def test_get_index_box_returns_profiles(loader):
    df = loader.get_index_box(BOX)
    assert len(df) > 0
    assert df["longitude"].between(-5, 5).all()
    assert df["latitude"].between(36, 40).all()


def test_fetch_profiles_small_region(loader):
    ds = loader.fetch_profiles(REGION)
    assert ds.sizes["N_PROF"] > 0
    assert "DOXY" in ds
    assert not np.isnan(ds["DOXY"]).all()
    assert ds["LONGITUDE"].min() >= -5 and ds["LONGITUDE"].max() <= 5
    assert ds["LATITUDE"].min() >= 36 and ds["LATITUDE"].max() <= 40


def test_fetch_profile_single(loader):
    # prendo un profilo reale dall'indice invece di fissare un WMO a mano
    df = loader.get_index_box(BOX)
    wmo, cyc = int(df.iloc[0]["wmo"]), int(df.iloc[0]["cyc"])
    ds = loader.fetch_profile(wmo, cyc)
    assert ds.sizes["N_POINTS"] > 0
    assert set(np.unique(ds["PLATFORM_NUMBER"].values.astype(int))) == {wmo}


def test_backends_give_same_profiles(loader):
    a = loader.fetch_profiles(REGION, backend=Backend.PYARROW)
    b = loader.fetch_profiles(REGION, backend=Backend.PANDAS)
    assert a.sizes["N_PROF"] == b.sizes["N_PROF"]


def test_get_index_box_does_not_change_fetch_results(loader):
    # verifica il dubbio sullo stato condiviso dell'indice
    before = loader.fetch_profiles(REGION)
    loader.get_index_box([-100, -90, 0, 5, "2020-07-01", "2020-07-10"])  # box diverso
    after = loader.fetch_profiles(REGION)
    assert before.sizes["N_PROF"] == after.sizes["N_PROF"]
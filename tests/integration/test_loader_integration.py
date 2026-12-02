# tests/integration/test_loaders_integration.py
import numpy as np
import pytest

from core.profiles import Profile, Profiles

pytestmark = pytest.mark.integration   # marca tutti i test del file

# lon_min, lon_max, lat_min, lat_max, pres_min, pres_max, date_min, date_max
REGION = [-5, 5, 36, 40, 0, 500, "2020-07-01", "2020-07-10"]
BOX = [-5, 5, 36, 40, "2020-07-01", "2020-07-10"]


@pytest.fixture(scope="module")
def existing_key(loader) -> tuple[int, int]:
    """(wmo, ciclo) di un profilo che esiste davvero nel BOX, letto dall'indice."""
    keys = loader.list_profiles(BOX)
    assert keys, "nessun profilo nell'indice per il BOX di test"
    return keys[0]


def test_index_loaded(loader):
    assert loader.idx is not None


def test_get_index_box_returns_profiles(loader):
    df = loader.get_index_box(BOX)
    assert len(df) > 0
    assert df["longitude"].between(-5, 5).all()
    assert df["latitude"].between(36, 40).all()


def test_list_profiles_matches_index(loader):
    df = loader.get_index_box(BOX)
    keys = loader.list_profiles(BOX)
    assert len(keys) == len(df)
    assert all(isinstance(w, int) and isinstance(c, int) for w, c in keys)


def test_fetch_profiles_small_region(loader):
    profiles = loader.fetch_profiles(REGION)
    assert isinstance(profiles, Profiles)
    assert len(profiles) > 0
    ds = profiles.ds
    assert "DOXY" in ds
    assert not np.isnan(ds["DOXY"]).all()
    assert ds["LONGITUDE"].min() >= -5 and ds["LONGITUDE"].max() <= 5
    assert ds["LATITUDE"].min() >= 36 and ds["LATITUDE"].max() <= 40


def test_fetch_profile_single(loader, existing_key):
    wmo, cyc = existing_key
    profile = loader.fetch_profile(wmo, cyc)
    assert isinstance(profile, Profile)
    assert "N_PROF" not in profile.ds.dims       # Profile toglie la dimensione N_PROF
    assert profile.ds.sizes["N_LEVELS"] > 0
    assert (profile.wmo, profile.cycle) == (wmo, cyc)


def test_backends_give_same_profiles(loader):
    a = loader.fetch_profiles(REGION, backend="pyarrow")
    b = loader.fetch_profiles(REGION, backend="pandas")
    assert sorted(a.keys()) == sorted(b.keys())


def test_get_index_box_does_not_change_fetch_results(loader):
    # verifica il dubbio sullo stato condiviso dell'indice
    before = loader.fetch_profiles(REGION)
    loader.get_index_box([-100, -90, 0, 5, "2020-07-01", "2020-07-10"])  # box diverso
    after = loader.fetch_profiles(REGION)
    assert sorted(before.keys()) == sorted(after.keys())

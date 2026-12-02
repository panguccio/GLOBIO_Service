# tests/integration/test_format_consistency.py
import numpy as np
import pytest
import xarray as xr

from core.profiles import Profile, Profiles

pytestmark = pytest.mark.integration  # richiede rete; marker registrato in pyproject.toml

SMALL_REGION = [-37, -35, 38, 39, 0, 2000, "2026-08-01", "2026-08-10"]
MAX_PROFILES = 3  # quanti profili confrontare (ogni fetch_profile è una chiamata di rete)
LEVEL_VARS = ("PRES", "TEMP", "PSAL", "DOXY")


# ---------- helper ----------

def signature(ds: xr.Dataset) -> dict:
    """Formato di un dataset: variabili, dtype e dimensioni di ciascuna variabile."""
    return {
        "data_vars": set(ds.data_vars),
        "coords": set(ds.coords),
        "dims": set(ds.dims),
        "var_dims": {name: var.dims for name, var in ds.variables.items()},
        "dtypes": {name: str(var.dtype) for name, var in ds.variables.items()},
    }


def trim_levels(ds: xr.Dataset) -> xr.Dataset:
    """Toglie i livelli di riempimento (PRES tutta NaN) e le coordinate indice.

    fetch_profiles riempie con NaN fino al massimo N_LEVELS tra i profili,
    mentre fetch_profile ha solo i livelli suoi: va riallineato prima del confronto.
    Funziona sia con N_PROF (Profiles) sia senza (Profile).
    """
    valid = ds["PRES"].notnull()
    if "N_PROF" in valid.dims:
        valid = valid.any("N_PROF")
    return ds.isel(N_LEVELS=valid.values).drop_vars(["N_PROF", "N_LEVELS"], errors="ignore")


# ---------- fixture ----------

@pytest.fixture(scope="module")
def region_profiles(loader) -> Profiles:
    profiles = loader.fetch_profiles(SMALL_REGION)
    assert isinstance(profiles, Profiles)
    assert "N_PROF" in profiles.ds.dims, "N_PROF deve essere una dimensione, non uno scalare"
    assert len(profiles) > 0, "nessun profilo nella regione di test"
    return profiles


@pytest.fixture(scope="module")
def sample(region_profiles: Profiles) -> list[tuple[int, int, int]]:
    """Fino a MAX_PROFILES terne (indice, wmo, ciclo) prese dalla regione."""
    keys = region_profiles.keys()[:MAX_PROFILES]
    return [(i, wmo, cycle) for i, (wmo, cycle) in enumerate(keys)]


# ---------- test ----------

def test_region_layout(region_profiles: Profiles):
    """Variabili per profilo -> (N_PROF,), variabili per livello -> (N_PROF, N_LEVELS)."""
    ds = region_profiles.ds
    for name in LEVEL_VARS:
        assert ds[name].dims == ("N_PROF", "N_LEVELS"), name
    for name in ("PLATFORM_NUMBER", "CYCLE_NUMBER", "DOXY_DATA_MODE", "LATITUDE", "LONGITUDE", "TIME"):
        assert ds[name].dims == ("N_PROF",), name


def test_no_duplicate_or_unsorted_pressure(region_profiles: Profiles):
    for i, profile in enumerate(region_profiles):
        p = profile.pres()
        p = p[~np.isnan(p)]
        assert np.all(np.diff(p) > 0), f"profilo {i}: PRES duplicata o non crescente"


def test_fetch_profile_has_single_profile_layout(loader, region_profiles: Profiles, sample):
    _, wmo, cycle = sample[0]
    single = loader.fetch_profile(wmo, cycle)
    assert isinstance(single, Profile)
    assert "N_PROF" not in single.ds.dims        # Profile toglie la dimensione N_PROF
    assert signature(single.ds) == signature(region_profiles[0].ds)


def test_fetch_profile_matches_fetch_profiles(loader, region_profiles: Profiles, sample):
    for i, wmo, cycle in sample:
        single = loader.fetch_profile(wmo, cycle)
        # gli attrs (history, date di download) possono differire: assert_allclose li ignora
        xr.testing.assert_allclose(
            trim_levels(region_profiles[i].ds),
            trim_levels(single.ds),
        )

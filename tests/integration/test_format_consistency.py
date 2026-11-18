# tests/integration/test_format_consistency.py
import numpy as np
import pytest
import xarray as xr

from loaders.argo_loader import ArgopyLoader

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


def profile_at(ds: xr.Dataset, i: int) -> xr.Dataset:
    """Un profilo che mantiene N_PROF (lunghezza 1), come nei file salvati."""
    return ds.isel(N_PROF=[i])


def trim_levels(ds: xr.Dataset) -> xr.Dataset:
    """Toglie i livelli di riempimento (PRES tutta NaN) e le coordinate indice.

    fetch_profiles riempie con NaN fino al massimo N_LEVELS tra i profili,
    mentre fetch_profile ha solo i livelli suoi: va riallineato prima del confronto.
    """
    valid = ds["PRES"].notnull().any("N_PROF").values
    return ds.isel(N_LEVELS=valid).drop_vars(["N_PROF", "N_LEVELS"], errors="ignore")


# ---------- fixture ----------


@pytest.fixture(scope="module")
def region_profiles(loader) -> xr.Dataset:
    ds = loader.fetch_profiles(SMALL_REGION)
    assert isinstance(ds, xr.Dataset)
    assert "N_PROF" in ds.dims, "N_PROF deve essere una dimensione, non uno scalare"
    assert ds.sizes["N_PROF"] > 0, "nessun profilo nella regione di test"
    return ds


@pytest.fixture(scope="module")
def sample(region_profiles):
    """Fino a MAX_PROFILES coppie (indice, wmo, ciclo) prese dalla regione."""
    n = min(MAX_PROFILES, region_profiles.sizes["N_PROF"])
    wmos = region_profiles["PLATFORM_NUMBER"].values
    cycles = region_profiles["CYCLE_NUMBER"].values
    return [(i, int(wmos[i]), int(cycles[i])) for i in range(n)]


# ---------- test ----------

def test_region_layout(region_profiles):
    """Variabili per profilo -> (N_PROF,), variabili per livello -> (N_PROF, N_LEVELS)."""
    for name in LEVEL_VARS:
        assert region_profiles[name].dims == ("N_PROF", "N_LEVELS"), name
    for name in ("PLATFORM_NUMBER", "CYCLE_NUMBER", "DOXY_DATA_MODE", "LATITUDE", "LONGITUDE", "TIME"):
        assert region_profiles[name].dims == ("N_PROF",), name


def test_no_duplicate_or_unsorted_pressure(region_profiles):
    for i in range(region_profiles.sizes["N_PROF"]):
        p = region_profiles["PRES"].values[i]
        p = p[~np.isnan(p)]
        assert np.all(np.diff(p) > 0), f"profilo {i}: PRES duplicata o non crescente"


def test_fetch_profile_has_single_profile_layout(loader, region_profiles, sample):
    _, wmo, cycle = sample[0]
    single = loader.fetch_profile(wmo, cycle)
    assert single.sizes["N_PROF"] == 1
    assert signature(single) == signature(profile_at(region_profiles, 0))


def test_fetch_profile_matches_fetch_profiles(loader, region_profiles, sample):
    for i, wmo, cycle in sample:
        single = loader.fetch_profile(wmo, cycle)
        # gli attrs (history, date di download) possono differire: assert_allclose li ignora
        xr.testing.assert_allclose(
            trim_levels(profile_at(region_profiles, i)),
            trim_levels(single),
        )
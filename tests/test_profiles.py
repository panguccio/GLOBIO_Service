import numpy as np
import pandas as pd
import pytest
import xarray as xr

from core.profiles import Profile, Profiles

DIMS = ("N_PROF", "N_LEVELS")


# ---------- helper ----------

def _argo_ds(n_prof: int = 3, n_levels: int = 5) -> xr.Dataset:
    """Dataset nel formato di argopy point2profile: PRES condivisa da tutte le variabili."""
    pres = np.tile(np.linspace(5.0, 500.0, n_levels), (n_prof, 1))
    return xr.Dataset(
        {
            "PRES": (DIMS, pres),
            "TEMP": (DIMS, np.full((n_prof, n_levels), 15.0)),
            "DOXY": (DIMS, np.full((n_prof, n_levels), 200.0)),
            "PLATFORM_NUMBER": ("N_PROF", np.arange(6900000, 6900000 + n_prof)),
            "CYCLE_NUMBER": ("N_PROF", np.arange(1, n_prof + 1)),
            "TIME": ("N_PROF", pd.date_range("2026-06-01", periods=n_prof)),
            "LATITUDE": ("N_PROF", np.linspace(36.0, 40.0, n_prof)),
            "LONGITUDE": ("N_PROF", np.linspace(-5.0, 5.0, n_prof)),
            "DOXY_DATA_MODE": ("N_PROF", np.array(["R"] * n_prof)),
        },
        coords={"N_PROF": np.arange(n_prof), "N_LEVELS": np.arange(n_levels)},
    )


def _profile(**overrides) -> Profile:
    """Un singolo profilo argopy; `overrides` sostituisce variabili (array 1-D sui livelli)."""
    ds = _argo_ds(n_prof=1).isel(N_PROF=0)
    for name, values in overrides.items():
        ds[name] = ("N_LEVELS", np.asarray(values, dtype=float))
    return Profile(ds)


# ---------- Profile: costruzione ----------

def test_profile_squeezes_single_n_prof():
    p = Profile(_argo_ds(n_prof=1))
    assert "N_PROF" not in p.ds.dims
    assert p.values("TEMP").ndim == 1


def test_profile_accepts_dataset_without_n_prof():
    p = Profile(_argo_ds(n_prof=1).isel(N_PROF=0))
    assert p.values("TEMP").shape == (5,)


def test_profile_rejects_more_than_one_profile():
    with pytest.raises(ValueError, match="single profile"):
        Profile(_argo_ds(n_prof=2))


# ---------- Profile: metadati ----------

def test_profile_metadata_types():
    p = Profile(_argo_ds(n_prof=1))
    assert (p.wmo, p.cycle) == (6900000, 1)
    assert type(p.wmo) is int and type(p.cycle) is int
    assert p.time == pd.Timestamp("2026-06-01")
    assert isinstance(p.lat, float) and isinstance(p.lon, float)
    assert p.mode == "R"


def test_profile_has():
    p = _profile()
    assert p.has("DOXY")
    assert not p.has("CHLA")


def test_profile_values_missing_variable_raises():
    with pytest.raises(ValueError, match="CHLA"):
        _profile().values("CHLA")


# ---------- Profile: pres ----------

def test_pres_shared_argopy_format():
    p = _profile()
    np.testing.assert_array_equal(p.pres(), p.values("PRES"))
    np.testing.assert_array_equal(p.pres("DOXY"), p.values("PRES"))   # ricade su PRES


def test_pres_per_variable_ogs_format():
    # formato OGS: ogni variabile ha la sua pressione, con lunghezze diverse
    ds = xr.Dataset({
        "PRES_TEMP": ("nTEMP", np.linspace(1, 300, 60)), "TEMP": ("nTEMP", np.full(60, 15.0)),
        "PRES_DOXY": ("nDOXY", np.linspace(1, 120, 30)), "DOXY": ("nDOXY", np.full(30, 200.0)),
    })
    p = Profile(ds)
    assert p.pres("TEMP").shape == (60,)
    assert p.pres("DOXY").shape == (30,)
    assert p.pres("DOXY").max() == pytest.approx(120)


def test_pres_without_any_pressure_raises():
    ds = xr.Dataset({"DOXY": ("N_LEVELS", np.full(3, 200.0))})
    with pytest.raises(ValueError, match="PRES"):
        Profile(ds).pres("DOXY")


# ---------- Profile: max_pres ----------

def test_max_pres_ignores_nan_padding():
    # point2profile riempie con NaN i profili più corti: max_pres non deve diventare NaN
    p = _profile(PRES=[5, 50, 100, np.nan, np.nan])
    assert p.max_pres() == pytest.approx(100)


def test_max_pres_per_variable():
    # TEMP arriva a 500 dbar, DOXY solo fino a 100
    p = _profile(DOXY=[200, 200, np.nan, np.nan, np.nan], PRES=[5, 100, 200, 300, 500])
    assert p.max_pres() == pytest.approx(500)
    assert p.max_pres("TEMP") == pytest.approx(500)
    assert p.max_pres("DOXY") == pytest.approx(100)


def test_max_pres_returns_python_float():
    assert type(_profile().max_pres("DOXY")) is float


def test_max_pres_all_nan_variable_raises():
    with pytest.raises(ValueError):
        _profile(DOXY=[np.nan] * 5).max_pres("DOXY")


# ---------- Profile: NetCDF ----------

def test_profile_netcdf_roundtrip(tmp_path):
    p = Profile(_argo_ds(n_prof=1))
    path = tmp_path / "profile.nc"
    p.to_netcdf(path)
    q = Profile.from_path(path)
    assert (q.wmo, q.cycle) == (p.wmo, p.cycle)
    np.testing.assert_allclose(q.values("DOXY"), p.values("DOXY"))


# ---------- Profiles: costruzione ----------

def test_profiles_requires_n_prof():
    with pytest.raises(ValueError, match="N_PROF"):
        Profiles(_argo_ds(n_prof=1).isel(N_PROF=0))


def test_profiles_len_and_repr():
    profiles = Profiles(_argo_ds(n_prof=3))
    assert len(profiles) == 3
    assert repr(profiles).startswith("Profiles(n=3")


# ---------- Profiles: indicizzazione e iterazione ----------

@pytest.mark.parametrize("idx", [1, np.int64(1), -2])
def test_getitem_int_returns_profile(idx):
    p = Profiles(_argo_ds(n_prof=3))[idx]
    assert isinstance(p, Profile)
    assert p.wmo == 6900001


@pytest.mark.parametrize("idx", [slice(0, 2), [0, 2]])
def test_getitem_slice_or_list_returns_profiles(idx):
    sub = Profiles(_argo_ds(n_prof=3))[idx]
    assert isinstance(sub, Profiles)
    assert len(sub) == 2


def test_getitem_out_of_range_raises():
    with pytest.raises(IndexError):
        Profiles(_argo_ds(n_prof=3))[3]


def test_iter_yields_profiles_in_order():
    profiles = Profiles(_argo_ds(n_prof=3))
    items = list(profiles)
    assert all(isinstance(p, Profile) for p in items)
    assert [p.cycle for p in items] == [1, 2, 3]


# ---------- Profiles: keys / get ----------

def test_keys():
    assert Profiles(_argo_ds(n_prof=3)).keys() == [(6900000, 1), (6900001, 2), (6900002, 3)]


def test_keys_are_python_ints():
    wmo, cycle = Profiles(_argo_ds(n_prof=1)).keys()[0]
    assert type(wmo) is int and type(cycle) is int


def test_get_existing_and_missing():
    profiles = Profiles(_argo_ds(n_prof=3))
    p = profiles.get(6900002, 3)
    assert isinstance(p, Profile) and (p.wmo, p.cycle) == (6900002, 3)
    assert profiles.get(6900002, 99) is None


# ---------- Profiles: from_list ----------

def test_from_list_of_profiles():
    profiles = Profiles(_argo_ds(n_prof=3))
    rebuilt = Profiles.from_list([profiles[0], profiles[2]])
    assert len(rebuilt) == 2
    assert rebuilt.keys() == [(6900000, 1), (6900002, 3)]


def test_from_list_mixes_profiles_and_datasets():
    ds = _argo_ds(n_prof=2)
    rebuilt = Profiles.from_list([Profile(ds.isel(N_PROF=[0])), ds.isel(N_PROF=[1])])
    assert rebuilt.keys() == [(6900000, 1), (6900001, 2)]


def test_from_list_different_number_of_levels():
    # profili con un numero di livelli diverso: quelli più corti vengono riempiti con NaN
    short = Profile(_argo_ds(n_prof=1, n_levels=3))
    long = Profile(_argo_ds(n_prof=1, n_levels=5))
    rebuilt = Profiles.from_list([short, long])
    assert len(rebuilt) == 2
    assert rebuilt.ds.sizes["N_LEVELS"] == 5
    assert np.isnan(rebuilt[0].values("TEMP")[3:]).all()


def test_from_list_empty_raises():
    with pytest.raises(ValueError, match="Empty"):
        Profiles.from_list([])


# ---------- Profiles: apply ----------

def test_apply_transforms_dataset_and_returns_self():
    profiles = Profiles(_argo_ds(n_prof=2))

    def double_doxy(ds: xr.Dataset) -> xr.Dataset:
        return ds.assign(DOXY=ds["DOXY"] * 2)

    out = profiles.apply(double_doxy)
    assert out is profiles
    np.testing.assert_allclose(profiles[0].values("DOXY"), 400.0)

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from dataclasses import FrozenInstanceError
import loaders.argo_loader as argo_loader
from core.profiles import Profile, Profiles
from loaders.argo_loader import ArgopyLoader, BaseArgoLoader, Config


# ---------- Config / _set_config ----------

def test_config_defaults_and_frozen():
    cfg = Config()
    assert cfg.params == ("DOXY",) and cfg.backend is "pyarrow"
    with pytest.raises(FrozenInstanceError):
        cfg.mode = "expert"


def test_base_is_abstract():
    with pytest.raises(TypeError):
        BaseArgoLoader()


def test_set_config_overrides_do_not_mutate(mocks):
    loader = ArgopyLoader(Config(mode="standard"))
    new = loader._set_config(mode="expert")
    assert new.mode == "expert"
    assert loader.config.mode == "standard"


def test_set_config_explicit_config_has_priority(mocks):
    loader = ArgopyLoader(Config(cache=True))
    new = loader._set_config(Config(cache=False), mode="research")
    assert new.cache is False and new.mode == "research"


def test_set_config_unknown_override(mocks):
    with pytest.raises(TypeError):
        ArgopyLoader()._set_config(foo=1)


# ---------- __init__ ----------

def test_init_loads_index_and_sets_cache(mocks):
    loader = ArgopyLoader(cache_dir="tmp/cache")
    mocks["index_cls"].assert_called_once_with(index_file="bgc-s")
    mocks["idx"].load.assert_called_once()
    argo_loader.argopy.set_options.assert_called_once_with(cachedir="tmp/cache")
    argo_loader.argopy.clear_cache.assert_not_called()
    assert loader.idx is mocks["idx"]


def test_init_clear_cache(mocks):
    ArgopyLoader(clear_cache=True)
    argo_loader.argopy.clear_cache.assert_called_once()


def test_init_index_failure_gives_none(mocks):
    mocks["idx"].load.side_effect = ValueError("boom")
    assert ArgopyLoader().idx is None


# ---------- _build_fetcher ----------

def test_build_fetcher_pyarrow_passes_index(mocks):
    loader = ArgopyLoader()
    loader._build_fetcher(Config(params=("DOXY", "CHLA")))
    kwargs = mocks["fetcher_cls"].call_args.kwargs
    assert kwargs["params"] == ["DOXY", "CHLA"]       # tuple -> list
    assert kwargs["ds"] == "bgc"
    assert kwargs["indexfs"] is mocks["idx"]


def test_build_fetcher_pandas_no_index(mocks):
    ArgopyLoader()._build_fetcher(Config(backend="pandas"))
    assert "indexfs" not in mocks["fetcher_cls"].call_args.kwargs


def test_build_fetcher_pyarrow_without_index(mocks):
    mocks["idx"].load.side_effect = ValueError
    ArgopyLoader()._build_fetcher(Config())
    assert "indexfs" not in mocks["fetcher_cls"].call_args.kwargs


@pytest.mark.parametrize("value", ["pyarrow", "pandas"])
def test_backend_accepts_plain_strings(mocks, value):
    ArgopyLoader()._build_fetcher(Config(backend=value))   # non deve sollevare

# ---------- fetch_* ----------

def _argo_dataset(n_prof: int) -> xr.Dataset:
    """Piccolo dataset nel formato di point2profile (N_PROF x N_LEVELS)."""
    return xr.Dataset({
        "PRES": (("N_PROF", "N_LEVELS"), np.tile(np.arange(5.0), (n_prof, 1))),
        "PLATFORM_NUMBER": ("N_PROF", np.arange(6902746, 6902746 + n_prof)),
        "CYCLE_NUMBER": ("N_PROF", np.full(n_prof, 12)),
    })


def test_fetch_profiles_chain(mocks):
    ds = _argo_dataset(n_prof=3)
    mocks["fetcher"].data.argo.point2profile.return_value = ds
    region = (-5, 5, 36, 40, 0, 500, "2020-07-01", "2020-07-10")
    out = ArgopyLoader().fetch_profiles(region)
    mocks["fetcher"].region.assert_called_once_with(list(region))
    mocks["fetcher"].load.assert_called_once()
    assert isinstance(out, Profiles)
    assert out.ds is ds
    assert len(out) == 3


def test_fetch_profiles_overrides_reach_fetcher(mocks):
    mocks["fetcher"].data.argo.point2profile.return_value = _argo_dataset(n_prof=1)
    ArgopyLoader().fetch_profiles([0] * 8, mode="expert", cache=False)
    kwargs = mocks["fetcher_cls"].call_args.kwargs
    assert kwargs["mode"] == "expert" and kwargs["cache"] is False


def test_fetch_profile(mocks):
    mocks["fetcher"].data.argo.point2profile.return_value = _argo_dataset(n_prof=1)
    out = ArgopyLoader().fetch_profile(6902746, 12)
    mocks["fetcher"].profile.assert_called_once_with(6902746, 12)
    mocks["fetcher"].load.assert_called_once()
    assert isinstance(out, Profile)
    assert "N_PROF" not in out.ds.dims          # Profile toglie la dimensione N_PROF di lunghezza 1
    assert (out.wmo, out.cycle) == (6902746, 12)


# ---------- get_index_box ----------

def test_get_index_box(mocks):
    box = [-5, 5, 36, 40, "2020-07-01", "2020-07-10"]
    df = ArgopyLoader().get_index_box(box)
    mocks["idx"].query.box.assert_called_once_with(box)
    assert df is mocks["idx"].to_dataframe.return_value


def test_get_index_box_without_index(mocks):
    mocks["idx"].load.side_effect = ValueError
    with pytest.raises(AttributeError):   # oggi: errore poco chiaro
        ArgopyLoader().get_index_box([0] * 6)


# ---------- list_profiles ----------

def test_list_profiles(mocks):
    mocks["idx"].to_dataframe.return_value = pd.DataFrame({"wmo": [6902746, 6902747], "cyc": [12, 3]})
    assert ArgopyLoader().list_profiles([0] * 6) == [(6902746, 12), (6902747, 3)]

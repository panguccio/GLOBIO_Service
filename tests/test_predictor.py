import numpy as np
import pandas as pd
import pytest
import xarray as xr

from core.profiles import Profiles
from inference.predictor import BatchResult, GlobioPredictor, Prediction
import inference.predictor as predictor_module
from processing.preprocess_input import GlobioInput


@pytest.fixture
def predictor():
    # il modello è caricato in modo lazy: qui non servono i pesi
    return GlobioPredictor(target="CHLA", dataset="CORIOLIS", device="cpu")


# ---------- __init__ ----------

def test_invalid_key_raises():
    with pytest.raises(ValueError, match="not available"):
        GlobioPredictor(target="NITRATE", dataset="SEANOE")


def test_custom_paths_allow_unknown_key(tmp_path):
    p = GlobioPredictor(target="NITRATE", dataset="SEANOE",
                        weights_path=tmp_path / "w.pt", norm_path=tmp_path / "n.json")
    assert p.weights_path == tmp_path / "w.pt"


@pytest.mark.parametrize("target,dataset", [
    ("CHLA", "CORIOLIS"), ("CHLA", "SEANOE"), ("NITRATE", "CORIOLIS"),
])
def test_normalization_files_exist(target, dataset):
    assert GlobioPredictor(target=target, dataset=dataset).norm_path.is_file()


# ---------- extrapolated --------

@pytest.fixture
def fake_model(predictor, monkeypatch):
    monkeypatch.setattr(predictor, "_load", lambda: None)
    n = predictor.grid.size
    def fake_predict_mc(model, ds, n_samples, device):
        return {k: np.zeros((1, n)) for k in ("mean", "std", "deterministic")}
    monkeypatch.setattr(predictor_module, "predict_mc", fake_predict_mc)
    return predictor


def _predict(p, max_pres):
    x = list(np.zeros(p.grid.size))
    return p.predict(GlobioInput(wmo=1, cycle=1, year=2020, day_rad=1.0, lat=40.0, lon=10.0,
                     temp=x, psal=x, doxy=x, max_pres=max_pres))


@pytest.mark.parametrize("offset,expected", [(-50, True), (0, False), (10, False)])
def test_predict_extrapolated_flag(fake_model, offset, expected):
    max_pres = fake_model.grid.max() + offset
    pred = _predict(fake_model, max_pres)
    assert pred.extrapolated is expected
    assert pred.max_pres == max_pres


def test_predict_without_max_pres_is_not_extrapolated(fake_model):
    pred = _predict(fake_model, None)
    assert pred.extrapolated is False and pred.max_pres is None


# ---------- multiple profiles ----------

def test_batch_result_summary():
    p = Prediction(wmo=1, cycle=1, target="CHLA", grid=np.zeros(3), mean=np.zeros(3),
                   std=np.zeros(3), deterministic=np.zeros(3), extrapolated=True)
    failures = pd.DataFrame([{"wmo": 2, "cycle": 1, "reason": "missing variable", "message": ""}])
    res = BatchResult("CHLA", {(1, 1): p}, failures)
    s = res.summary()
    assert s["total"] == 2 and s["predicted"] == 1 and s["extrapolated"] == 1
    assert s["failed: missing variable"] == 1

def _profiles(depths, drop_doxy_at=None) -> Profiles:
    """Synthetic argopy-like Profiles: one profile per entry of `depths` (max pressure)."""
    n_levels = 300
    pres = np.full((len(depths), n_levels), np.nan)
    for i, d in enumerate(depths):
        pres[i] = np.linspace(1, d, n_levels)
    values = np.where(np.isfinite(pres), 10.0, np.nan)
    doxy = values.copy()
    if drop_doxy_at is not None:
        doxy[drop_doxy_at] = np.nan                       # profilo tutto NaN in DOXY
    n = len(depths)
    dims = ("N_PROF", "N_LEVELS")
    return Profiles(xr.Dataset({
        "PRES": (dims, pres), "TEMP": (dims, values), "PSAL": (dims, values), "DOXY": (dims, doxy),
        "PLATFORM_NUMBER": ("N_PROF", np.arange(1000, 1000 + n)),
        "CYCLE_NUMBER": ("N_PROF", np.ones(n, dtype=int)),
        "TIME": ("N_PROF", pd.date_range("2026-06-01", periods=n)),
        "LATITUDE": ("N_PROF", np.full(n, 40.0)),
        "LONGITUDE": ("N_PROF", np.full(n, 10.0)),
    }))


def test_predict_profiles_splits_predicted_and_failed(fake_model):
    profiles = _profiles(depths=[500, 100, 500], drop_doxy_at=2)
    res = fake_model.predict_profiles(profiles)

    assert set(res.predictions) == {(1000, 1), (1001, 1)}
    assert list(res.failures[["wmo", "cycle"]].itertuples(index=False, name=None)) == [(1002, 1)]
    assert res.failures.reason.iloc[0] == "empty after NaN removal"

    s = res.summary()
    assert s["total"] == 3 and s["predicted"] == 2 and s["failed"] == 1


def test_predict_profiles_missing_variable(fake_model):
    res = fake_model.predict_profiles(Profiles(_profiles(depths=[500]).ds.drop_vars("DOXY")))
    assert res.predictions == {}
    assert res.failures.reason.iloc[0] == "missing variable: DOXY"


def test_predict_profiles_no_failures_has_columns(fake_model):
    res = fake_model.predict_profiles(_profiles(depths=[500]))
    assert res.failures.empty
    assert "reason" in res.failures.columns


def test_predict_profiles_extrapolated_uses_shallowest_variable(fake_model):
    # TEMP e PSAL arrivano a 500 dbar, DOXY si ferma a 100: il profilo va segnato come estrapolato
    profiles = _profiles(depths=[500])
    doxy = profiles.ds["DOXY"].values.copy()
    doxy[profiles.ds["PRES"].values > 100] = np.nan
    profiles.ds["DOXY"] = (("N_PROF", "N_LEVELS"), doxy)

    pred = fake_model.predict_profiles(profiles).predictions[(1000, 1)]
    assert pred.extrapolated is True
    assert pred.max_pres <= 100

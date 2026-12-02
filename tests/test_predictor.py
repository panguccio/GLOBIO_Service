import numpy as np
import pandas as pd
import pytest
import xarray as xr

from core.profiles import Profiles
from inference.predictor import BatchResult, GlobioPredictor, Prediction
import inference.predictor as predictor_module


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


# ---------- discretize ----------

def test_discretize_output_on_grid(predictor):
    pres = np.linspace(0, predictor.grid.max() + 50, 500)
    out = predictor.discretize(pres * 2.0, pres)
    assert out.shape == predictor.grid.shape
    assert not np.isnan(out).any()


def test_discretize_linear_profile_is_preserved(predictor):
    # campioni simmetrici attorno a ogni livello: la media del bin è il valore al livello
    g = predictor.grid
    pres = np.sort(np.concatenate((g - 0.25, g + 0.25)))
    out = predictor.discretize(3.0 * pres + 1.0, pres)
    np.testing.assert_allclose(out[1:-1], 3.0 * predictor.grid[1:-1] + 1.0, atol=1e-6)


def test_discretize_unsorted_input(predictor):
    pres = np.arange(0, predictor.grid.max() + 1, 1.0)
    rng = np.random.default_rng(0)
    order = rng.permutation(pres.size)
    sorted_out = predictor.discretize(pres.copy(), pres)
    shuffled_out = predictor.discretize(pres[order], pres[order])
    np.testing.assert_allclose(sorted_out, shuffled_out)


def test_discretize_ignores_nan(predictor):
    pres = np.arange(0, predictor.grid.max() + 1, 1.0)
    values = pres.copy()
    values[::7] = np.nan
    out = predictor.discretize(values, pres)
    assert not np.isnan(out).any()


def test_discretize_all_nan_raises(predictor):
    pres = np.arange(0, predictor.grid.max() + 1, 1.0)
    with pytest.raises(ValueError, match="Empty profile"):
        predictor.discretize(np.full_like(pres, np.nan), pres)


def test_discretize_shallow_profile_is_extended(predictor):
    pres = np.arange(0, predictor.grid.max() / 2, 1.0)
    values = pres * 2.0
    out = predictor.discretize(values, pres)
    assert out.shape == predictor.grid.shape
    below = predictor.grid > pres.max()
    np.testing.assert_allclose(out[below], values[-1])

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
    x = np.zeros(p.grid.size)
    return p.predict(wmo=1, cycle=1, year=2020, day_rad=1.0, lat=40.0, lon=10.0,
                     temp=x, psal=x, doxy=x, max_pres=max_pres)


@pytest.mark.parametrize("offset,expected", [(-50, True), (0, False), (10, False)])
def test_predict_extrapolated_flag(fake_model, offset, expected):
    max_pres = fake_model.grid.max() + offset
    pred = _predict(fake_model, max_pres)
    assert pred.extrapolated is expected
    assert pred.max_pres == max_pres


def test_predict_without_max_pres_is_not_extrapolated(fake_model):
    pred = _predict(fake_model, None)
    assert pred.extrapolated is False and pred.max_pres is None

# ---------- smooth ----------

def test_smooth_constant_unchanged():
    values = np.full(20, 4.2)
    np.testing.assert_allclose(GlobioPredictor.smooth(values), values)


def test_smooth_keeps_edges_and_averages_centre():
    values = np.arange(10, dtype=float) ** 2
    out = GlobioPredictor.smooth(values, window=5)
    assert out.shape == values.shape
    np.testing.assert_array_equal(out[:2], values[:2])
    np.testing.assert_array_equal(out[-2:], values[-2:])
    assert out[2] == pytest.approx(values[0:5].mean())


def test_smooth_does_not_modify_input():
    values = np.arange(10, dtype=float)
    copy = values.copy()
    GlobioPredictor.smooth(values ** 2)
    GlobioPredictor.smooth(values)
    np.testing.assert_array_equal(values, copy)


def test_smooth_window_too_large_raises():
    with pytest.raises(ValueError, match="window"):
        GlobioPredictor.smooth(np.arange(3, dtype=float), window=5)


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

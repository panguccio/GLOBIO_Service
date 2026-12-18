import numpy as np
import pytest

from core.profiles import Profiles
from inference.predictor import GlobioPredictor, PredictionFailure, PredictionSuccess, predictions_summary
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


# ---------- predict_profile, con un modello finto ----------

@pytest.fixture
def fake_model(predictor, monkeypatch):
    """Sostituisce le funzioni di globio: stesse forme dell'originale, (1 profilo, n livelli)."""
    monkeypatch.setattr(predictor, "_load", lambda: None)
    n = predictor.grid.size

    def fake_predict_mc(model, ds, n_samples, device):
        return {"mean": np.full((1, n), 1.0), "std": np.full((1, n), 0.1),
                "deterministic": np.full((1, n), 2.0)}

    def fake_predict(model, ds, device):
        return np.full((1, n), 2.0)

    monkeypatch.setattr(predictor_module, "predict_mc", fake_predict_mc)
    monkeypatch.setattr(predictor_module, "predict", fake_predict)
    return predictor


def test_predict_mc_has_mean_and_std(fake_model, make_profiles):
    pred = fake_model.predict_profile(make_profiles([500])[0])
    assert isinstance(pred, PredictionSuccess)
    assert (pred.wmo, pred.cycle) == (1000, 1)
    assert pred.values.shape == fake_model.grid.shape      # 1-D, un valore per livello
    np.testing.assert_array_equal(pred.values, pred.mean)
    assert pred.std is not None


def test_predict_without_mc_uses_deterministic(fake_model, make_profiles):
    pred = fake_model.predict_profile(make_profiles([500])[0], mc=False)
    assert isinstance(pred, PredictionSuccess)
    assert pred.mean is None and pred.std is None
    assert pred.values.shape == fake_model.grid.shape
    np.testing.assert_array_equal(pred.values, pred.deterministic)


@pytest.mark.parametrize("depth,expected", [(100, True), (500, False)])
def test_predict_extrapolated_flag(fake_model, make_profiles, depth, expected):
    # la griglia CHLA arriva a 199 dbar
    pred = fake_model.predict_profile(make_profiles([depth])[0])
    assert pred.extrapolated is expected
    assert pred.max_pres == pytest.approx(depth)


def test_predict_extrapolated_uses_shallowest_variable(fake_model, make_profiles):
    # TEMP e PSAL arrivano a 500 dbar, DOXY si ferma a 100: il profilo va segnato come estrapolato
    profiles = make_profiles([500])
    doxy = profiles.ds["DOXY"].values.copy()
    doxy[profiles.ds["PRES"].values > 100] = np.nan
    profiles.ds["DOXY"] = (("N_PROF", "N_LEVELS"), doxy)

    pred = fake_model.predict_profile(profiles[0])
    assert pred.extrapolated is True
    assert pred.max_pres <= 100


def test_predict_empty_variable_is_failure(fake_model, make_profiles):
    pred = fake_model.predict_profile(make_profiles([500], drop_doxy_at=0)[0])
    assert isinstance(pred, PredictionFailure)
    assert pred.reason == "empty after NaN removal"


def test_predict_missing_variable_is_failure(fake_model, make_profiles):
    profiles = Profiles(make_profiles([500]).ds.drop_vars("DOXY"))
    pred = fake_model.predict_profile(profiles[0])
    assert isinstance(pred, PredictionFailure)
    assert pred.reason == "missing variable: DOXY"


# ---------- predict_profiles ----------

def test_predict_profiles_keeps_successes_and_failures(fake_model, make_profiles):
    res = fake_model.predict_profiles(make_profiles([500, 100, 500], drop_doxy_at=2))
    assert set(res) == {(1000, 1), (1001, 1), (1002, 1)}
    assert isinstance(res[(1000, 1)], PredictionSuccess)
    assert isinstance(res[(1001, 1)], PredictionSuccess)
    assert isinstance(res[(1002, 1)], PredictionFailure)

def test_predictions_summary(fake_model, make_profiles):
    res = fake_model.predict_profiles(make_profiles([500, 100, 500], drop_doxy_at=2))
    s = predictions_summary(res)
    assert s["total"] == 3 and s["predicted"] == 2 and s["failed"] == 1
    assert s["extrapolated"] == 1                      # quello da 100 dbar
    assert s["failed: empty after NaN removal"] == 1


def test_predictions_summary_without_failures(fake_model, make_profiles):
    s = predictions_summary(fake_model.predict_profiles(make_profiles([500])))
    assert s["failed"] == 0
    assert not any(k.startswith("failed: ") for k in s.index)
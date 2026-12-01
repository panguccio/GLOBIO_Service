import numpy as np
import pytest

from inference.predictor import GlobioPredictor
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
    out, max_pres = predictor.discretize(pres * 2.0, pres)
    assert out.shape == predictor.grid.shape
    assert not np.isnan(out).any()
    assert max_pres == pytest.approx(pres.max())


def test_discretize_linear_profile_is_preserved(predictor):
    # campioni simmetrici attorno a ogni livello: la media del bin è il valore al livello
    g = predictor.grid
    pres = np.sort(np.concatenate((g - 0.25, g + 0.25)))
    out, _ = predictor.discretize(3.0 * pres + 1.0, pres)
    np.testing.assert_allclose(out[1:-1], 3.0 * predictor.grid[1:-1] + 1.0, atol=1e-6)


def test_discretize_unsorted_input(predictor):
    pres = np.arange(0, predictor.grid.max() + 1, 1.0)
    rng = np.random.default_rng(0)
    order = rng.permutation(pres.size)
    sorted_out, _ = predictor.discretize(pres.copy(), pres)
    shuffled_out, _ = predictor.discretize(pres[order], pres[order])
    np.testing.assert_allclose(sorted_out, shuffled_out)


def test_discretize_ignores_nan(predictor):
    pres = np.arange(0, predictor.grid.max() + 1, 1.0)
    values = pres.copy()
    values[::7] = np.nan
    out, _ = predictor.discretize(values, pres)
    assert not np.isnan(out).any()


def test_discretize_all_nan_raises(predictor):
    pres = np.arange(0, predictor.grid.max() + 1, 1.0)
    with pytest.raises(ValueError, match="Empty profile"):
        predictor.discretize(np.full_like(pres, np.nan), pres)


def test_discretize_shallow_profile_is_extended(predictor):
    pres = np.arange(0, predictor.grid.max() / 2, 1.0)
    values = pres * 2.0
    out, max_pres = predictor.discretize(values, pres)
    assert out.shape == predictor.grid.shape
    assert max_pres == pres.max()
    below = predictor.grid > max_pres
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

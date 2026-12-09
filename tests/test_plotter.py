import matplotlib
matplotlib.use("Agg")

import numpy as np
import pytest
import xarray as xr
from core.profiles import Profile
import graphics.plotter as plotter
from inference.predictor import PredictionFailure, PredictionSuccess
from conftest import _make_profiles


@pytest.fixture(autouse=True)
def tmp_plot_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(plotter, "_DIR", tmp_path)
    return tmp_path


def make_prediction(target="CHLA", mc=True):
    g = np.arange(0, 200, 1.0)
    curve = np.exp(-g / 50)
    return PredictionSuccess(input_profile=_make_profiles([500])[0], target=target, grid=g,
                             deterministic=curve,
                             mean=curve if mc else None,
                             std=np.full_like(g, 0.05) if mc else None)


@pytest.mark.parametrize("var,expected", [
    ("CHLA", "mg m$^{-3}$"),
    ("NITRATE", "mmol m$^{-3}$"),
    ("DOXY", "mmol m$^{-3}$"),
    ("BBP700", "1e-3 m$^{-1}$"),
    ("UNKNOWN", ""),
])
def test_unit_label(var, expected):
    assert plotter.unit_label(var) == expected


@pytest.mark.parametrize("title", [
    "1902851-27: Predicted CHLA (MC mean)", "a/b\\c*?<>|\"", "",
])
def test_safe_filename_is_portable(title):
    name = plotter.safe_filename(title)
    assert name and all(c.isalnum() or c in "-_." for c in name)


def test_unique_path_adds_index(tmp_plot_dir):
    first = plotter.unique_path("x: y")
    first.touch()
    assert plotter.unique_path("x: y") == tmp_plot_dir / "x_y_1.png"


@pytest.mark.parametrize("target,unit", [("CHLA", "mg"), ("NITRATE", "mmol")])
def test_plot_prediction_saves_without_showing(target, unit, monkeypatch):
    shown = []
    monkeypatch.setattr(plotter.plt, "show", lambda: shown.append(True))
    path = plotter.plot_prediction(make_prediction(target))
    assert path.exists() and ":" not in path.name
    assert not shown


def test_plot_prediction_without_mc():
    assert plotter.plot_prediction(make_prediction(mc=False)).exists()


def test_plot_prediction_failure_returns_none(tmp_plot_dir):
    failure = PredictionFailure(input_profile=_make_profiles([500])[0], target="CHLA",
                                grid=np.arange(0, 200, 1.0), reason="other", message="")
    assert plotter.plot_prediction(failure) is None
    assert not any(tmp_plot_dir.iterdir())


def test_plot_prediction_with_observed_2d():
    obs = xr.Dataset({"CHLA": (("N_PROF", "N_LEVELS"), [[0.5, 0.3, 0.1]]),
                      "PRES": (("N_PROF", "N_LEVELS"), [[5.0, 50.0, 150.0]])})
    profile = Profile(obs)
    assert plotter.plot_prediction(make_prediction(), profile=profile).exists()


def test_plot_prediction_observed_without_target():
    obs = xr.Dataset({"PRES": ("N_LEVELS", [5.0, 50.0])})
    profile = Profile(obs)
    assert plotter.plot_prediction(make_prediction(), profile=profile).exists()

def test_plot_predictions_summary_saves():
    ok = make_prediction()
    failure = PredictionFailure(input_profile=_make_profiles([500])[0], target="CHLA",
                                grid=np.arange(0, 200, 1.0), reason="other", message="")
    assert plotter.plot_predictions_summary({(1, 1): ok, (2, 1): failure}).exists()

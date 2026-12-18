import numpy as np
import pytest

from inference.evaluation import evaluate, observed_on_grid
from inference.predictor import PredictionFailure, PredictionSuccess

GRID = np.arange(0, 200, 1.0)  # griglia CHLA


def _prediction(profile, value=1.5, std=1.0, mc=True):
    values = np.full_like(GRID, value)
    return PredictionSuccess(input_profile=profile, target="CHLA", grid=GRID,
                             deterministic=values,
                             mean=values if mc else None,
                             std=np.full_like(GRID, std) if mc else None)


def _key(p):
    return (p.wmo, p.cycle)


# ---------- observed_on_grid ----------

def test_observed_mask_covers_only_measured_range(make_profiles):
    # CHLA misurata da 0 a 100 dbar: i livelli più profondi non contano
    obs, mask = observed_on_grid(make_profiles([100], chla=1.0)[0], "CHLA", GRID)
    assert obs.shape == GRID.shape
    assert mask[GRID <= 100].all() and not mask[GRID > 100].any()


def test_observed_without_target_is_none(make_profiles):
    assert observed_on_grid(make_profiles([100])[0], "CHLA", GRID) is None


def test_observed_with_too_few_points_is_none(make_profiles):
    assert observed_on_grid(make_profiles([100], chla=1.0, n_levels=5)[0], "CHLA", GRID) is None


# ---------- evaluate ----------

def test_evaluate_errors(make_profiles):
    # osservato 1.0, predetto 1.5 ovunque: errore costante di +0.5
    profile = make_profiles([100], chla=1.0)[0]
    df = evaluate({_key(profile): _prediction(profile, value=1.5)})
    row = df.iloc[0]
    assert len(df) == 1 and (row.wmo, row.cycle) == (1000, 1)
    assert row.rmse == pytest.approx(0.5)
    assert row.mae == pytest.approx(0.5)
    assert row.bias == pytest.approx(0.5)            # positivo: sovrastima


def test_evaluate_ignores_levels_outside_observed_range(make_profiles):
    profile = make_profiles([100], chla=1.0)[0]
    pred = _prediction(profile, value=1.0)
    pred.mean[GRID > 100] = 99.0                      # sbagliato, ma dove non c'è osservato
    assert evaluate({_key(profile): pred}).iloc[0].rmse == pytest.approx(0.0)


@pytest.mark.parametrize("std,expected", [(1.0, 1.0), (0.1, 0.0)])
def test_evaluate_coverage(make_profiles, std, expected):
    # errore 0.5: dentro 1 sigma se sigma = 1, fuori se sigma = 0.1
    profile = make_profiles([100], chla=1.0)[0]
    row = evaluate({_key(profile): _prediction(profile, std=std)}).iloc[0]
    assert row.coverage_1sigma == pytest.approx(expected)


def test_evaluate_without_mc_has_no_coverage(make_profiles):
    profile = make_profiles([100], chla=1.0)[0]
    df = evaluate({_key(profile): _prediction(profile, mc=False)})
    assert df.iloc[0].rmse == pytest.approx(0.5)
    assert "coverage_1sigma" not in df.columns


def test_evaluate_skips_failures_and_profiles_without_target(make_profiles):
    with_chla = make_profiles([100], chla=1.0)[0]
    without_chla = make_profiles([100, 100])[1]
    failure = PredictionFailure(input_profile=with_chla, target="CHLA", grid=GRID,
                                reason="other", message="")
    df = evaluate({(1, 1): failure, _key(without_chla): _prediction(without_chla)})
    assert df.empty


def test_evaluate_uses_separate_observed_profiles(make_profiles):
    # input senza CHLA, osservato scaricato a parte
    inputs = make_profiles([100])
    observed = make_profiles([100], chla=1.0)
    df = evaluate({_key(inputs[0]): _prediction(inputs[0])}, observed=observed)
    assert len(df) == 1 and df.iloc[0].rmse == pytest.approx(0.5)

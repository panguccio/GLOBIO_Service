"""Confronto tra le predizioni del modello e i valori osservati della stessa variabile."""
import numpy as np
import pandas as pd

from core.profiles import Profile, Profiles
from inference.predictor import Prediction, PredictionSuccess
from processing.preprocess_input import discretize

MIN_POINTS = 10  # misure reali minime del target: sotto questa soglia l'errore non è significativo


def observed_on_grid(profile: Profile, target: str, grid: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Osservato portato sulla griglia del modello e maschera dei livelli dentro l'intervallo misurato.
    None se il profilo non ha almeno MIN_POINTS misure del target."""
    if not profile.has(target):
        return None
    values, pres = profile.values(target), profile.pres(target)
    valid = np.isfinite(values) & np.isfinite(pres)
    if valid.sum() < MIN_POINTS:
        return None
    mask = (grid >= pres[valid].min()) & (grid <= pres[valid].max())
    return discretize(values, pres, grid), mask


def profile_errors(pred: PredictionSuccess, observed: np.ndarray, mask: np.ndarray) -> dict:
    """Errori di un profilo, calcolati solo sui livelli dentro la maschera."""
    err = (pred.values - observed)[mask]
    out = {"rmse": float(np.sqrt(np.mean(err ** 2))),
           "mae": float(np.mean(np.abs(err))),
           "bias": float(np.mean(err))}                 # > 0: il modello sovrastima
    if pred.std is not None:                            # solo con MC dropout
        std = pred.std[mask]
        for k in (1, 2):                                # frazione di livelli dentro k sigma
            out[f"coverage_{k}sigma"] = float(np.mean(np.abs(err) <= k * std))
    return out


def evaluate(predictions: dict[tuple[int, int], Prediction], observed: Profiles | None = None) -> pd.DataFrame:
    """Una riga per ogni profilo predetto che ha abbastanza osservazioni del target.

    I valori osservati si prendono da `observed` se dato, altrimenti dal profilo di input."""
    rows = []
    for (wmo, cycle), pred in predictions.items():
        if not isinstance(pred, PredictionSuccess):
            continue
        profile = pred.input_profile if observed is None else observed.get(wmo, cycle)
        on_grid = None if profile is None else observed_on_grid(profile, pred.target, pred.grid)
        if on_grid is None:
            continue
        rows.append({"wmo": wmo, "cycle": cycle, "time": profile.time,
                     "lat": profile.lat, "lon": profile.lon,
                     "extrapolated": pred.extrapolated,
                     **profile_errors(pred, *on_grid)})
    return pd.DataFrame(rows)

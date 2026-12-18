from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from core.profiles import Profile, Profiles
from globio import (ProfileDataset, load_checkpoint, predict_mc, predict,
                    pressure_levels, resolve_norm_stats)
from processing.preprocess_input import prepare_profile, GlobioInput
from inference.load_models import WEIGHTS_DIR, download_weights

MODELS = Path(__file__).parent / "models"

FILES = {  # (target, dataset) -> (weights, normalization)
    ("CHLA", "CORIOLIS"): ("chla_global_profile_coriolis.pt", "CORIOLIS_CHLA.json"),
    ("CHLA", "SEANOE"): ("chla_global_profile_seanoe.pt", "SEANOE_CHLA.json"),
    ("NITRATE", "CORIOLIS"): ("nitrate_global_profile_coriolis.pt", "CORIOLIS_NITRATE.json"),
}

@dataclass
class Prediction:
    input_profile: Profile
    target: str
    grid: np.ndarray  # pressure levels [dbar]

    @property
    def wmo(self): return self.input_profile.wmo

    @property
    def cycle(self): return self.input_profile.cycle

@dataclass
class PredictionSuccess(Prediction):
    """Output of ProfilePredictor.predict (all arrays on the same 1-D grid)."""
    deterministic: np.ndarray  # eval-mode pass (dropout off), from globio.predict
    mean: np.ndarray | None = None  # MC-dropout mean
    std: np.ndarray | None = None  # MC-dropout st
    max_pres: float | None = None  # max observed pres
    extrapolated: bool = False  # true if a part of the prediction was filled

    @property
    def values(self):
        return self.deterministic if self.mean is None else self.mean

@dataclass
class PredictionFailure(Prediction):
    reason: str
    message: str

def predictions_summary(predictions: dict[tuple[int, int], Prediction]) -> pd.Series | pd.DataFrame:
    """Conteggio delle predizioni: riuscite, estrapolate, fallite (in totale e per motivo)."""
    successes = [p for p in predictions.values() if isinstance(p, PredictionSuccess)]
    failures = [p for p in predictions.values() if isinstance(p, PredictionFailure)]
    counts = pd.Series({
        "total": len(predictions),
        "predicted": len(successes),
        "extrapolated": sum(p.extrapolated for p in successes),
        "failed": len(failures),
    })
    reasons = pd.Series([p.reason for p in failures], dtype=str).value_counts()
    return pd.concat([counts, reasons.add_prefix("failed: ")])


def _failure_reason(e: Exception) -> str:
    """Short category of a preprocessing error, to group the failures."""
    if isinstance(e, KeyError):
        return f"missing variable: {e.args[0]}"
    msg = str(e)
    if msg.startswith("Empty profile"):
        return "empty after NaN removal"
    if msg.startswith("window must not exceed"):
        return "too few points for smoothing"
    return "other"


class GlobioPredictor:
    def __init__(self, target="CHLA", dataset="CORIOLIS", device=None,
                 weights_path=None, norm_path=None):
        key = (target.upper(), dataset.upper())
        if key not in FILES and (weights_path is None or norm_path is None):
            raise ValueError(f"{key} not available. Valid: {sorted(FILES)}")
        self.target, self.dataset = key
        w, n = FILES.get(key, (None, None))
        self.weights_path = Path(weights_path or WEIGHTS_DIR / w)
        self.norm_path = Path(norm_path or MODELS / "normalization" / n)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.grid = np.asarray(pressure_levels(self.target))
        self._model = self._stats = None

    def _load(self):
        if self._model is None:
            if not self.weights_path.exists() and self.weights_path.parent == WEIGHTS_DIR:
                download_weights([self.weights_path.name])
            self._model, info = load_checkpoint(self.weights_path, self.target, device=self.device)
            self._stats = resolve_norm_stats(info, self.norm_path)

    def _run_prediction(self, mc: bool, n_samples: int, profile: GlobioInput):
        ds = ProfileDataset.from_arrays(year=profile.year, day_rad=profile.day_rad, lat=profile.lat,
                                        lon=profile.lon,
                                        temp=profile.temp, psal=profile.psal, doxy=profile.doxy,
                                        variable=self.target, norm_stats=self._stats)
        if mc:
            prediction = predict_mc(self._model, ds, n_samples=n_samples, device=self.device)
        else:
            prediction = {"deterministic": predict(self._model, ds, device=self.device)}
        return {k: v[0] for k, v in prediction.items()}

    def predict_profile(self, profile: Profile, mc: bool = True, n_samples=100) -> Prediction:
        self._load()
        try:
            prep_profile = prepare_profile(profile, self.grid)
            prediction = self._run_prediction(mc, n_samples, prep_profile)
        except (ValueError, KeyError) as e:
            return PredictionFailure(input_profile=profile, target=self.target, grid=self.grid,
                                     message=str(e), reason=_failure_reason(e))
        max_pres = prep_profile.max_pres
        return PredictionSuccess(input_profile=profile, target=self.target, grid=self.grid,
                                 max_pres=max_pres, extrapolated=bool(max_pres < self.grid.max()),
                                 **prediction)

    def predict_profiles(self, profiles: Profiles, mc: bool = True, n_samples: int = 100) -> dict:
        predictions: dict[tuple[int, int], Prediction] = {}
        for profile in profiles:
            predictions[(profile.wmo, profile.cycle)] = self.predict_profile(profile, mc, n_samples)

        return predictions


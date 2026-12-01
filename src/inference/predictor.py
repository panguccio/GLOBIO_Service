from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import xarray as xr
from globio import (ProfileDataset, load_checkpoint, predict_mc,
                    pressure_levels, resolve_norm_stats, day_rad_from_date)

from inference.load_models import WEIGHTS_DIR, download_weights

MODELS = Path(__file__).parent / "models"

FILES = {  # (target, dataset) -> (weights, normalization)
    ("CHLA", "CORIOLIS"): ("chla_global_profile_coriolis.pt", "CORIOLIS_CHLA.json"),
    ("CHLA", "SEANOE"): ("chla_global_profile_seanoe.pt", "SEANOE_CHLA.json"),
    ("NITRATE", "CORIOLIS"): ("nitrate_global_profile_coriolis.pt", "CORIOLIS_NITRATE.json"),
}

VARIABLES = ("DOXY", "TEMP", "PSAL")


@dataclass
class Prediction:
    """Output of ProfilePredictor.predict (all arrays on the same 1-D grid)."""
    wmo: int
    cycle: int
    target: str
    grid: np.ndarray  # pressure levels [dbar]
    mean: np.ndarray  # MC-dropout mean
    std: np.ndarray  # MC-dropout std
    deterministic: np.ndarray  # eval-mode pass (dropout off), from globio.predict
    max_pres: float | None = None  # max observed pres
    extrapolated: bool = False  # true if a part of the prediction was filled


@dataclass
class BatchResult:
    target: str
    predictions: dict[tuple[int, int], Prediction]
    failures: pd.DataFrame

    def summary(self):
        n_extrapolated = sum(p.extrapolated for p in self.predictions.values())
        n_failed = len(self.failures)
        n_predicted = len(self.predictions)
        n_total = n_failed + n_predicted
        counts = pd.Series({
            "total": n_total,
            "predicted": n_predicted,
            "extrapolated": n_extrapolated,
            "failed": n_failed,
        })
        if self.failures.empty:
            return counts
        reasons = self.failures["reason"].value_counts().add_prefix("failed: ")
        return pd.concat([counts, reasons])

@dataclass
class GlobioInput:
    wmo: int
    cycle: int
    year: int
    day_rad: float
    lat: float
    lon: float
    temp: list
    psal: list
    doxy: list
    max_pres: float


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

    def predict(self, wmo: int, cycle: int, year: int, day_rad: float, lat: float, lon: float, temp: list | np.ndarray,
                psal: list | np.ndarray, doxy: list | np.ndarray, max_pres: float | None = None, n_samples=100):
        self._load()
        ds = ProfileDataset.from_arrays(year=year, day_rad=day_rad, lat=lat, lon=lon,
                                        temp=temp, psal=psal, doxy=doxy,
                                        variable=self.target, norm_stats=self._stats)
        p = predict_mc(self._model, ds, n_samples=n_samples, device=self.device)

        extrapolated = max_pres is not None and bool(max_pres < self.grid.max())

        return Prediction(wmo=wmo, cycle=cycle, target=self.target, grid=self.grid, mean=p["mean"][0], std=p["std"][0],
                          deterministic=p["deterministic"][0], max_pres=max_pres, extrapolated=extrapolated)

    def predict_profile(self, profile: xr.Dataset):
        self._load()

        return self.predict(**self.prepare_profile(profile))

    def predict_profiles(self, profiles: xr.Dataset, n_samples: int = 100) -> BatchResult:
        self._load()

        predictions: dict[tuple[int, int], Prediction] = {}
        failures = []
        for i in range(profiles.sizes["N_PROF"]):
            profile = profiles.isel(N_PROF=i)
            wmo = int(profile["PLATFORM_NUMBER"].values.item())
            cycle = int(profile["CYCLE_NUMBER"].values.item())

            try:
                inputs = self.prepare_profile(profiles.isel(N_PROF=i))
            except (ValueError, KeyError) as e:
                failures.append({
                    "wmo": wmo,
                    "cycle": cycle,
                    "time": pd.Timestamp(profile["TIME"].values.item()),
                    "lat": float(profile["LATITUDE"].values.item()),
                    "lon": float(profile["LONGITUDE"].values.item()),
                    "reason": _failure_reason(e),
                    "message": str(e)})
                continue

            predictions[(wmo, cycle)] = self.predict(**inputs, n_samples=n_samples)

        failures = pd.DataFrame(failures, columns=["wmo", "cycle", "time", "lat", "lon", "reason", "message"])
        return BatchResult(target=self.target, predictions=predictions, failures=failures)

    def prepare_profile(self, profile: xr.Dataset) -> dict:
        dataset = {}
        depths = []
        for variable in VARIABLES:
            if variable not in profile:
                raise KeyError(variable)
            try:
                pres = np.asarray(profile["PRES"].values, dtype=float)
            except KeyError:
                pres = np.asarray(profile[f"{variable}_PRES"].values, dtype=float)

            values = np.asarray(profile[variable].values)
            values, max_pres = self.discretize(values, pres)
            depths.append(max_pres)
            values = self.smooth(values)
            dataset[variable] = values

        wmo = profile["PLATFORM_NUMBER"].values.item()
        cycle = profile["CYCLE_NUMBER"].values.item()
        timestamp = pd.Timestamp(profile["TIME"].values.item())
        day_rad = day_rad_from_date(timestamp)
        year = int(timestamp.year)
        lat = profile["LATITUDE"].values.item()
        lon = profile["LONGITUDE"].values.item()

        max_pres = min(depths)
        return {"wmo": wmo, "cycle": cycle, "day_rad": day_rad, "lat": lat, "lon": lon, "max_pres": max_pres,
                "year": year, "temp": dataset["TEMP"], "psal": dataset["PSAL"], "doxy": dataset["DOXY"]}

    def discretize(self, values, pres):
        # clean nan
        mask = ~np.isnan(values) & np.isfinite(pres)
        values, pres = values[mask], pres[mask]
        if values.size == 0:
            raise ValueError("Empty profile after Nan removal.")

        order = np.argsort(pres)
        pres, values = pres[order], values[order]

        grid = self.grid
        max_pres = float(pres.max())

        mid = (grid[1:] + grid[:-1]) / 2
        lower = np.concatenate(([grid[0] - (grid[1] - grid[0]) / 2], mid))
        upper = np.concatenate((mid, [grid[-1] + (grid[-1] - grid[-2]) / 2]))

        out = np.interp(grid, pres, values)

        for i in range(len(grid)):
            near = (pres >= lower[i]) & (pres < upper[i])
            if near.any():
                out[i] = values[near].mean()
        return out, max_pres

    @staticmethod
    def smooth(values: np.ndarray, window: int = 5) -> np.ndarray:
        """Centred moving average; the window // 2 values at each end are kept."""
        if window > len(values):
            raise ValueError("window must not exceed the profile length")
        half = window // 2
        out = values.copy()
        out[half:len(values) - half] = np.convolve(
            values.astype(np.float64), np.ones(window) / window, mode="valid"
        )
        return out

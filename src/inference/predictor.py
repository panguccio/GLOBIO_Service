from pathlib import Path
import numpy as np
import pandas as pd
import torch
from globio import (ProfileDataset, load_checkpoint, predict_mc,
                    pressure_levels, resolve_norm_stats, day_rad_from_date)

MODELS = Path.cwd() / "models"

FILES = {  # (target, dataset) -> (weights, normalization)
    ("CHLA", "CORIOLIS"): ("chla_global_profile_coriolis.pt", "CORIOLIS_CHLA.json"),
    ("CHLA", "SEANOE"):   ("chla_global_profile_seanoe.pt",   "SEANOE_CHLA.json"),
    ("NITRATE", "CORIOLIS"): ("nitrate_global_profile_coriolis.pt", "CORIOLIS_NITRATE.json"),
}

VARIABLES = ("DOXY", "TEMP", "PSAL")


class GlobioPredictor:
    def __init__(self, target="CHLA", dataset="CORIOLIS", device=None,
                 weights_path=None, norm_path=None):
        key = (target.upper(), dataset.upper())
        if key not in FILES and (weights_path is None or norm_path is None):
            raise ValueError(f"{key} not available. Valid: {sorted(FILES)}")
        self.target, self.dataset = key
        w, n = FILES.get(key, (None, None))
        self.weights_path = Path(weights_path or MODELS / "weights" / w)
        self.norm_path = Path(norm_path or MODELS / "normalization" / n)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.grid = np.asarray(pressure_levels(self.target))
        self._model = self._stats = None

    def _load(self):
        if self._model is None:
            self._model, info = load_checkpoint(self.weights_path, self.target, device=self.device)
            self._stats = resolve_norm_stats(info, self.norm_path)

    def predict(self, year, day_rad, lat, lon, temp, psal, doxy, n_samples=100):
        self._load()
        ds = ProfileDataset.from_arrays(year=year, day_rad=day_rad, lat=lat, lon=lon,
                                        temp=temp, psal=psal, doxy=doxy,
                                        variable=self.target, norm_stats=self._stats)
        return predict_mc(self._model, ds, n_samples=n_samples, device=self.device)

    def predict_from_profile(self, profile):
        self._load()

        dataset = {}
        for variable in VARIABLES:
            try:
                pres = np.asarray(profile["PRES"].values[0], dtype=float)
            except KeyError:
                pres = np.asarray(profile[f"{variable}_PRES"].values[0], dtype=float)

            values = np.asarray(profile[variable].values[0])
            values = self.discretize(values, pres)
            values = self.moving_average(values)
            dataset[variable] = values

        timestamp = pd.Timestamp(profile["TIME"].values.item())
        day_rad = day_rad_from_date(timestamp)
        year = timestamp.year
        lat = profile["LATITUDE"].values.item()
        lon = profile["LONGITUDE"].values.item()

        return self.predict(year=year, day_rad=day_rad, lat=lat, lon=lon,
                     temp=dataset["TEMP"], psal=dataset["PSAL"], doxy=dataset["DOXY"])

    def discretize(self, values, pres):
        # clean nan
        mask = ~np.isnan(values) & np.isfinite(pres)
        values, pres = values[mask], pres[mask]
        if values.size == 0:
            raise ValueError("Empty profile after Nan removal.")

        order = np.argsort(pres)
        pres, values = pres[order], values[order]

        grid = self.grid
        if pres.max() < grid.max():
            raise ValueError(
                f"Invalid profile: up to {pres.max():.1f} dbar, "
                f"but must be up to {grid.max():.1f} dbar."
            )

        mid = (grid[1:] + grid[:-1]) / 2
        lower = np.concatenate(([grid[0] - (grid[1] - grid[0]) / 2], mid))
        upper = np.concatenate((mid, [grid[-1] + (grid[-1] - grid[-2]) / 2]))

        out = np.interp(grid, pres, values)

        for i in range(len(grid)):
            near = (pres >= lower[i]) & (pres < upper[i])
            if near.any():
                out[i] = values[near].mean()
        return out

    @staticmethod
    def moving_average(values: np.ndarray, window: int = 5) -> np.ndarray:
        """Centred moving average; the window // 2 values at each end are kept."""
        if window > len(values):
            raise ValueError("window must not exceed the profile length")
        half = window // 2
        out = values.copy()
        out[half:len(values) - half] = np.convolve(
            values.astype(np.float64), np.ones(window) / window, mode="valid"
        )
        return out


from dataclasses import dataclass

import numpy as np
import pandas as pd
from globio import day_rad_from_date

from core.profiles import Profile

VARIABLES = ("DOXY", "TEMP", "PSAL")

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

def prepare_profile(profile: Profile, grid: np.ndarray) -> GlobioInput:
    """Input del modello GLOBIO per un profilo: TEMP/PSAL/DOXY discretizzati e smussati sulla griglia."""
    dataset = {}
    depths = []
    for variable in VARIABLES:
        if not profile.has(variable):
            raise KeyError(variable)
        values = discretize(profile.values(variable), profile.pres(variable), grid)
        dataset[variable] = smooth(values)
        depths.append(profile.max_pres(variable))

    timestamp = profile.time
    return GlobioInput(wmo=profile.wmo, cycle=profile.cycle,
                        year=int(timestamp.year), day_rad=day_rad_from_date(timestamp),
                        lat=profile.lat, lon=profile.lon, max_pres=min(depths),
                        temp=dataset.get("TEMP", np.nan), psal=dataset.get("PSAL", np.nan), doxy=dataset.get("DOXY", np.nan))

def discretize(values: np.ndarray, pres: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Porta un profilo sulla griglia: media nel bin di ±½ passo, altrimenti interpolazione lineare."""
    mask = ~np.isnan(values) & np.isfinite(pres)
    values, pres = values[mask], pres[mask]
    if values.size == 0:
        raise ValueError("Empty profile after Nan removal.")

    order = np.argsort(pres)
    pres, values = pres[order], values[order]

    mid = (grid[1:] + grid[:-1]) / 2
    lower = np.concatenate(([grid[0] - (grid[1] - grid[0]) / 2], mid))
    upper = np.concatenate((mid, [grid[-1] + (grid[-1] - grid[-2]) / 2]))

    out = np.interp(grid, pres, values)
    for i in range(len(grid)):
        near = (pres >= lower[i]) & (pres < upper[i])
        if near.any():
            out[i] = values[near].mean()
    return out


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

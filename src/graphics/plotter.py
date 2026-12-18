import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from globio.constants import UNITS as _TARGET_UNITS
from inference.predictor import Prediction, PredictionFailure, PredictionSuccess, predictions_summary
from core.profiles import Profile

_DIR = Path(__file__).parent / 'plots'

# units of the input variables (after convert_mmol) + model targets (from globio)
UNITS = {"DOXY": "mmol m-3", "TEMP": "degC", "PSAL": "PSU", **_TARGET_UNITS}


def unit_label(var: str) -> str:
    unit = UNITS.get(var.upper())
    if unit is None:
        return ""
    return re.sub(r"\b([a-zA-Z]+)(-\d+)", r"\1$^{\2}$", unit)


def plot_profiles(profiles: dict[str, Profile | None], attr: str = "DOXY",
                  title: str | None = None, show: bool = False) -> Path:
    title = title or f"{attr.lower()} profiles"
    fig, ax = plt.subplots(figsize=(6, 8))

    for name, p in profiles.items():
        if p is None or p.ds is None:
            continue
        pres =  p.pres(attr)
        ax.plot(p.values(attr), pres, label=name)

    ax.invert_yaxis()
    ax.set(xlabel=f"{attr} ({unit_label(attr)})", ylabel="Pressure (dbar)", title=title)
    ax.grid(alpha=0.3)
    ax.legend()

    return _save(fig, title, show)


def plot_prediction(prediction: Prediction, profile: Profile | None = None,
                    title: str | None = None, show: bool = False) -> Path | None:
    if isinstance(prediction, PredictionFailure):
        return None
    title = title or f"{prediction.wmo}-{prediction.cycle} Predicted {prediction.target} (MC mean)"
    fig, ax = plt.subplots(figsize=(4, 6))

    g = prediction.grid
    if isinstance(prediction, PredictionSuccess):
        v, s = prediction.values, prediction.std
        ax.plot(v, g, color="C2", lw=2, label=f"Predicted {prediction.target}")
        if s is not None:
            ax.fill_betweenx(g, v - s, v + s, color="C2", alpha=0.3, lw=0)

    if profile is not None and profile.has(prediction.target):
        # works both with a single profile (1-D) and with N_PROF of size 1 (2-D)
        values = profile.values(prediction.target)
        pres = profile.pres(prediction.target)
        if values.size == pres.size and values.size > 0:
            ax.plot(values, pres, ".", color="C0", ms=4, label="original")

    ax.set_ylim(g.max(), 0)
    ax.set_xlabel(f"{prediction.target} [{unit_label(prediction.target)}]")
    ax.set_ylabel("pressure [dbar]")
    ax.set_title(title)
    ax.legend()

    return _save(fig, title, show)

def plot_predictions_summary(predictions: dict[tuple[int, int], Prediction],
                             title: str = "Predictions summary", show: bool = False) -> Path:
    s = predictions_summary(predictions).drop("total")
    fig, ax = plt.subplots(figsize=(6, 0.4 * len(s) + 1))
    ax.barh(s.index[::-1], s.values[::-1])
    ax.set(xlabel="profiles", title=f"{title} (n={len(predictions)})")
    return _save(fig, title, show)

def _save(fig, title: str, show: bool) -> Path:
    path = unique_path(title)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return path


def safe_filename(title: str) -> str:
    """Filename portable across OSes: only letters, digits, '-', '_' and '.'."""
    name = re.sub(r"[^\w.-]+", "_", title).strip("._")
    return name or "plot"


def unique_path(title: str) -> Path:
    """If the file already exists it adds an index."""
    path = _DIR / f"{safe_filename(title)}.png"
    candidate, i = path, 1
    while candidate.exists():
        candidate = path.with_stem(f"{path.stem}_{i}")
        i += 1
    return candidate

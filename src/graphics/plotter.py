import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from globio.constants import UNITS as _TARGET_UNITS
from src.core.profiles import Profiles

_DIR = Path(__file__).parent / 'plots'

# units of the input variables (after convert_mmol) + model targets (from globio)
UNITS = {"DOXY": "mmol m-3", "TEMP": "degC", "PSAL": "PSU", **_TARGET_UNITS}


def unit_label(var: str) -> str:
    """Matplotlib label for the unit of `var`, e.g. 'mmol m-3' -> 'mmol m$^{-3}$'."""
    unit = UNITS.get(var.upper())
    if unit is None:
        return ""
    return re.sub(r"\b([a-zA-Z]+)(-\d+)", r"\1$^{\2}$", unit)


def plot_profiles(profiles: dict[str, Profiles], attr: str = "DOXY",
                  title: str | None = None, show: bool = False) -> Path:
    """Overlay one profile per dataset: value on x, pressure on y (inverted).
    Returns the path of the saved figure."""
    title = title or f"{attr.lower()} profiles"
    fig, ax = plt.subplots(figsize=(6, 8))

    for name, p in profiles.items():
        if p.ds is None:
            continue
        pres =  p.pres(attr)
        ax.plot(np.asarray(pres["PRES"].values[0]),)
        ax.plot(p[attr].values, pres.values, label=name)

    ax.invert_yaxis()
    ax.set(xlabel=f"{attr} ({unit_label(attr)})", ylabel="Pressure (dbar)", title=title)
    ax.grid(alpha=0.3)
    ax.legend()

    return _save(fig, title, show)


def plot_prediction(result, observed: xr.Dataset | None = None,
                    title: str | None = None, show: bool = False) -> Path:
    """Plot the MC mean ±1/2 std of a Prediction, optionally vs. observed data.
    `observed` is the Argo profile (xarray) containing result.target and PRES.
    Returns the path of the saved figure."""
    title = title or f"{result.wmo}-{result.cycle} Predicted {result.target} (MC mean)"
    fig, ax = plt.subplots(figsize=(4, 6))

    g, m, s = result.grid, result.mean, result.std
    ax.fill_betweenx(g, m - 2 * s, m + 2 * s, color="C2", alpha=0.15, lw=0)
    ax.fill_betweenx(g, m - s, m + s, color="C2", alpha=0.3, lw=0)
    ax.plot(m, g, color="C2", lw=2, label=f"Predicted {result.target} (MC mean)")

    if observed is not None and result.target in observed:
        pres_name = f"PRES_{result.target}" if f"PRES_{result.target}" in observed else "PRES"
        # works both with a single profile (1-D) and with N_PROF of size 1 (2-D)
        values = np.asarray(observed[result.target].values, dtype=float).reshape(-1)
        pres = np.asarray(observed[pres_name].values, dtype=float).reshape(-1)
        if values.size == pres.size and values.size > 0:
            ax.plot(values, pres, ".", color="C0", ms=4, label="original")

    ax.set_ylim(g.max(), 0)
    ax.set_xlabel(f"{result.target} [{unit_label(result.target)}]")
    ax.set_ylabel("pressure [dbar]")
    ax.set_title(title)
    ax.legend()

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

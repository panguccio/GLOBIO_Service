from pathlib import Path

import matplotlib.pyplot as plt
import xarray as xr
import numpy as np

_DIR = Path(__file__).parent / 'plots'


def plot_profiles(profiles: dict[str, xr.Dataset | None], attr: str = "DOXY", title: str | None = None):
    title = title or f"{attr.lower()} profiles"

    """Overlay one profile per dataset: value on x, pressure on y (inverted)."""
    fig, ax = plt.subplots(figsize=(6, 8))

    for name, ds in profiles.items():
        pres = ds[f"PRES_{attr}"] if f"PRES_{attr}" in ds else ds["PRES"]
        ax.plot(ds[attr].values, pres.values, label=name)

    ax.invert_yaxis()
    ax.set(xlabel=f"{attr} (mmol m$^{{-3}}$)", ylabel="Pressure (dbar)", title=title)
    ax.grid(alpha=0.3)
    ax.legend()

    path = unique_path(title)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def plot_prediction(result, observed: xr.Dataset | None = None, title: str | None = None):
    """Plot the MC mean +-1/2 std of a PredictionResult, optionally vs. observed data.
    `observed` is the Argo profile (xarray) containing result.target and PRES.
    """
    fig, ax = plt.subplots(figsize=(4, 6))

    if title is None: title = f"{result.wmo}-{result.cycle}: Predicted {result.target} (MC mean)"

    g, m, s = result.grid, result.mean, result.std
    ax.fill_betweenx(g, m - 2 * s, m + 2 * s, color="C2", alpha=0.15, lw=0)
    ax.fill_betweenx(g, m - s, m + s, color="C2", alpha=0.3, lw=0)
    ax.plot(m, g, color="C2", lw=2, label=f"Predicted {result.target} (MC mean)")

    if observed is not None:
        try:
            values = observed[result.target].values[0]
            ax.plot(np.asarray(values),
                    np.asarray(observed["PRES"].values[0]),
                    ".", color="C0", ms=4, label="original")
        except IndexError:
            pass


    ax.set_ylim(g.max(), 0)
    ax.set_xlabel(f"{result.target} [mg m$^{{-3}}$]")
    ax.set_ylabel("pressure [dbar]")
    ax.legend()
    plt.title(label=title)

    path = unique_path(title)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def unique_path(title: str) -> Path:
    """If the file already exists it adds an index."""
    path = _DIR / Path(f"{title}.png")
    candidate, i = path, 1
    while candidate.exists():
        candidate = path.with_stem(f"{path.stem}_{i}")
        i += 1
    return candidate

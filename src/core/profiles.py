from __future__ import annotations
from pathlib import Path
from typing import Iterable, Callable
import pandas as pd
import numpy as np
import xarray as xr
from typing import Iterator, overload


class Profile:
    def __init__(self, ds: xr.Dataset):
        if "N_PROF" in ds.dims:
            if ds.sizes["N_PROF"] != 1:
                raise ValueError("Profile must contain a single profile; use Profiles.")
            ds = ds.isel(N_PROF=0)
        self.ds = ds

    def has(self, attribute: str) -> bool:
        return attribute in self.ds

    @property
    def mode(self):
        return self.ds["DOXY_DATA_MODE"].values.item()

    @property
    def wmo(self):
        return int(self.ds["PLATFORM_NUMBER"].values.item())

    @property
    def cycle(self):
        return int(self.ds["CYCLE_NUMBER"].values.item())

    @property
    def time(self) -> pd.Timestamp:
        return pd.Timestamp(self.ds["TIME"].values.item())

    @property
    def lat(self) -> float:
        return float(self.ds["LATITUDE"].values.item())

    @property
    def lon(self) -> float:
        return float(self.ds["LONGITUDE"].values.item())

    def values(self, variable: str) -> np.ndarray:
        try:
            return self.ds[variable].values
        except KeyError:
            raise ValueError(f"Variable {variable} is not available.")

    def pres(self, variable: str | None = None) -> np.ndarray:
        if variable is not None and f"PRES_{variable}" in self.ds:
            return np.asarray(self.values(f"PRES_{variable}"))
        return np.asarray(self.values("PRES"))

    def max_pres(self, variable: str | None = None) -> float:
        pres = self.pres(variable)
        if variable is None:
            return float(np.nanmax(pres))
        else:
            values = self.values(variable)
            mask = ~np.isnan(values) & np.isfinite(pres)
            pres = pres[mask]
            return float(np.nanmax(pres))

    def to_netcdf(self, path: Path):
        self.ds.to_netcdf(path=path, format="NETCDF4")

    @classmethod
    def from_path(cls, path: Path):
        with xr.open_dataset(path) as file:
            ds = file.load()
        return cls(ds)


class Profiles:
    def __init__(self, ds: xr.Dataset):
        if "N_PROF" not in ds.dims:
            raise ValueError("Profiles needs a dataset with an N_PROF dimension.")
        self.ds = ds

    def __len__(self):
        return self.ds.sizes["N_PROF"]

    @overload
    def __getitem__(self, idx: int | np.integer) -> Profile: ...

    @overload
    def __getitem__(self, idx: slice | list[int]) -> Profiles: ...

    def __getitem__(self, idx: int | np.integer | slice | list[int]) -> Profile | Profiles:
        if isinstance(idx, int | np.integer):
            return Profile(self.ds.isel(N_PROF=idx))
        return Profiles(self.ds.isel(N_PROF=idx))

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]

    def __repr__(self) -> str:
        return f"Profiles(n={len(self)}, variables={sorted(map(str, self.ds.data_vars))})"


    @classmethod
    def from_list(cls, items: Iterable[Profile | xr.Dataset]) -> Profiles:
        datasets = [p.ds if isinstance(p, Profile) else p for p in items]
        if not datasets:
            raise ValueError("Empty dataset: can't transform into Profiles.")

        datasets = [
            ds if "N_PROF" in ds.dims else ds.expand_dims("N_PROF")
            for ds in datasets
        ]

        ds = xr.concat(
            datasets,
            dim="N_PROF",
            data_vars="minimal",
            coords="minimal",
            compat="override",
            join="outer",
        )

        return cls(ds)

    def keys(self) -> list[tuple[int, int]]:
        wmo = self.ds["PLATFORM_NUMBER"].values.astype(int)
        cyc = self.ds["CYCLE_NUMBER"].values.astype(int)
        return list(zip(wmo.tolist(), cyc.tolist()))

    def get(self, wmo: int, cycle: int) -> Profile | None:
        try:
            return self[self.keys().index((wmo, cycle))]
        except ValueError:
            return None

    def apply(self, method: Callable[[xr.Dataset], xr.Dataset]):
        self.ds = method(self.ds)
        return self
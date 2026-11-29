from __future__ import annotations

from pathlib import Path
from typing import Iterable

import xarray as xr

class Profile:
    def __init__(self, ds: xr.Dataset):
        self.ds = ds

    def has(self, attribute: str) -> bool:
        return attribute in self.ds.dims

    def get(self, attribute: str) -> xr.DataArray:
        if attribute not in self.ds.dims:
            raise ValueError(f"Attribute {attribute} is not available.")
        return self.ds[attribute]

    @property
    def mode(self):
        return self.ds["DOXY_DATA_MODE"].values.item()

    @property
    def wmo(self):
        return self.ds["PLATFORM_NUMBER"].values.item()

    @property
    def cycle(self):
        return self.ds["CYCLE_NUMBER"].values.item()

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
            ds = ds.argo.point2profile()
        self.ds = ds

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

    def pres(self, attribute: str):
        return self.ds[f"PRES_{attribute}"] if f"PRES_{attribute}" in self.ds else self.ds["PRES"]

    def __len__(self):
        return self.ds.sizes["N_PROF"]

    def __getitem__(self, idx):
        return Profile(self.ds.isel(N_PROF=idx))

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]




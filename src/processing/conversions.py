import gsw
import xarray as xr
from datetime import datetime, timezone


def convert_mmol(data: xr.Dataset) -> xr.Dataset:
    """Convert DOXY and NITRATE from µmol/kg to mmol/m3."""
    ds = data.copy()

    psal, pres, lon, lat, temp = xr.broadcast(
        ds["PSAL"], ds["PRES"], ds["LONGITUDE"], ds["LATITUDE"], ds["TEMP"]
    )

    sa = gsw.SA_from_SP(psal.values, pres.values, lon.values, lat.values)
    ct = gsw.CT_from_t(sa, temp.values, pres.values)
    rho = gsw.rho(sa, ct, pres.values)

    # density come DataArray, così l'allineamento avviene per nome
    density = xr.DataArray(rho, dims=psal.dims, coords=psal.coords)

    converted = []
    for var in ("DOXY", "NITRATE"):
        if var not in ds or ds[var].attrs.get("units") == "mmol/m3":
            continue
        old_attrs = dict(ds[var].attrs)
        ds[var] = ds[var] * density / 1000      # µmol/kg * kg/m3 / 1000 = mmol/m3
        ds[var].attrs = old_attrs
        ds[var].attrs["units"] = "mmol/m3"
        converted.append(var)

    # history globale
    if converted:
        entry = f"{', '.join(converted)} converted from umol/kg to mmol/m3"
        old = ds.attrs.get("Processing_history")
        ds.attrs["Processing_history"] = f"{old}; {entry}" if old else entry

    return ds
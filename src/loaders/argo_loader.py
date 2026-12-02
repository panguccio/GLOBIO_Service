from abc import abstractmethod, ABC
from dataclasses import dataclass, replace
from typing import Sequence
import xarray as xr
from argopy import ArgoIndex, DataFetcher
import argopy
import requests
from core.profiles import Profiles, Profile


@dataclass(frozen=True)
class Config:
    params: tuple[str, ...] = ("DOXY",)
    mode: str = "standard"
    backend: str = "pyarrow"
    src: str = "erddap"
    cache: bool = True
    parallel: bool = False

def _src_available():
    url = "https://erddap.ifremer.fr/erddap"
    timeout = 10
    try:
        return requests.get(f"{url}/info/index.json", timeout=timeout).ok
    except requests.RequestException:
        return False


class BaseArgoLoader(ABC):
    """Common interface for all Argo loaders"""
    def __init__(self, config: Config | None = None):
        self.config = config if config is not None else Config()

    def _set_config(self, config: Config | None = None, **overrides) -> Config:
        return replace(config if config is not None else self.config, **overrides)

    @abstractmethod
    def fetch_profiles(self, region: Sequence[int | str], config: Config | None = None, **overrides) -> Profiles:
        ...
    @abstractmethod
    def fetch_profile(self, wmo: int, cycle: int, config: Config | None = None, **overrides) -> Profile:
        ...

class ArgopyLoader(BaseArgoLoader):
    DATASET = "bgc"
    INDEX_FILE = "bgc-s"

    def __init__(self, config: Config | None = None, cache_dir: str = "data/argopy-cache", clear_cache: bool = False):
        super().__init__(config)
        self._argopy_config(cache_dir, clear_cache)
        try:
            self.idx = ArgoIndex(index_file=self.INDEX_FILE)
            self.idx.load()
        except ValueError as err:
            self.idx = None

    @staticmethod
    def _argopy_config(cache_dir, clear_cache):
        argopy.set_options(cachedir=cache_dir)
        if clear_cache:
            argopy.clear_cache()

    def _build_fetcher(self, cfg: Config) -> DataFetcher:
        if not _src_available():
            raise RuntimeError("Erddap service is currently unavailable.")
        kwargs = dict(mode=cfg.mode, params=list(cfg.params),
                      cache=cfg.cache, parallel=cfg.parallel, ds=self.DATASET)
        if cfg.backend == "pyarrow" and self.idx is not None:
            kwargs["indexfs"] = self.idx
        return DataFetcher(**kwargs)

    def get_index_box(self, box):
        """Returns the dataframe for the box-area of interest."""
        self.idx.query.box(box)
        return self.idx.to_dataframe()

    def list_profiles(self, box) -> list[tuple[int, int]]:
        """(wmo, cycle) dei profili nell'indice dentro il box, senza scaricare i dati."""
        df = self.get_index_box(box)
        out = []
        for i in range(len(df)):
            out.append((int(df["wmo"].iloc[i]), int(df["cyc"].iloc[i])))
        return out

    def fetch_profiles(self, region: Sequence[int | str], config: Config | None = None, **overrides) -> Profiles:
        cfg = self._set_config(config, **overrides)
        fetcher = self._build_fetcher(cfg).region(list(region))
        fetcher.load()
        return Profiles(fetcher.data.argo.point2profile())

    def fetch_profile(self, wmo, cycle, config: Config | None = None, **overrides) -> Profile:
        cfg = self._set_config(config, **overrides)
        fetcher = self._build_fetcher(cfg).profile(wmo, cycle)
        fetcher.load()
        return Profile(fetcher.data.argo.point2profile())
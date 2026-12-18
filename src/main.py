import argparse
from datetime import datetime

from storage.memory_manager import MemoryManager
from loaders.argo_loader import ArgopyLoader, Config
from processing.conversions import convert_mmol
from processing.netcdf_formatter import convert_argo_to_standard
from graphics.plotter import plot_profiles, plot_prediction
from inference.predictor import GlobioPredictor, Prediction


def date_type(value: str) -> datetime:
    """Parse a CLI date string, raising ArgumentTypeError if invalid."""
    try:
        return datetime.strptime(value, "%Y-%m-%d")
    except ValueError as e:
        error_msg = f"Invalid date: {value!r}. Expected format: YYYY-MM-DD."
        raise argparse.ArgumentTypeError(error_msg) from e


def read_cli_args():
    parser = argparse.ArgumentParser(
        description=(
            "GLOBIO_Service is a wrapper around the GLOBIO model. It downloads "
            "BGC-Argo profiles for a geographic region and time interval from a "
            "remote repository, preprocesses them, saves them locally and runs "
            "GLOBIO inference on them."
        )
    )

    parser.add_argument(
        "--lon-min",
        type=float,
        required=True,
        help="Western boundary of the region to download, in decimal degrees east",
    )
    parser.add_argument(
        "--lon-max",
        type=float,
        required=True,
        help="Eastern boundary of the region to download, in decimal degrees east",
    )
    parser.add_argument(
        "--lat-min",
        type=float,
        required=True,
        help="Southern boundary of the region to download, in decimal degrees north",
    )
    parser.add_argument(
        "--lat-max",
        type=float,
        required=True,
        help="Northern boundary of the region to download, in decimal degrees north",
    )
    parser.add_argument(
        "--start-date",
        type=date_type,
        required=True,
        help="Start of the time interval to download, as YYYY-MM-DD",
    )
    parser.add_argument(
        "--end-date",
        type=date_type,
        required=True,
        help="End of the time interval to download, as YYYY-MM-DD"
    )

    args = parser.parse_args()
    if args.start_date > args.end_date:
        parser.error("--start-date must not be later than --end-date")
    return args


if __name__ == "__main__":
    args = read_cli_args()

    loader = ArgopyLoader()

    # load single profiles
    standard_profile = loader.fetch_profile(wmo=6901774, cycle=112)
    expert_profile = loader.fetch_profile(wmo=6901774, cycle=112, mode="expert")
    standard_profile.ds = convert_mmol(standard_profile.ds)

    # load multiple profiles from a region and a time interval
    start_date = args.start_date.strftime("%Y-%m-%d")
    end_date = args.end_date.strftime("%Y-%m-%d")
    region = [
        args.lon_min,
        args.lon_max,
        args.lat_min,
        args.lat_max,
        0,
        2000,
        start_date,
        end_date
    ]

    profiles = loader.fetch_profiles(region=region)
    profiles.apply(convert_mmol)

    print("Argo data downloaded. Saving in memory...")

    # preprocessing conversions
    profiles.apply(convert_mmol)
    profiles.apply(convert_argo_to_standard)

    # saving the profiles in memory
    memory = MemoryManager("data/test")
    memory.save_profiles(profiles=profiles, replace=True)

    # plotting a comparison of profiles
    name_profiles_ses = {
        "STANDARD": standard_profile,
        "EXPERT": expert_profile,
        "SUPERFLOAT": MemoryManager("data_example").load_profile(6901774, 112),
    }

    plot_profiles(profiles=name_profiles_ses, attr="DOXY", title=f"6901774_112", show=True)

    # inference on single profile
    predictor = GlobioPredictor(target="CHLA")
    prediction = predictor.predict_profile(standard_profile)

    # try to load actual data
    try:
        chla_profile = loader.fetch_profile(wmo=6901774, cycle=112, params=["CHLA"])
        plot_prediction(prediction, chla_profile, show=True)
    except Exception as e:
        print(e)

    plot_prediction(prediction, show=True)

"""This module is for different helping functions and classes."""

import os

from datasets import load_dataset


def load_data():
    """Function for loading data."""
    data_files = {
        "interactions": "interactions.csv",
        "item_price": "item_price.csv",
        "item_asset": "item_asset.csv",
        "item_subclass": "item_subclass.csv",
        "user_age": "user_age.csv",
        "user_region": "user_region.csv",
    }
    missing = [
        name
        for name, file in data_files.items()
        if not os.path.exists(os.path.join("data", file))
    ]
    if not missing:
        return

    os.makedirs("data", exist_ok=True)
    dataset = load_dataset("KenBars/item_rec", data_files=data_files, data_dir="data")

    for file_name in missing:
        dataset[file_name].to_csv(os.path.join("data", data_files[file_name]))  # type: ignore

import glob
import os
import json

base_path = "./data/different_types"
dir_names = glob.glob(f"{base_path}/*")
for dir_name in dir_names:
    case_name = dir_name.split("/")[-1]

    # Read the train test split
    with open(f"{base_path}/{case_name}/split.json", "r") as f:
        split = json.load(f)

    train_start, train_end = split["train"]

    os.system(
        " ".join(
            [
                "python optimize_cma.py",
                f"--base_path {base_path}",
                f"--case_name {case_name}",
                f"--train_start {train_start}",
                f"--train_end {train_end}",
            ]
        )
    )
import json
from pathlib import Path
from pprint import pprint

from datasets import load_dataset
from huggingface_hub import HfApi


DATASET_ID = "netop/TeleLogsAgent"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAVE_PATH = PROJECT_ROOT / "data/raw/telelogs_agent"


def main():

    # 1. Retrieve dataset revision.
    api = HfApi()

    info = api.dataset_info(
        repo_id=DATASET_ID,
        token=True,
    )

    revision = info.sha

    print("\n=== DATASET SOURCE ===")
    print("Dataset:", DATASET_ID)
    print("Revision:", revision)

    # 2. Download dataset.
    dataset = load_dataset(
        DATASET_ID,
        revision=revision,
        token=True,
    )

    print("\n=== DATASET OVERVIEW ===")
    print(dataset)

    metadata = {
        "dataset_id": DATASET_ID,
        "revision": revision,
        "splits": {},
    }

    # 3. Inspect each split.
    for split_name, split_data in dataset.items():

        print(f"\n=== SPLIT: {split_name} ===")
        print("Number of records:", len(split_data))

        print("\nColumn names:")
        pprint(split_data.column_names)

        print("\nFeatures:")
        pprint(split_data.features)

        metadata["splits"][split_name] = {
            "num_records": len(split_data),
            "features": split_data.features.to_dict(),
        }

        # Inspect field types without printing raw records.
        if len(split_data) > 0:

            sample = split_data[0]

            print("\n=== FIELD TYPES ===")

            for key, value in sample.items():

                print(f"{key}: {type(value).__name__}")

                if isinstance(value, (list, dict, str)):
                    print(f"  Length: {len(value)}")

                if isinstance(value, dict):
                    print(f"  Keys: {list(value.keys())}")

                if isinstance(value, list) and value:
                    print(
                        "  Element type:",
                        type(value[0]).__name__,
                    )

                    if isinstance(value[0], dict):
                        print(
                            "  Element keys:",
                            list(value[0].keys()),
                        )

    # 4. Inspect a training example, if available.
    if "train" in dataset and len(dataset["train"]) > 0:

        print("\n=== FIRST TRAINING RECORD ===")

        pprint(
            dataset["train"][0],
            width=100,
            depth=5,
        )

    else:
        print("\nNo training split available.")
        print("Skipping raw record inspection.")

    # 5. Save dataset and metadata.
    if not SAVE_PATH.exists():

        SAVE_PATH.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        dataset.save_to_disk(str(SAVE_PATH))

        metadata_path = (
            SAVE_PATH.parent / "telelogs_agent_metadata.json"
        )

        with metadata_path.open("w") as f:
            json.dump(metadata, f, indent=2)

        print("\nDataset saved to:", SAVE_PATH)
        print("Metadata saved to:", metadata_path)

    else:
        print("\nLocal dataset already exists.")
        print("Existing files were not overwritten.")


if __name__ == "__main__":
    main()
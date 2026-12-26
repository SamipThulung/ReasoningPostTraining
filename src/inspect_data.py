
import json
from pathlib import Path
from pprint import pprint

from datasets import load_dataset
from huggingface_hub import HfApi


DATASET_ID = "netop/TeleLogs"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAVE_PATH = PROJECT_ROOT / "data" / "raw" / "telelogs"


def main():
    # 1. Resolve the exact dataset revision.
    api = HfApi()

    info = api.dataset_info(
        repo_id=DATASET_ID,
        token=True,
    )

    revision = info.sha

    print("\n=== DATASET SOURCE ===")
    print("Dataset:", DATASET_ID)
    print("Revision:", revision)

    # 2. Download the dataset.
    dataset = load_dataset(
        DATASET_ID,
        revision=revision,
        token=True,
    )

    # 3. Inspect available splits.
    print("\n=== DATASET OVERVIEW ===")
    print(dataset)

    metadata = {
        "dataset_id": DATASET_ID,
        "revision": revision,
        "splits": {},
    }

    # 4. Inspect the schema of each split.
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

    # 5. Inspect one training record only.
    if "train" in dataset and len(dataset["train"]) > 0:
        sample = dataset["train"][0]

        print("\n=== FIRST TRAINING RECORD ===")
        pprint(sample, width=100, depth=3)

        print("\n=== FIELD TYPES ===")

        for key, value in sample.items():
            print(f"{key}: {type(value).__name__}")

    # 6. Save the dataset locally.
    if not SAVE_PATH.exists():
        dataset.save_to_disk(str(SAVE_PATH))
        print("\nDataset saved to:", SAVE_PATH)
    else:
        print("\nLocal dataset already exists.")
        print("Existing files were not overwritten.")
        return

    # 7. Save dataset provenance.
    metadata_path = SAVE_PATH.parent / "metadata.json"

    with metadata_path.open("w") as f:
        json.dump(metadata, f, indent=2)

    print("Metadata saved to:", metadata_path)


if __name__ == "__main__":
    main()

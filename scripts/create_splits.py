import json
import os
import re

import h5py
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MASK_DIR = os.path.join(PROJECT_ROOT, "Data", "TrainData", "mask")
SPLITS_DIR = os.path.join(PROJECT_ROOT, "configs", "splits")
RANDOM_SEED = 42


def extract_id(filename):
    match = re.fullmatch(r"mask_(\d+)\.h5", filename)
    return int(match.group(1)) if match else None


def main():
    os.makedirs(SPLITS_DIR, exist_ok=True)

    # 1. Gather all labeled sample IDs sorted numerically
    records = []
    for fname in os.listdir(MASK_DIR):
        sample_id = extract_id(fname)
        if sample_id is None:
            continue
        mask_path = os.path.join(MASK_DIR, fname)
        with h5py.File(mask_path, "r") as f:
            mask = f["mask"][:]
        ls_pixels = int(np.sum(mask == 1))
        records.append({"id": sample_id, "landslide_pixels": ls_pixels})

    df = pd.DataFrame(records).sort_values("id").reset_index(drop=True)
    assert len(df) == 3799, f"Expected 3799 masks, found {len(df)}"

    # 2. Assign stratification bins (0 = empty mask, 1..4 = positive quartiles)
    df["stratum"] = 0
    pos_mask = df["landslide_pixels"] > 0
    pos_bins, bin_edges = pd.qcut(
        df.loc[pos_mask, "landslide_pixels"],
        q=4,
        labels=[1, 2, 3, 4],
        retbins=True,
        duplicates="drop",
    )
    df.loc[pos_mask, "stratum"] = pos_bins.astype(int)

    # 3. Stratified 70% Train / 15% Val / 15% Test split
    train_df, temp_df = train_test_split(
        df,
        test_size=0.30,
        random_state=RANDOM_SEED,
        stratify=df["stratum"],
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        random_state=RANDOM_SEED,
        stratify=temp_df["stratum"],
    )

    train_ids = sorted(train_df["id"].tolist())
    val_ids = sorted(val_df["id"].tolist())
    test_ids = sorted(test_df["id"].tolist())

    # 4. Programmatic disjointness & completeness assertions
    train_set, val_set, test_set = set(train_ids), set(val_ids), set(test_ids)
    assert len(train_set & val_set) == 0, "Overlap detected between train and val!"
    assert len(train_set & test_set) == 0, "Overlap detected between train and test!"
    assert len(val_set & test_set) == 0, "Overlap detected between val and test!"
    assert len(train_ids) + len(val_ids) + len(test_ids) == len(df), "Split sizes do not sum to total!"

    # 5. Save manifests
    for split_name, id_list in [("train", train_ids), ("val", val_ids), ("test", test_ids)]:
        out_path = os.path.join(SPLITS_DIR, f"{split_name}.txt")
        with open(out_path, "w", encoding="utf-8") as f:
            for sid in id_list:
                f.write(f"{sid}\n")

    def summarize_strata(sub_df):
        counts = sub_df["stratum"].value_counts().sort_index().to_dict()
        return {str(k): int(v) for k, v in counts.items()}

    metadata = {
        "random_seed": RANDOM_SEED,
        "total_labeled_samples": int(len(df)),
        "split_ratios": {"train": 0.70, "val": 0.15, "test": 0.15},
        "split_counts": {
            "train": len(train_ids),
            "val": len(val_ids),
            "test": len(test_ids),
        },
        "disjointness_verified": True,
        "stratification_method": "0=empty_mask; 1-4=positive_tile_landslide_pixel_quartiles",
        "positive_quartile_pixel_edges": [float(x) for x in bin_edges],
        "strata_counts_per_split": {
            "train": summarize_strata(train_df),
            "val": summarize_strata(val_df),
            "test": summarize_strata(test_df),
        },
        "geographic_independence_status": "unavailable",
        "geographic_limitation_note": (
            "Task 10 audit confirmed HDF5 files contain no CRS, coordinates, bounds, or region IDs. "
            "Therefore, splits are stratified random rather than geographically grouped, and spatial "
            "autocorrelation between nearby tiles cannot be ruled out."
        ),
    }

    meta_path = os.path.join(SPLITS_DIR, "splits_metadata.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print("=" * 65)
    print("TASK 11: REPRODUCIBLE SPLITS CREATED")
    print("=" * 65)
    print(f"Total labeled tiles : {len(df)}")
    print(f"Train split (70%)   : {len(train_ids)} tiles -> configs/splits/train.txt")
    print(f"Val split   (15%)   : {len(val_ids)} tiles -> configs/splits/val.txt")
    print(f"Test split  (15%)   : {len(test_ids)} tiles -> configs/splits/test.txt")
    print(f"Disjointness check  : PASS (0 overlapping IDs)")
    print(f"Empty tiles (bin 0) : train={metadata['strata_counts_per_split']['train'].get('0', 0)}, "
          f"val={metadata['strata_counts_per_split']['val'].get('0', 0)}, "
          f"test={metadata['strata_counts_per_split']['test'].get('0', 0)}")
    print(f"Metadata saved to   : {meta_path}")
    print("=" * 65)


if __name__ == "__main__":
    main()

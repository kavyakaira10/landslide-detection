import glob
import hashlib
import json
import os
import re
from collections import defaultdict

import h5py
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "Data")
REPORT_PATH = os.path.join(PROJECT_ROOT, "reports", "dataset_audit.json")

CHANNEL_NAMES = [
    "B01 (Coastal Aerosol)",
    "B02 (Blue)",
    "B03 (Green)",
    "B04 (Red)",
    "B05 (Red Edge 1)",
    "B06 (Red Edge 2)",
    "B07 (Red Edge 3)",
    "B08 (NIR)",
    "B08A (Narrow NIR)",
    "B09 (Water Vapour)",
    "B11 (SWIR 1)",
    "B12 (SWIR 2)",
    "DEM (Elevation)",
    "Slope (Steepness)",
]


def extract_id(filename, prefix):
    match = re.fullmatch(rf"{prefix}_(\d+)\.h5", filename)
    return int(match.group(1)) if match else None


def inspect_hdf5_metadata(sample_paths):
    """Inspect file-level and dataset-level HDF5 attributes and keys."""
    metadata_records = []
    geo_keywords = {"crs", "transform", "bounds", "lat", "lon", "coord", "region", "geo", "epsg", "proj"}
    geo_metadata_found = False

    for label, path in sample_paths:
        with h5py.File(path, "r") as f:
            file_attrs = {k: str(v) for k, v in f.attrs.items()}
            keys = list(f.keys())
            dset_attrs = {}
            for k in keys:
                dset_attrs[k] = {ak: str(av) for ak, av in f[k].attrs.items()}

            all_attr_keys = set(file_attrs.keys())
            for ka in dset_attrs.values():
                all_attr_keys.update(ka.keys())

            if any(any(gk in ak.lower() for gk in geo_keywords) for ak in all_attr_keys):
                geo_metadata_found = True

            metadata_records.append({
                "split": label,
                "file": os.path.basename(path),
                "keys": keys,
                "file_attrs": file_attrs,
                "dataset_attrs": dset_attrs,
            })

    return {
        "geo_metadata_found": geo_metadata_found,
        "samples_inspected": metadata_records,
    }


def verify_train_pairing():
    """Verify exact 1-to-1 ID correspondence between TrainData images and masks."""
    img_dir = os.path.join(DATA_DIR, "TrainData", "img")
    mask_dir = os.path.join(DATA_DIR, "TrainData", "mask")

    img_files = os.listdir(img_dir)
    mask_files = os.listdir(mask_dir)

    img_ids = {extract_id(f, "image"): f for f in img_files if extract_id(f, "image") is not None}
    mask_ids = {extract_id(f, "mask"): f for f in mask_files if extract_id(f, "mask") is not None}

    unexpected_img = [f for f in img_files if extract_id(f, "image") is None]
    unexpected_mask = [f for f in mask_files if extract_id(f, "mask") is None]

    missing_masks = sorted(set(img_ids.keys()) - set(mask_ids.keys()))
    missing_images = sorted(set(mask_ids.keys()) - set(img_ids.keys()))
    paired_ids = sorted(set(img_ids.keys()) & set(mask_ids.keys()))

    return {
        "total_img_files": len(img_files),
        "total_mask_files": len(mask_files),
        "paired_count": len(paired_ids),
        "missing_masks_for_ids": missing_masks,
        "missing_images_for_ids": missing_images,
        "unexpected_img_filenames": unexpected_img,
        "unexpected_mask_filenames": unexpected_mask,
        "paired_ids": paired_ids,
        "img_ids_map": img_ids,
        "mask_ids_map": mask_ids,
    }


def scan_unlabeled_split(split_name, img_dir, hash_registry):
    """Audit every file in ValidData or TestData for integrity, shape, NaN/Inf, and duplicates."""
    files = sorted(glob.glob(os.path.join(img_dir, "*.h5")))
    corrupt = []
    shape_errors = []
    nan_files = []
    inf_files = []
    dtypes = set()

    for path in files:
        fname = os.path.basename(path)
        try:
            with h5py.File(path, "r") as f:
                if "img" not in f:
                    corrupt.append(f"{fname}: missing 'img' key")
                    continue
                arr = f["img"][:]
            dtypes.add(str(arr.dtype))
            if arr.shape != (128, 128, 14):
                shape_errors.append(f"{fname}: {arr.shape}")
            if np.isnan(arr).any():
                nan_files.append(fname)
            if np.isinf(arr).any():
                inf_files.append(fname)

            digest = hashlib.sha256(arr.tobytes()).hexdigest()
            hash_registry[digest].append(f"{split_name}/{fname}")
        except Exception as exc:
            corrupt.append(f"{fname}: {exc}")

    return {
        "file_count": len(files),
        "dtypes": sorted(dtypes),
        "corrupt_files": corrupt,
        "shape_errors": shape_errors,
        "nan_files": nan_files,
        "inf_files": inf_files,
    }


def audit_train_and_channels(pairing_info, hash_registry):
    """Verify binary masks, compute image hashes, and gather per-channel stats for channel ordering check."""
    img_dir = os.path.join(DATA_DIR, "TrainData", "img")
    mask_dir = os.path.join(DATA_DIR, "TrainData", "mask")

    paired_ids = pairing_info["paired_ids"]
    img_map = pairing_info["img_ids_map"]
    mask_map = pairing_info["mask_ids_map"]

    invalid_mask_values = []
    mask_dtypes = set()
    img_dtypes = set()
    corrupt_pairs = []

    ch_min = np.full(14, np.inf, dtype=np.float64)
    ch_max = np.full(14, -np.inf, dtype=np.float64)
    ch_sum = np.zeros(14, dtype=np.float64)
    ch_sum_sq = np.zeros(14, dtype=np.float64)
    total_pixels_per_ch = 0

    for idx, sample_id in enumerate(paired_ids):
        img_name = img_map[sample_id]
        mask_name = mask_map[sample_id]
        img_path = os.path.join(img_dir, img_name)
        mask_path = os.path.join(mask_dir, mask_name)

        try:
            with h5py.File(img_path, "r") as fi:
                arr = fi["img"][:]
            with h5py.File(mask_path, "r") as fm:
                mask = fm["mask"][:]

            img_dtypes.add(str(arr.dtype))
            mask_dtypes.add(str(mask.dtype))

            unique_vals = set(np.unique(mask).tolist())
            if not unique_vals.issubset({0, 1}):
                invalid_mask_values.append({"file": mask_name, "values": sorted(unique_vals)})

            digest = hashlib.sha256(arr.tobytes()).hexdigest()
            hash_registry[digest].append(f"TrainData/{img_name}")

            flat = arr.reshape(-1, 14)
            ch_min = np.minimum(ch_min, flat.min(axis=0))
            ch_max = np.maximum(ch_max, flat.max(axis=0))
            ch_sum += flat.sum(axis=0)
            ch_sum_sq += np.square(flat).sum(axis=0)
            total_pixels_per_ch += flat.shape[0]
        except Exception as exc:
            corrupt_pairs.append(f"id={sample_id}: {exc}")

        if (idx + 1) % 1000 == 0 or (idx + 1) == len(paired_ids):
            print(f"  Audited {idx + 1}/{len(paired_ids)} TrainData pairs...")

    ch_mean = ch_sum / total_pixels_per_ch
    ch_var = np.maximum((ch_sum_sq / total_pixels_per_ch) - np.square(ch_mean), 0.0)
    ch_std = np.sqrt(ch_var)

    channel_summary = []
    for i, name in enumerate(CHANNEL_NAMES):
        channel_summary.append({
            "index": i,
            "name": name,
            "min": round(float(ch_min[i]), 6),
            "max": round(float(ch_max[i]), 6),
            "mean": round(float(ch_mean[i]), 6),
            "std": round(float(ch_std[i]), 6),
        })

    return {
        "corrupt_pairs": corrupt_pairs,
        "img_dtypes": sorted(img_dtypes),
        "mask_dtypes": sorted(mask_dtypes),
        "invalid_mask_value_files": invalid_mask_values,
        "channel_summary": channel_summary,
    }


def main():
    os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)
    print("Running Task 10 Dataset Audit...")

    # 1. Inspect HDF5 metadata across splits
    sample_paths = [
        ("TrainData_img", os.path.join(DATA_DIR, "TrainData", "img", "image_1.h5")),
        ("TrainData_mask", os.path.join(DATA_DIR, "TrainData", "mask", "mask_1.h5")),
        ("ValidData_img", os.path.join(DATA_DIR, "ValidData", "img", "image_1.h5")),
        ("TestData_img", os.path.join(DATA_DIR, "TestData", "img", "image_1.h5")),
    ]
    metadata_audit = inspect_hdf5_metadata(sample_paths)

    # 2. Verify 1-to-1 ID pairing in TrainData
    pairing_info = verify_train_pairing()

    # 3. Audit all TrainData masks, hashes, and channel stats
    hash_registry = defaultdict(list)
    print("Scanning TrainData masks, hashes, and channel statistics...")
    train_audit = audit_train_and_channels(pairing_info, hash_registry)

    # 4. Full scan of ValidData & TestData
    print("Scanning all ValidData (245) and TestData (800) files...")
    valid_audit = scan_unlabeled_split("ValidData", os.path.join(DATA_DIR, "ValidData", "img"), hash_registry)
    test_audit = scan_unlabeled_split("TestData", os.path.join(DATA_DIR, "TestData", "img"), hash_registry)

    # 5. Analyze duplicates
    duplicate_groups = [paths for paths in hash_registry.values() if len(paths) > 1]

    report = {
        "hdf5_metadata_audit": metadata_audit,
        "train_pairing_audit": {
            "total_img_files": pairing_info["total_img_files"],
            "total_mask_files": pairing_info["total_mask_files"],
            "paired_count": pairing_info["paired_count"],
            "missing_masks_for_ids": pairing_info["missing_masks_for_ids"],
            "missing_images_for_ids": pairing_info["missing_images_for_ids"],
            "unexpected_img_filenames": pairing_info["unexpected_img_filenames"],
            "unexpected_mask_filenames": pairing_info["unexpected_mask_filenames"],
        },
        "train_integrity_and_channels": train_audit,
        "valid_data_audit": valid_audit,
        "test_data_audit": test_audit,
        "duplicate_analysis": {
            "total_unique_hashes": len(hash_registry),
            "duplicate_group_count": len(duplicate_groups),
            "duplicate_groups": duplicate_groups[:20],
        },
    }

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n" + "=" * 70)
    print("TASK 10 AUDIT SUMMARY")
    print("=" * 70)
    print(f"Geographic metadata found : {metadata_audit['geo_metadata_found']}")
    print(f"TrainData 1-to-1 pairs    : {pairing_info['paired_count']} (Missing masks: {len(pairing_info['missing_masks_for_ids'])}, Missing imgs: {len(pairing_info['missing_images_for_ids'])})")
    print(f"Invalid mask values       : {len(train_audit['invalid_mask_value_files'])}")
    print(f"ValidData ({valid_audit['file_count']} files)       : corrupt={len(valid_audit['corrupt_files'])}, shape_err={len(valid_audit['shape_errors'])}, nan={len(valid_audit['nan_files'])}, inf={len(valid_audit['inf_files'])}")
    print(f"TestData ({test_audit['file_count']} files)        : corrupt={len(test_audit['corrupt_files'])}, shape_err={len(test_audit['shape_errors'])}, nan={len(test_audit['nan_files'])}, inf={len(test_audit['inf_files'])}")
    print(f"Exact duplicate groups    : {len(duplicate_groups)}")
    print(f"Saved full audit JSON to  : {REPORT_PATH}")
    print("=" * 70)


if __name__ == "__main__":
    main()

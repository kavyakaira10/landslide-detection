import json
import os

import h5py
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMG_DIR = os.path.join(PROJECT_ROOT, "data", "TrainData", "img")
TRAIN_SPLIT_PATH = os.path.join(PROJECT_ROOT, "configs", "splits", "train.txt")
OUT_PATH = os.path.join(PROJECT_ROOT, "configs", "normalization_stats.json")

EPS = 1e-6
CHANNEL_ORDER = ['B01', 'B02', 'B03', 'B04', 'B05', 'B06', 'B07', 'B08', 'B09', 'B10', 'B11', 'B12', 'Slope', 'DEM']
CHANNEL_NAMES = ['B01 (Coastal Aerosol)', 'B02 (Blue)', 'B03 (Green)', 'B04 (Red)', 'B05 (Red Edge 1)', 'B06 (Red Edge 2)', 'B07 (Red Edge 3)', 'B08 (NIR)', 'B09 (Water Vapour)', 'B10 (Cirrus)', 'B11 (SWIR 1)', 'B12 (SWIR 2)', 'Slope (Steepness)', 'DEM (Elevation)']


def load_train_ids():
    with open(TRAIN_SPLIT_PATH, "r", encoding="utf-8") as f:
        return [int(line.strip()) for line in f if line.strip()]


def main():
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    train_ids = load_train_ids()
    num_channels = len(CHANNEL_ORDER)

    ch_min = np.full(num_channels, np.inf, dtype=np.float64)
    ch_max = np.full(num_channels, -np.inf, dtype=np.float64)
    ch_sum = np.zeros(num_channels, dtype=np.float64)
    ch_sum_sq = np.zeros(num_channels, dtype=np.float64)
    total_pixels = 0

    print(f"Fitting per-channel normalization stats strictly on train split ({len(train_ids)} tiles)...")
    for idx, sid in enumerate(train_ids):
        img_path = os.path.join(IMG_DIR, f"image_{sid}.h5")
        with h5py.File(img_path, "r") as f:
            arr = f["img"][:].astype(np.float64)

        assert arr.shape == (128, 128, num_channels), f"Unexpected shape {arr.shape} in image_{sid}.h5"
        flat = arr.reshape(-1, num_channels)
        ch_min = np.minimum(ch_min, flat.min(axis=0))
        ch_max = np.maximum(ch_max, flat.max(axis=0))
        ch_sum += flat.sum(axis=0)
        ch_sum_sq += np.square(flat).sum(axis=0)
        total_pixels += flat.shape[0]

        if (idx + 1) % 1000 == 0 or (idx + 1) == len(train_ids):
            print(f"  Processed {idx + 1}/{len(train_ids)} training tiles...")

    mean = ch_sum / total_pixels
    var = np.maximum((ch_sum_sq / total_pixels) - np.square(mean), 0.0)
    raw_std = np.sqrt(var)

    # Guard against constant or near-constant channels to prevent division-by-zero
    is_constant = (raw_std < EPS).tolist()
    safe_std = np.where(raw_std < EPS, 1.0, raw_std)

    assert not np.isnan(mean).any() and not np.isinf(mean).any(), "Invalid mean values!"
    assert not np.isnan(safe_std).any() and not np.isinf(safe_std).any(), "Invalid std values!"
    assert np.all(safe_std >= EPS), "Safe std check failed!"

    channels_detail = []
    for i in range(num_channels):
        channels_detail.append({
            "index": i,
            "code": CHANNEL_ORDER[i],
            "name": CHANNEL_NAMES[i],
            "group": "optical" if i < 12 else "terrain",
            "min": float(ch_min[i]),
            "max": float(ch_max[i]),
            "mean": float(mean[i]),
            "raw_std": float(raw_std[i]),
            "safe_std": float(safe_std[i]),
            "is_constant": bool(is_constant[i]),
        })

    payload = {
        "fit_split": "train",
        "num_train_tiles": len(train_ids),
        "pixels_per_channel": int(total_pixels),
        "eps": EPS,
        "normalization_formula": "(x - mean) / safe_std",
        "channel_order": CHANNEL_ORDER,
        "channel_names": CHANNEL_NAMES,
        "optical_indices": list(range(12)),
        "terrain_indices": [12, 13],
        "mean": [float(v) for v in mean],
        "raw_std": [float(v) for v in raw_std],
        "safe_std": [float(v) for v in safe_std],
        "min": [float(v) for v in ch_min],
        "max": [float(v) for v in ch_max],
        "is_constant": is_constant,
        "channels": channels_detail,
    }

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print("\n" + "=" * 75)
    print("TASK 13: TRAINING-ONLY NORMALIZATION STATS SAVED")
    print("=" * 75)
    print(f"{'Idx':<3} | {'Code':<5} | {'Mean':>10} | {'Raw Std':>10} | {'Safe Std':>10} | {'Const'}")
    print("-" * 75)
    for c in channels_detail:
        print(
            f"{c['index']:<3} | {c['code']:<5} | {c['mean']:>10.6f} | "
            f"{c['raw_std']:>10.6f} | {c['safe_std']:>10.6f} | {c['is_constant']}"
        )
    print("-" * 75)
    print(f"Constant channels detected: {sum(is_constant)} / {num_channels}")
    print(f"Saved config to: {OUT_PATH}")
    print("=" * 75)


if __name__ == "__main__":
    main()

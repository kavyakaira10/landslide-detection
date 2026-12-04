import csv
import json
import os

import cv2
import h5py
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MASK_DIR = os.path.join(PROJECT_ROOT, "data", "TrainData", "mask")
SPLITS_DIR = os.path.join(PROJECT_ROOT, "configs", "splits")
REPORTS_DIR = os.path.join(PROJECT_ROOT, "reports")


def load_split_ids(split_name):
    path = os.path.join(SPLITS_DIR, f"{split_name}.txt")
    with open(path, "r", encoding="utf-8") as f:
        return [int(line.strip()) for line in f if line.strip()]


def analyze_split(split_name, sample_ids):
    total_tiles = len(sample_ids)
    positive_tiles = 0
    empty_tiles = 0
    total_bg_pixels = 0
    total_ls_pixels = 0
    component_areas = []

    for sid in sample_ids:
        mask_path = os.path.join(MASK_DIR, f"mask_{sid}.h5")
        with h5py.File(mask_path, "r") as f:
            mask = f["mask"][:]

        ls_px = int(np.sum(mask == 1))
        bg_px = int(mask.size - ls_px)
        total_ls_pixels += ls_px
        total_bg_pixels += bg_px

        if ls_px > 0:
            positive_tiles += 1
            num_labels, _, stats, _ = cv2.connectedComponentsWithStats(
                mask.astype(np.uint8), connectivity=8
            )
            # Label 0 is background; labels 1..num_labels-1 are individual landslide regions
            if num_labels > 1:
                areas = stats[1:, cv2.CC_STAT_AREA].tolist()
                component_areas.extend(int(a) for a in areas)
        else:
            empty_tiles += 1

    total_pixels = total_bg_pixels + total_ls_pixels
    ls_pct = (total_ls_pixels / total_pixels) * 100.0
    bg_pct = (total_bg_pixels / total_pixels) * 100.0
    imbalance_ratio = total_bg_pixels / max(total_ls_pixels, 1)

    areas_arr = np.array(component_areas, dtype=np.int64)
    area_stats = {
        "component_count": int(len(areas_arr)),
        "min_px": int(areas_arr.min()) if len(areas_arr) else 0,
        "p25_px": float(np.percentile(areas_arr, 25)) if len(areas_arr) else 0.0,
        "median_px": float(np.median(areas_arr)) if len(areas_arr) else 0.0,
        "mean_px": float(areas_arr.mean()) if len(areas_arr) else 0.0,
        "p75_px": float(np.percentile(areas_arr, 75)) if len(areas_arr) else 0.0,
        "p90_px": float(np.percentile(areas_arr, 90)) if len(areas_arr) else 0.0,
        "max_px": int(areas_arr.max()) if len(areas_arr) else 0,
    }

    return {
        "split": split_name,
        "total_tiles": total_tiles,
        "positive_tiles": positive_tiles,
        "positive_tile_pct": round((positive_tiles / total_tiles) * 100.0, 2),
        "empty_tiles": empty_tiles,
        "empty_tile_pct": round((empty_tiles / total_tiles) * 100.0, 2),
        "total_pixels": total_pixels,
        "background_pixels": total_bg_pixels,
        "background_pct": round(bg_pct, 4),
        "landslide_pixels": total_ls_pixels,
        "landslide_pct": round(ls_pct, 4),
        "imbalance_ratio": round(imbalance_ratio, 2),
        "connected_components": area_stats,
        "_raw_areas": areas_arr,
    }


def main():
    os.makedirs(REPORTS_DIR, exist_ok=True)
    results = {}

    for split_name in ["train", "val", "test"]:
        ids = load_split_ids(split_name)
        print(f"Analyzing {split_name} split ({len(ids)} tiles)...")
        results[split_name] = analyze_split(split_name, ids)

    train = results["train"]["connected_components"]
    small_max = int(train["p25_px"])
    medium_max = int(train["p75_px"])
    for info in results.values():
        areas = info.pop("_raw_areas")
        info["connected_components"].update(
            small_components=int(np.sum(areas <= small_max)),
            medium_components=int(np.sum((areas > small_max) & (areas <= medium_max))),
            large_components=int(np.sum(areas > medium_max)),
        )
    summary = {
        "region_size_definition": {
            "basis": "Training component-area quartiles, rounded down to whole pixels",
            "connectivity": 8,
            "small_max_px": small_max,
            "medium_max_px": medium_max,
        },
        "splits": results,
    }

    json_path = os.path.join(REPORTS_DIR, "split_analysis.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    csv_path = os.path.join(REPORTS_DIR, "split_analysis.csv")
    csv_fields = [
        "split",
        "total_tiles",
        "positive_tiles",
        "positive_tile_pct",
        "empty_tiles",
        "empty_tile_pct",
        "total_pixels",
        "background_pixels",
        "landslide_pixels",
        "landslide_pct",
        "imbalance_ratio",
        "component_count",
        "comp_min_px",
        "comp_p25_px",
        "comp_median_px",
        "comp_mean_px",
        "comp_p75_px",
        "comp_p90_px",
        "comp_max_px",
        "small_components",
        "medium_components",
        "large_components",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        for split_name in ["train", "val", "test"]:
            s = results[split_name]
            cc = s["connected_components"]
            writer.writerow({
                "split": s["split"],
                "total_tiles": s["total_tiles"],
                "positive_tiles": s["positive_tiles"],
                "positive_tile_pct": s["positive_tile_pct"],
                "empty_tiles": s["empty_tiles"],
                "empty_tile_pct": s["empty_tile_pct"],
                "total_pixels": s["total_pixels"],
                "background_pixels": s["background_pixels"],
                "landslide_pixels": s["landslide_pixels"],
                "landslide_pct": s["landslide_pct"],
                "imbalance_ratio": s["imbalance_ratio"],
                "component_count": cc["component_count"],
                "comp_min_px": cc["min_px"],
                "comp_p25_px": round(cc["p25_px"], 2),
                "comp_median_px": round(cc["median_px"], 2),
                "comp_mean_px": round(cc["mean_px"], 2),
                "comp_p75_px": round(cc["p75_px"], 2),
                "comp_p90_px": round(cc["p90_px"], 2),
                "comp_max_px": cc["max_px"],
                "small_components": cc["small_components"],
                "medium_components": cc["medium_components"],
                "large_components": cc["large_components"],
            })

    print("\n" + "=" * 75)
    print("TASK 12: PER-SPLIT CLASS DISTRIBUTION & CONNECTED-COMPONENT SUMMARY")
    print("=" * 75)
    for split_name in ["train", "val", "test"]:
        s = results[split_name]
        cc = s["connected_components"]
        print(
            f"{split_name.upper():<5} | Tiles: {s['total_tiles']} "
            f"(Pos: {s['positive_tiles']} [{s['positive_tile_pct']}%], "
            f"Empty: {s['empty_tiles']} [{s['empty_tile_pct']}%]) | "
            f"LS Px: {s['landslide_pct']}% (1:{s['imbalance_ratio']})"
        )
        print(
            f"      | Regions: {cc['component_count']} | "
            f"Area px [min={cc['min_px']}, p25={cc['p25_px']:.1f}, "
            f"med={cc['median_px']:.1f}, p75={cc['p75_px']:.1f}, max={cc['max_px']}]"
        )
    print("-" * 75)
    print(f"Train-derived cutoffs: {small_max} and {medium_max} pixels")
    print(f"Saved JSON: {json_path}")
    print(f"Saved CSV : {csv_path}")
    print("=" * 75)


if __name__ == "__main__":
    main()

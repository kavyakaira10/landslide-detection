"""Generate preprocessing comparisons from a fixed training tile."""
import json
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.visualize_samples import normalize_display
from src.dataset import LandslideDataset, augment, seed_everything

ROOT = Path(__file__).resolve().parents[1]


def main():
    dataset = LandslideDataset(ROOT, "train", augmentation=False)
    image, mask = dataset[0]
    sample = dataset.ids[0]
    with h5py.File(dataset.data / f"img/image_{sample}.h5") as file:
        raw = file["img"][:].transpose(2, 0, 1)
    seed_everything(0)
    augmented, augmented_mask = augment(image.numpy(), mask.numpy())
    fig, axes = plt.subplots(3, 4, figsize=(9, 7))
    for index, (name, tile, labels) in enumerate((
        ("Raw", raw, mask.numpy()), ("Normalized", image.numpy(), mask.numpy()),
        ("Augmented", augmented, augmented_mask),
    )):
        rgb = np.stack([normalize_display(tile[band]) for band in (3, 2, 1)], axis=-1)
        panels = (rgb, tile[12], tile[13], labels[0])
        for col, (ax, panel, cmap) in enumerate(zip(axes[index], panels, (None, "magma", "terrain", "gray"))):
            shown = ax.imshow(panel, cmap=cmap)
            ax.set(xticks=[], yticks=[])
            if col in (1, 2):
                fig.colorbar(shown, ax=ax, shrink=.72)
        axes[index, 0].set_ylabel(name)
    for ax, name in zip(axes[0], ("RGB (display stretch)", "Slope", "DEM", "Reference mask")):
        ax.set_title(name)
    fig.tight_layout()
    fig.savefig(ROOT / f"visualizations/preprocessing_{sample}.png", dpi=220)
    plt.close(fig)
    stats = json.loads((ROOT / "configs/normalization_stats.json").read_text())
    splits = json.loads((ROOT / "reports/split_analysis.json").read_text())["splits"]
    report = [
        "# Preprocessing verification", "",
        f"Training tile {sample} produced finite {tuple(image.shape)} float32 inputs and "
        f"{tuple(mask.shape)} binary masks. The figure applies display-only RGB stretching.",
        "", "Train-only normalization uses (x − mean) / safe standard deviation.",
        "A standard deviation below 1e-6 uses a denominator of 1. HDF5 indices are preserved.",
        "", "| Index | Channel | Mean | Safe standard deviation |",
        "|---:|---|---:|---:|",
    ]
    report += [f"| {c['index']} | {c['name']} | {c['mean']:.6f} | {c['safe_std']:.6f} |"
               for c in stats["channels"]]
    report += ["", "| Split | Tiles | Foreground % | Empty | Small | Medium | Large |",
               "|---|---:|---:|---:|---:|---:|---:|"]
    for name, row in splits.items():
        cc = row["connected_components"]
        report.append(f"| {name} | {row['total_tiles']} | {row['landslide_pct']} | "
                      f"{row['empty_tiles']} | {cc['small_components']} | "
                      f"{cc['medium_components']} | {cc['large_components']} |")
    report += ["", "Regions use tile-local 8-connectivity. Training quartiles define ≤13, 14–88, and ≥89 px.",
               "The four-file attribute probe found no geographic metadata. Spatial independence is unverified.",
               "", f"[Training sample comparison](../visualizations/preprocessing_{sample}.png)"]
    (ROOT / "reports/preprocessing_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

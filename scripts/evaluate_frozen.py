"""Freeze validation decisions, then evaluate each checkpoint on the local holdout once."""
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.dataset import make_loader
from src.metrics import evaluate
from src.models.unet import UNet
from src.training import predict
from scripts.run_experiments import CHECKPOINTS, RESULTS, ROOT, VARIANTS, digest, write_csv, write_json


def freeze():
    protocol = json.loads((RESULTS / "training_protocol.json").read_text())
    runs = [json.loads((RESULTS / f"{variant}_run.json").read_text())
            for variant in VARIANTS if (RESULTS / f"{variant}_run.json").exists()]
    if not set(VARIANTS[:2]).issubset(run["variant"] for run in runs):
        raise RuntimeError("Both mandatory runs must finish before freezing")
    validation = []
    for run in runs:
        with (RESULTS / f"{run['variant']}_validation.csv").open(newline="") as file:
            selected = next(row for row in csv.DictReader(file)
                            if float(row["threshold"]) == run["threshold"])
        validation.append((run["variant"], float(selected["f1"])))
    payload = {
        "runs": runs, "validation_best_variant": max(validation, key=lambda pair: pair[1])[0],
        "validation_selected_f1": dict(validation), "data_sha256": protocol["data_sha256"],
        "region_cutoffs_px": [13, 88], "connectivity": 8,
        "region_iou_thresholds": [0.25, 0.5], "common_threshold": 0.5,
        "matching": "maximum cardinality, then summed IoU; one-to-one within tile",
        "evaluation_source_sha256": {name: digest(ROOT / name)
            for name in ("src/metrics.py", "scripts/evaluate_frozen.py", "src/preprocessing.py",
                         "src/dataset.py", "src/models/unet.py", "src/training.py")},
    }
    path = RESULTS / "freeze.json"
    if path.exists():
        if json.loads(path.read_text()) != payload:
            raise RuntimeError("Current protocol differs from freeze")
    for name, expected in (payload["data_sha256"] | payload["evaluation_source_sha256"]).items():
        if digest(ROOT / name) != expected:
            raise RuntimeError(f"Frozen input changed: {name}")
    for run in runs:
        if digest(CHECKPOINTS / f"{run['variant']}.pth") != run["checkpoint_sha256"]:
            raise RuntimeError(f"Frozen checkpoint changed: {run['variant']}")
    if not path.exists():
        write_json(path, payload)
    return payload


def qualitative(loader, masks, predictions, runs):
    # Fixed example rules based on labels only.
    area = masks.sum(axis=(1, 2))
    indices = [int(np.flatnonzero(area == 0)[0])]
    indices += [int(np.argmin(np.where(area > 0, abs(area - goal), np.inf)))
                for goal in (164, 819, 3277)]
    titles = ["Fixed empty", "Fixed ~1%", "Fixed ~5%", "Fixed ~20%"]
    binary = np.stack([p >= run["threshold"] for p, run in zip(predictions, runs)])
    fp = (binary & ~masks).sum(axis=(0, 2, 3))
    fn = (~binary & masks).sum(axis=(0, 2, 3))
    worst_empty = int(np.argmax(np.where(area == 0, fp, -1)))
    worst_miss = int(np.argmax(fn))
    for index, title in ((worst_empty, "High empty FP"), (worst_miss, "High FN")):
        if index not in indices:
            indices.append(index)
            titles.append(title)
    fig, axes = plt.subplots(len(indices), len(runs) + 2, figsize=(9, 1.65 * len(indices)), squeeze=False)
    for row, index in enumerate(indices):
        image, _ = loader.dataset[index]
        rgb = image[[3, 2, 1]].numpy().transpose(1, 2, 0)
        lo, hi = np.percentile(rgb, (2, 98), axis=(0, 1))
        rgb = np.clip((rgb - lo) / np.maximum(hi - lo, 1e-6), 0, 1)
        axes[row, 0].imshow(rgb)
        axes[row, 0].set_ylabel(f"{titles[row]}\nTile {loader.dataset.ids[index]}", fontsize=8)
        axes[row, 1].imshow(masks[index], cmap="gray", vmin=0, vmax=1)
        for col, (run, probability) in enumerate(zip(runs, predictions), 2):
            target = masks[index]
            binary = probability[index] >= run["threshold"]
            error = np.zeros((*target.shape, 3))
            error[target & binary] = (0.9, 0.9, 0.9)
            error[~target & binary] = (0.9, 0.28, 0.18)
            error[target & ~binary] = (0.2, 0.55, 0.95)
            axes[row, col].imshow(error)
        for ax in axes[row]:
            ax.set(xticks=[], yticks=[])
    for ax, name in zip(axes[0], ["RGB", "Reference"] + [run["variant"] for run in runs]):
        ax.set_title(name)
    fig.text(0.5, 0.01, "White: true positive    Red: false positive    Blue: false negative", ha="center")
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    fig.savefig(RESULTS / "qualitative.png", dpi=300)
    plt.close(fig)


def main():
    if (RESULTS / "experiments_summary.json").exists():
        raise RuntimeError("Held-out evaluation already completed")
    frozen = freeze()
    runs = frozen["runs"]
    loader = make_loader(ROOT, "test", workers=runs[0]["workers"])
    model = UNet().cuda()
    rows, predictions = [], []
    for run in runs:
        variant = run["variant"]
        cache = CHECKPOINTS / f"{variant}_holdout.npz"
        freeze_hash = digest(RESULTS / "freeze.json")
        if cache.exists():
            with np.load(cache, allow_pickle=False) as saved:
                if saved["freeze_hash"].item() != freeze_hash:
                    raise RuntimeError(f"Cached predictions differ from the experiment freeze: {variant}")
                probability, masks = saved["probability"], saved["masks"]
        else:
            model.load_state_dict(torch.load(CHECKPOINTS / f"{variant}.pth", weights_only=True))
            probability, masks = predict(model, loader)
            scratch = cache.with_suffix(".tmp")
            with scratch.open("wb") as file:
                np.savez(file, probability=probability, masks=masks, freeze_hash=freeze_hash)
            scratch.replace(cache)
        predictions.append(probability)
        for label, threshold in (("common", 0.5), ("validation_selected", run["threshold"])):
            rows.append({"variant": variant, "operating_point": label, "threshold": threshold,
                         **evaluate(probability, masks, threshold),
                         **{key: run[key] for key in ("training_seconds", "inference_ms", "parameters")}})
    qualitative(loader, masks, predictions, runs)
    write_csv(RESULTS / "experiments_summary.csv", rows)
    write_json(RESULTS / "experiments_summary.json", rows)


if __name__ == "__main__":
    main()

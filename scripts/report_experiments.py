"""Build manuscript results and publication figures from frozen run artifacts."""
import csv
import json
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.run_experiments import RESULTS, ROOT

LABELS = {"bce": "BCE", "bce_dice": "BCE + Dice", "focal": "Focal"}
SIZES = ("small", "medium", "large")


def pct(value):
    return "—" if value is None else f"{100 * value:.2f}%"


def figure(fig, name):
    fig.tight_layout()
    fig.savefig(RESULTS / f"{name}.png", dpi=300)
    fig.savefig(RESULTS / f"{name}.svg")
    plt.close(fig)


def protocol_figure():
    fig, ax = plt.subplots(figsize=(8.5, 3.4))
    ax.set(xlim=(0, 10), ylim=(0, 4))
    ax.axis("off")
    steps = [
        (1.4, 3.2, "Training manifests\nand HDF5 tiles"),
        (4.8, 3.2, "Train-only scaling\nand augmentation"),
        (8.3, 3.2, "Identical 14-channel U-Net\nfor each loss"),
        (8.3, 1.5, "Validation checkpoint\nand threshold selection"),
        (4.8, 1.5, "Freeze checkpoints,\nthresholds, and metrics"),
        (1.4, 1.5, "Local held-out pixels,\nregions, and false alarms"),
    ]
    for x, y, label in steps:
        ax.text(x, y, label, va="center", ha="center", fontsize=9,
                bbox={"boxstyle": "round,pad=0.5", "fc": "#e7f0f7", "ec": "#356280"})
    for start, end in [((2.65, 3.2), (3.55, 3.2)), ((6.0, 3.2), (6.85, 3.2)),
                       ((8.3, 2.78), (8.3, 1.95)), ((6.85, 1.5), (6.1, 1.5)),
                       ((3.5, 1.5), (2.8, 1.5))]:
        ax.annotate("", xy=end, xytext=start, arrowprops={"arrowstyle": "->", "color": "#356280"})
    figure(fig, "protocol")


def plots(runs, common):
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), sharex=True)
    for run in runs:
        variant = run["variant"]
        with (RESULTS / f"{variant}_validation.csv").open(newline="") as file:
            values = list(csv.DictReader(file))
        for ax, metric, title in zip(axes, ("f1", "precision", "empty_alarm_rate"),
                                      ("Foreground F1", "Foreground precision", "Empty-tile alarm rate")):
            x = [float(row["threshold"]) for row in values]
            line, = ax.plot(x, [float(row[metric]) if row[metric] else np.nan for row in values],
                            label=LABELS[variant])
            ax.axvline(run["threshold"], color=line.get_color(), linestyle=":", alpha=.7)
            ax.set(xlabel="Validation probability threshold", title=title, ylim=(0, 1))
            ax.grid(alpha=.2)
    axes[0].legend(frameon=False, fontsize=8)
    figure(fig, "validation_thresholds")
    fig, ax = plt.subplots(figsize=(6, 3.3))
    width = .75 / len(common)
    for i, row in enumerate(common):
        offset = (i - (len(common) - 1) / 2) * width
        ax.bar(np.arange(3) + offset, [row[f"region_iou25_{size}_recall"] for size in SIZES],
               width=width, label=LABELS[row["variant"]])
    ax.set(xticks=range(3), xticklabels=["Small", "Medium", "Large"], ylim=(0, 1),
           ylabel="Matched-region recall", title="Local holdout at threshold 0.50")
    ax.legend(frameon=False)
    figure(fig, "size_recall")
    fig, axes = plt.subplots(1, len(runs), figsize=(3.4 * len(runs), 3.2), squeeze=False)
    for ax, run in zip(axes[0], runs):
        variant = run["variant"]
        with (RESULTS / f"{variant}_epochs.csv").open(newline="") as file:
            values = list(csv.DictReader(file))
        x = [int(row["epoch"]) for row in values]
        ax.plot(x, [float(row["f1"]) for row in values], label="Validation F1")
        loss_ax = ax.twinx()
        loss_ax.plot(x, [float(row["train_loss"]) for row in values], color="tab:orange")
        ax.set(xlabel="Epoch", ylabel="Validation F1", title=LABELS[variant])
        loss_ax.set_ylabel("Training loss", color="tab:orange")
    figure(fig, "training_diagnostics")


def result_text(rows, runs):
    lines = [
        "**Table I. Foreground pixel performance and empty-tile alarms on the local held-out split.**",
        "", "| Loss | Threshold rule | t | IoU | F1 | Precision | Recall | FP pixels | Empty alarms |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        values = [pct(row[key]) for key in ("iou", "f1", "precision", "recall")]
        lines.append(f"| {LABELS[row['variant']]} | {row['operating_point'].replace('_', ' ')} | "
                     f"{row['threshold']:.2f} | " + " | ".join(values) +
                     f" | {row['fp']:,} | {row['empty_alarms']}/{row['empty_tiles']} "
                     f"({pct(row['empty_alarm_rate'])}) |")
    lines += ["", "**Table II. Matched / reference regions and missed regions, by reference size.**",
              "", "| Loss | Threshold rule | Match IoU | Small | Medium | Large |",
              "|---|---|---:|---|---|---|"]
    for row in rows:
        for iou in (25, 50):
            cells = []
            for size in SIZES:
                p = f"region_iou{iou}_{size}"
                cells.append(f"{row[p+'_matched']}/{row[p+'_total']} "
                             f"({pct(row[p+'_recall'])}), {row[p+'_missed']} missed")
            lines.append(f"| {LABELS[row['variant']]} | {row['operating_point'].replace('_', ' ')} | "
                         f"{iou/100:.2f} | " + " | ".join(cells) + " |")
    lines += ["", "**Table III. Training wall time and warm GPU forward latency.**",
              "", "| Loss | Selected epoch | Trainable parameters | Training time (min) | GPU ms/tile |",
              "|---|---:|---:|---:|---:|"]
    for run in runs:
        lines.append(f"| {LABELS[run['variant']]} | {run['best_epoch']} | {run['parameters']:,} | "
                     f"{run['training_seconds']/60:.2f} | {run['inference_ms']:.3f} |")
    lines += ["", "![Threshold sensitivity](../results/validation_thresholds.png)",
              "Fig. 2. Validation operating curves. Dotted lines mark selected thresholds.",
              "", "![Region recall](../results/size_recall.png)",
              "Fig. 3. Matched-region recall by size at the common threshold and region IoU ≥0.25.",
              "", "![Qualitative held-out comparison](../results/qualitative.png)",
              "Fig. 4. Error maps on a fixed empty tile and reference foreground fractions near 1%, 5%, and 20%. "
              "Diagnostic rows show maximum pooled empty-tile false positives and foreground false negatives when distinct. "
              "White denotes true positive, red false positive, and blue false negative.",
              "", "![Training diagnostics](../results/training_diagnostics.png)",
              "Fig. 5. Per-epoch validation F1 and training loss."]
    return "\n".join(lines)


def main():
    rows = json.loads((RESULTS / "experiments_summary.json").read_text())
    frozen = json.loads((RESULTS / "freeze.json").read_text())
    runs = frozen["runs"]
    assert len(rows) == 2 * len(runs)
    for row in rows:
        for size, total in zip(SIZES, (444, 799, 499)):
            for limit in (25, 50):
                prefix = f"region_iou{limit}_{size}"
                assert row[f"{prefix}_total"] == total
                assert row[f"{prefix}_matched"] + row[f"{prefix}_missed"] == total
        assert row["empty_tiles"] == 236
    common = [row for row in rows if row["operating_point"] == "common"]
    protocol_figure()
    plots(runs, common)
    path = ROOT / "research/MANUSCRIPT.md"
    manuscript = path.read_text(encoding="utf-8")
    results = result_text(rows, runs)
    base, hybrid = common[:2]
    small = "region_iou25_small_recall"
    differences = [
        f"At threshold 0.50, pooled foreground F1 was {pct(base['f1'])} for BCE and "
        f"{pct(hybrid['f1'])} for BCE + Dice. The corresponding small-region recall was "
        f"{pct(base[small])} and {pct(hybrid[small])}.",
        f"At the same operating point, BCE generated {base['fp']:,} false-positive pixels "
        f"and flagged {base['empty_alarms']} empty tiles. BCE + Dice generated {hybrid['fp']:,} "
        f"false-positive pixels and flagged {hybrid['empty_alarms']} empty tiles.",
        "Validation-selected thresholds were " +
        ", ".join(f"{run['threshold']:.2f} for {LABELS[run['variant']]}" for run in runs[:-1]) +
        f", and {runs[-1]['threshold']:.2f} for {LABELS[runs[-1]['variant']]}" +
        ". Table I records the resulting held-out operating points and Fig. 2 shows the projection "
        "of the threshold sweep onto F1, precision, and empty-tile false alarms.",
        f"The validation-selected F1 winner was {LABELS[frozen['validation_best_variant']]}. "
        "This designation was frozen before accessing held-out predictions.",
    ]
    for run, at_common in zip(runs, common):
        tuned = next(row for row in rows if row["variant"] == run["variant"]
                     and row["operating_point"] == "validation_selected")
        sizes = ", ".join(pct(tuned[f"region_iou25_{size}_recall"]) for size in SIZES)
        differences.append(
            f"With the validation-selected threshold, {LABELS[run['variant']]} achieved "
            f"{pct(tuned['f1'])} held-out F1, versus {pct(at_common['f1'])} at 0.50. "
            f"Small, medium, and large matched-region recalls were {sizes}, respectively. "
            f"Empty-tile alarms changed from {at_common['empty_alarms']} to {tuned['empty_alarms']}."
        )
    f1_delta = hybrid["f1"] - base["f1"]
    small_delta = hybrid[small] - base[small]
    conclusion = (f"At the common threshold, replacing BCE with BCE + Dice changed pooled F1 "
                  f"by {100*f1_delta:+.2f} percentage points and small-region recall by "
                  f"{100*small_delta:+.2f} points. These are descriptive differences for one "
                  "training seed and one local holdout. Reporting empty-tile alarms and matched "
                  "regions alongside pixel F1 makes the operating trade-offs visible.")
    setup = f"Completed runs used {runs[0]['epochs']} epochs on an RTX 4060 Laptop GPU."
    if any(run["variant"] == "focal" for run in runs):
        setup += " Binary Focal used foreground α=0.25 and γ=2 [5]."
    if "Completed runs used" not in manuscript:
        manuscript = re.sub(r"\n\n\*\*Region definition", f"\n\n{setup}\n\n**Region definition", manuscript, count=1)
    manuscript = re.sub(r"(?s)(## IV\. Results\n\n).*?(?=\n\n## V\.)",
                        lambda m: m[1] + "\n\n".join(differences) + "\n\n" + results, manuscript)
    strict = "region_iou50_small_recall"
    discussion = (
        f"**Size and false alarms.** At the common threshold, BCE + Dice changed small-region recall "
        f"relative to BCE by {100 * (hybrid[small] - base[small]):+.2f} percentage points at matching "
        f"IoU 0.25 and {100 * (hybrid[strict] - base[strict]):+.2f} points at matching IoU 0.50. "
        "The sign reversal shows that the small-region comparison depends on required spatial overlap. "
        f"BCE + Dice produced {hybrid['fp'] - base['fp']:+,} false-positive pixels while the number of "
        f"empty tiles flagged changed by {hybrid['empty_alarms'] - base['empty_alarms']:+d}. "
        "False-positive pixel burden and empty-tile alarm frequency capture distinct behaviors."
    )
    focal = next((row for row in common if row["variant"] == "focal"), None)
    if focal is not None:
        chosen = next(row for row in rows if row["variant"] == "focal"
                      and row["operating_point"] == "validation_selected")
        discussion += (
            f" Focal gained {100 * (chosen['f1'] - focal['f1']):.2f} F1 points when using its validation threshold, "
            f"and the number of flagged empty tiles rose from {focal['empty_alarms']} to {chosen['empty_alarms']}. "
            "The threshold choice therefore materially changed the apparent trade-off."
        )
    manuscript = re.sub(r"(?s)(## V\. Discussion\n\n)(?:\*\*Size and false alarms.*?\n\n)?",
                        lambda m: m[1] + discussion + "\n\n", manuscript, count=1)
    manuscript = re.sub(r"(?s)(## VI\. Conclusion\n\n).*?(?=\n\n## References)",
                        lambda m: m[1] + conclusion, manuscript)
    manuscript = re.sub(r"(?m)^\*\*Abstract—\*\*.*$",
        lambda _: "**Abstract—** A controlled 14-channel U-Net comparison on a local Landslide4Sense holdout "
                  "tested how training loss affects pixel segmentation, matched connected-region recall, and "
                  "empty-tile false alarms. " + differences[0] +
                  " Checkpoints and thresholds were selected from validation only. "
                  "Findings are descriptive for a single seed and a stratified tile holdout.", manuscript)
    path.write_text(manuscript, encoding="utf-8")
    print(f"Verified {len(rows)} held-out rows and updated {path}")


if __name__ == "__main__":
    main()

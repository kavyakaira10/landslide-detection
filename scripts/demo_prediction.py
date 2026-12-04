"""Preview a saved model on one training tile from the repository root."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from scripts.visualize_samples import normalize_display
from src.dataset import LandslideDataset
from src.models.unet import UNet

ROOT = Path(__file__).resolve().parents[1]


def predict_tile(tile):
    dataset = LandslideDataset(ROOT, "train", augmentation=False)
    if tile not in dataset.ids:
        raise ValueError(f"Tile {tile} is not in the training manifest")
    image, reference = dataset[dataset.ids.index(tile)]
    frozen = json.loads((ROOT / "results/freeze.json").read_text(encoding="utf-8"))
    variant = frozen["validation_best_variant"]
    run = next(run for run in frozen["runs"] if run["variant"] == variant)
    threshold = run["threshold"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNet().to(device).eval()
    model.load_state_dict(torch.load(ROOT / f"checkpoints/{variant}.pth", map_location=device,
                                     weights_only=True))
    with torch.inference_mode(), torch.autocast(device.type, enabled=device.type == "cuda"):
        probability = model(image[None].to(device))[0, 0].float().sigmoid().cpu().numpy()
    prediction = probability >= threshold

    rgb = normalize_display(image[[3, 2, 1]].permute(1, 2, 0).numpy())
    fig, axes = plt.subplots(1, 4, figsize=(11, 3), layout="constrained")
    for ax, title, panel, color in zip(
        axes, ("RGB preview", "Reference mask", "Foreground probability", "Predicted mask"),
        (rgb, reference[0].numpy(), probability, prediction), (None, "gray", "viridis", "gray"),
    ):
        shown = ax.imshow(panel, cmap=color, vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(title)
        ax.set_axis_off()
        if color == "viridis":
            fig.colorbar(shown, ax=ax, shrink=0.72)
    fig.suptitle(f"Training tile {tile} | {variant.upper()} U-Net | threshold {threshold:.2f}")
    details = (f"Reference foreground: {int(reference.sum())} pixels; "
               f"predicted: {int(prediction.sum())} pixels")
    return fig, details, f"Tile {tile}, device {device}, {variant.upper()} checkpoint, threshold {threshold:.2f}"


def open_demo():
    import tkinter as tk
    from tkinter import ttk

    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

    window = tk.Tk()
    window.title("Landslide prediction demo")
    window.geometry("1040x460")
    bar = ttk.Frame(window, padding=16)
    bar.pack(fill="x")
    ttk.Label(bar, text="Example tile").pack(side="left")
    tile = ttk.Combobox(bar, values=("1", "2", "3"), state="readonly", width=6)
    tile.current(0)
    tile.pack(side="left", padx=8)
    status = tk.StringVar(value="Choose a training tile and click Predict.")
    ttk.Label(window, textvariable=status, padding=12).pack(side="bottom")
    preview = ttk.Frame(window)
    preview.pack(fill="both", expand=True)
    canvas = None

    def predict():
        nonlocal canvas
        button.state(["disabled"])
        status.set("Running the saved U-Net checkpoint…")
        window.update_idletasks()
        try:
            fig, details, _ = predict_tile(tile.get())
            if canvas is not None:
                canvas.get_tk_widget().destroy()
                plt.close(canvas.figure)
            canvas = FigureCanvasTkAgg(fig, master=preview)
            canvas.get_tk_widget().pack(fill="both", expand=True)
            canvas.draw()
            status.set(details + "  |  Training example")
        except (OSError, RuntimeError, ValueError) as error:
            status.set(f"Prediction failed: {error}")
        finally:
            button.state(["!disabled"])

    button = ttk.Button(bar, text="Predict", command=predict)
    button.pack(side="left")
    window.mainloop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tile", default="1", help="Tile ID from configs/splits/train.txt")
    parser.add_argument("--window", action="store_true", help="Open the point-and-click demo")
    args = parser.parse_args()
    if args.window:
        open_demo()
        return
    try:
        fig, details, settings = predict_tile(args.tile)
    except ValueError as error:
        parser.error(str(error))
    output = ROOT / f"visualizations/demo_tile_{args.tile}.png"
    fig.savefig(output, dpi=160)
    plt.close(fig)
    print(settings)
    print(details)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()

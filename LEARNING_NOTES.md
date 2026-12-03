# Learning Notes: Deep Learning-Based Landslide Detection

> **Purpose:** Concise, practical engineering & research notes maintained after every task so you can understand, explain, and defend every design choice independently.  
> **Last Updated:** 2026-12-03 (Through Phase 3 — Task 11)

---

## Phase 1 & 2 Takeaways (Environment & Data Foundations)

### 1. Portable Paths (`PROJECT_ROOT`)
- **Pattern:** `PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))`
- **Why:** Relative paths like `"Data/..."` break if you run Python from inside `scripts/`, and hardcoded paths like `"D:/Capstone/..."` break on teammates' laptops or cloud GPUs. Resolving from `__file__` works anywhere.

### 2. Multi-Spectral Satellite Imagery + Terrain (`(128, 128, 14)`)
- Unlike 3-channel RGB photos, Sentinel-2 captures **12 spectral bands** (visible, Red Edge, Near-Infrared `B08` for vegetation loss, Short-Wave Infrared `B11/B12` for soil moisture/rock).
- **DEM (Ch 12)** gives elevation and **Slope (Ch 13)** gives steepness—critical physical clues since gravity-driven landslides happen on slopes.
- Stored in **HDF5 (`.h5`)** (`'img'` as `float64`, `'mask'` as `uint8`) because standard PNG/JPG files only hold 3–4 channels at 8-bit `0–255` precision.

### 3. Extreme Class Imbalance (`2.32%` Landslide / `1 : 42.1`)
- Across all `3,799` labeled masks (`62,242,816` pixels), `97.68%` are background (`0`) and only `2.32%` (`1,442,790` pixels) are landslide (`1`).
- **Takeaway:** Raw pixel accuracy is misleading (predicting all `0`s gives `97.68%` accuracy!). We must evaluate with **IoU, Dice/F1, Precision, and Recall**, and use imbalance-aware losses (`BCE + Dice`, `Focal`).

---

## Phase 3: Data Preprocessing & Loading Pipeline

### Task 10: Deep Dataset Audit & Spatial Leakage Check
- **Concepts Learned:**
  1. **Spatial Autocorrelation & Geographic Metadata:** Nearby satellite tiles share terrain, lighting, and landslide scars. If tiles from the same valley split across `train` and `test`, the model can memorize local terrain instead of learning general landslide features. Checking `.h5` attributes (`f.attrs`, `f['img'].attrs`) first is mandatory to know whether region-grouped splitting is possible.
  2. **Strict 1-to-1 Pairing vs. `zip(sorted(...))`:** String sorting orders `image_10.h5` before `image_2.h5`, and `zip()` silently shifts pairs if even one file is missing. Extracting numeric IDs via regex guarantees `image_<id>.h5` always matches `mask_<id>.h5`.
  3. **Content Hashing (SHA-256):** File names can differ even when pixel arrays are identical. Hashing `arr.tobytes()` detects exact duplicate tiles within `TrainData` or leaking across `ValidData`/`TestData`.
- **Verified Code & Findings (`scripts/audit_dataset.py` → `reports/dataset_audit.json`):**
  - `geo_metadata_found: false` — all HDF5 attribute dicts are empty (`{}`). **Limitation for paper:** Geographic independence between local splits cannot be guaranteed.
  - `3,799 / 3,799` exact pairs; `0` invalid mask values (strictly `{0, 1}`); `245` `ValidData` & `800` `TestData` files all healthy (`0` corrupt/NaN/Inf); `4,844` unique SHA-256 hashes (`0` duplicates).
  - All `14` channels have non-zero standard deviation (`min std = 0.140988` on `B01`), meaning no constant channels exist in the full training set.

### Task 11: Leak-Free Stratified Splitting
- **Concepts Learned:**
  1. **Why Split *Before* Normalization:** Normalization parameters (`mean`, `std`) are learned from data. Computing them on all 3,799 tiles before splitting leaks validation and test pixel distributions into training. **Rule:** Always freeze splits first, then fit normalization **only** on `train`.
  2. **Why Two-Stage Stratified Splitting:** Because `1,568` tiles (`~41%`) have zero landslide pixels (`empty masks`) while positive tiles range from `1` to `7,788` landslide pixels, plain random splitting can unbalance `val` or `test`. Stratifying by **stratum `0` (empty) + quartiles `1–4` (positive pixel counts)** ensures all three splits see the same mix of empty, small, medium, and large landslide tiles.
  3. **Disjointness & Fixed Seed:** Fixing `random_state=42`, saving exact IDs to `train.txt` / `val.txt` / `test.txt`, and asserting `set(train) & set(val) == ∅` (and vs. `test`) guarantees every Phase 4 & 5 experiment compares models on identical data.
- **Verified Code & Findings (`scripts/create_splits.py` → `configs/splits/splits_metadata.json`):**
  - **Train (70%):** `2,659` tiles (`1,097` empty, `1,562` positive)
  - **Validation (15%):** `570` tiles (`235` empty, `335` positive)
  - **Held-Out Test (15%):** `570` tiles (`236` empty, `334` positive)
  - Positive quartile pixel edges: `[1, 98, 335, 846, 7788]`; `0` overlapping IDs verified.

---

### Next Concept Preview (Task 12)
- **Connected Components (`cv2.connectedComponentsWithStats`):** Groups touching `1` pixels in each mask into individual landslide scars so we can measure per-scar pixel areas (e.g., tiny `10`-pixel scars vs. `2,000`-pixel scars) and define an objective small- vs. large-landslide threshold for Phase 5 error analysis.

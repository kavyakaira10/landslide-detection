# Four-Day Research Sprint Plan (2026-12-02 to 2026-12-05)

> **Target Manuscript:** *Deep Learning-Based Landslide Detection Using Remote Sensing*  
> **Master Roadmap Preserved:** [TODO.md](file:///d:/Capstone/Project/TODO.md) (no optional or deployment tasks deleted; Phase 6–8 resume after paper completion)  
> **Current Status:** Phase 1 & Phase 2 Complete (`Tasks 1–9`) | Starting **Phase 3 (`Task 10`)**  
> **Strict Gate:** Phase 4 **cannot** begin until Phase 3 (`Tasks 10–19`) passes all automated verification checks.

---

## 1. Measured Hardware & Compute Estimate

Inspected directly on this machine (`2026-12-02`):

| Resource | Measured Specification | Impact on Sprint |
|---|---|---|
| **GPU** | NVIDIA GeForce RTX 4060 Laptop GPU (`8.0 GB VRAM`, CUDA `sm_89`) | Fast training (~2,659 training tiles of size `128×128×14`). Supports mixed precision (`AMP`). |
| **PyTorch / CUDA** | `PyTorch 2.15.0+cu132` (`CUDA available: True`) | Ready for GPU acceleration without environment changes. |
| **CPU** | `24` logical cores | Sufficient for preprocessing, connected-component stats, and DataLoader workers. |
| **System RAM** | `15.21 GB` total (**`1.99 GB` currently available**) | **Primary Bottleneck!** Preloading all 3,799 `float64` images (~7 GB) or spawning many Windows workers will cause OOM/swapping. |

### Estimated Compute & Time Budget per Experiment
- **Dataset Size:** 3,799 labeled tiles → ~2,659 Train / ~570 Val / ~570 Test (`128×128×14`).
- **Batches per Epoch:** At `batch_size = 32`, ~83 training batches + ~18 validation batches per epoch.
- **Estimated Speed on RTX 4060 (8 GB VRAM):** ~4–10 seconds/epoch (once HDF5 I/O is tuned).
- **Per Training Run (30–50 epochs with Early Stopping):** ~4–10 minutes per model run.
- **Storage Needs:** ~1–2 GB for model checkpoints, CSV/JSON logs, prediction masks, and figures.

---

## 2. Identified Bottlenecks & Mitigations

1. **Low Available System RAM (1.99 GB Free):**
   - *Risk:* Loading the dataset into memory or using high `num_workers` on Windows (`spawn` multiprocessing) duplicates Python/PyTorch memory per worker and crashes training.
   - *Mitigation:* Use lazy per-sample HDF5 reading (`with h5py.File(...)`), cast immediately to `float32`, keep `num_workers` conservative (`0` or `2` benchmarked against RAM), and close heavy background apps during training runs.
2. **HDF5 Small-File I/O Overhead on Windows:**
   - *Risk:* Opening 2,659 separate `.h5` files per epoch can bottleneck the GPU if disk reads are slow.
   - *Mitigation:* Keep `pin_memory=True` and benchmark `num_workers=0` vs `2` with `persistent_workers=True` in Task 17 before training.
3. **Extreme Class Imbalance (`2.32%` landslide pixels, `1:42.1` ratio):**
   - *Risk:* `BCEWithLogitsLoss` alone may under-segment small landslides or bias probabilities low, making default `0.5` thresholding suboptimal.
   - *Mitigation:* Compare `BCEWithLogitsLoss` vs. `BCE + Dice Loss` under identical splits/budgets and tune probability thresholds strictly on the **validation set**.
4. **Windows Thermal Throttling on Laptop GPU:**
   - *Risk:* Long uninterrupted runs may throttle laptop GPU clocks.
   - *Mitigation:* Keep laptop plugged in on a flat surface with cooling airflow, use early stopping (`patience=10`), and automatically save best validation checkpoints every epoch.
5. **Research Integrity & Data Leakage Risk:**
   - *Risk:* Computing normalization before splitting, tuning thresholds on the test set, or citing unverified metrics/papers compromises academic validity.
   - *Mitigation:* Strictly enforce Split → Train-Only Stats → Verification Tests → Validation Selection → Single Frozen Test Evaluation; verify all ≥20 citations directly.

---

## 3. Task Classification for the Four-Day Deadline

All tasks from [TODO.md](file:///d:/Capstone/Project/TODO.md) are preserved; below is their sprint priority:

### A. Mandatory (Must Complete in Days 1–4)
- **Phase 3 (All tasks — zero skipping):** `Tasks 10–19` (Audit & geographic metadata check, reproducible leak-free splits, per-split/connected-component analysis, train-only normalization stats, `src/preprocessing.py`, training-only spatial augmentations, lazy `Dataset`, seeding & `DataLoader`, automated tests, visual comparisons & preprocessing report).
- **Phase 4 (Baseline U-Net):** `Tasks 20–25` (Metrics with empty-mask/zero-denom rules, raw-logit U-Net, logging/early-stopping/LR-scheduler harness, small-batch overfitting sanity check, full `BCEWithLogitsLoss` baseline training + curves, validation threshold sweep & baseline reference).
- **Phase 5 (Core Controlled Comparison & Final Evaluation):**
  - `Task 26` (core): Implement `BCE + Dice Loss`.
  - `Task 27` (core): Train 14-ch U-Net with `BCE + Dice Loss` under identical splits/budget/seed and compare against `BCEWithLogitsLoss`.
  - `Task 30` (core): Record parameter count, training time, and inference latency for all trained models.
  - `Task 31`: Freeze validation-selected model & threshold; evaluate once on held-out test set; save results to CSV/JSON.
  - `Task 32`: Small vs. large connected landslide analysis + representative FP, FN, and boundary-error figures.
  - `Task 33`: Export final model bundle (weights, architecture config, channel order, normalization stats, frozen threshold).
- **Phase 9 (Complete Research Paper):** `Tasks 45–49` (≥20 verified IEEE references, literature table, methodology/diagrams, actual results tables & publication figures, full IEEE manuscript draft, paper-to-code reproducibility audit).

### B. Recommended (Execute on Day 2–3 if Core Runs Finish on Time)
- `Task 26b / 27b`: **U-Net with Focal Loss** (adds strong imbalance loss comparison).
- `Task 28`: **Controlled Terrain Ablation** (`Optical-Only 12-ch` vs. `Optical + DEM + Slope 14-ch` — directly supports PRD Objective #5).
- `Task 29a`: **ResU-Net Architecture Comparison** under identical controlled protocol.

### C. Optional (Only if Extra Time & Compute Remain)
- `Task 26c / 27c`: **Tversky Loss** experiment.
- `Task 29b`: **DeepLabV3+** comparative experiment.
- `Task 30b`: **Multi-seed experiments** (3 seeds reporting mean ± std).

### D. Postponed (Resume After Research Paper Completion)
- **Phase 6:** FastAPI Backend (`Tasks 34–37`)
- **Phase 7:** React + Tailwind + Leaflet Frontend (`Tasks 38–41`)
- **Phase 8:** System Integration, Parity & Capstone Demo Deck (`Tasks 42–44`)

---

## 4. Day-by-Day Execution Schedule

### Day 1 (`2026-12-02`) — Phase 3: Complete & Verify Data Pipeline
- **Goal:** Finish and verify all preprocessing with zero leakage before touching model training.
- **Tasks:**
  1. `Task 10`: Deep audit of HDF5 geographic metadata, all Valid/Test files, 1-to-1 correspondence, duplicates, and channel ordering.
  2. `Task 11`: Create reproducible fixed-seed `train`/`val`/`test` splits (documenting geographic limitation if metadata is absent).
  3. `Task 12`: Per-split class imbalance, positive/empty-tile counts, and connected-component pixel area distribution.
  4. `Task 13`: Fit training-only normalization stats (`configs/normalization_stats.json`) with zero-std guard.
  5. `Task 14`: Build reusable `src/preprocessing.py` (14-ch & 12-ch support).
  6. `Task 15`: Implement lockstep training-only spatial augmentations preserving `{0, 1}` masks.
  7. `Task 16`: Build lazy, handle-safe PyTorch `Dataset` returning `float32` `(C, H, W)` and `(1, H, W)`.
  8. `Task 17`: Global seeding + Windows/RAM-safe `DataLoader` configuration.
  9. `Task 18`: Run and pass `tests/test_data_pipeline.py` (all verification checks).
  10. `Task 19`: Generate raw vs. preprocessed visual checks and `reports/preprocessing_report.md` (update `DATASET_INFO.md`).
- **End-of-Day Milestone:** Verified, reproducible Phase 3 data pipeline + preprocessing report ready for paper Section III.

### Day 2 (`2026-12-03`) — Phase 4: Baseline U-Net + Phase 5: `BCE + Dice` Loss
- **Goal:** Establish a bug-free baseline and complete the core loss-function comparison.
- **Tasks:**
  1. `Task 20`: Implement & unit-test segmentation metrics (`src/metrics.py`) with explicit aggregation & zero-denominator policy.
  2. `Task 21`: Implement standard U-Net (`src/models/unet.py`) outputting raw logits.
  3. `Task 22`: Build training harness (`src/train.py`) with `BCEWithLogitsLoss`, Adam, LR scheduler, early stopping, and automatic CSV/JSON/metadata logging.
  4. `Task 23`: Run small-batch overfitting sanity check (confirm near-zero loss and mask reproduction).
  5. `Task 24`: Train full 14-channel Baseline U-Net (`BCEWithLogitsLoss`) and save loss/IoU/F1/LR curves.
  6. `Task 25`: Run validation threshold sweep (`sigmoid(logits)`) and record baseline validation results.
  7. `Task 26 & 27` *(Core)*: Implement `BCE + Dice Loss` (`src/losses.py`) and train U-Net under identical splits/seed/budget; compare against `BCEWithLogitsLoss` on validation.
  8. *Parallel Prep (`Task 45` start)*: Begin gathering & verifying ≥20 peer-reviewed references during training runs.
- **End-of-Day Milestone:** Both `BCEWithLogitsLoss` and `BCE + Dice Loss` U-Net models trained, logged, and plotted.

### Day 3 (`2026-12-04`) — Recommended Experiments, Held-Out Test Eval & Literature Synthesis
- **Goal:** Run feasible recommended comparisons, freeze winning config, execute final test evaluation, and finish error analysis + references.
- **Tasks:**
  1. *(Recommended, if time permits)* `Task 27b`: Train U-Net with `Focal Loss`.
  2. *(Recommended, if time permits)* `Task 28`: Run controlled Terrain Ablation (`Optical-Only 12-ch` vs. `Optical + DEM + Slope 14-ch`).
  3. *(Recommended, if time permits)* `Task 29a`: Train & validate `ResU-Net` under identical conditions.
  4. `Task 30`: Record parameter counts, training times, and per-tile inference latency across all completed runs.
  5. `Task 31`: Select winning model & threshold strictly from validation results, freeze configuration, and evaluate **once** on the held-out test set; save `results/experiments_summary.csv` & `.json`.
  6. `Task 32`: Run small- vs. large-landslide stratified evaluation and generate representative FP, FN, and boundary-error figures.
  7. `Task 33`: Export final model bundle (`models/best_model/`).
  8. `Task 45 & 46`: Complete ≥20 verified IEEE references, literature comparison table, research gap/objectives, and methodology/architecture diagrams.
- **End-of-Day Milestone:** All experimental tables, prediction masks, error figures, and verified references finalized.

### Day 4 (`2026-12-05`) — Publication Figures, IEEE Paper Drafting & Consistency Audit
- **Goal:** Complete publication-grade manuscript verified 100% against actual code and logs.
- **Tasks:**
  1. `Task 47`: Generate publication-quality comparison tables and qualitative prediction figures directly from saved CSV/JSON logs.
  2. `Task 48`: Draft all IEEE paper sections (Abstract, Introduction, Literature Review, Methodology, Experimental Results, Discussion, Conclusion, Future Work, and IEEE References).
  3. `Task 49`: Perform full line-by-line paper-to-code reproducibility and consistency audit.
- **End-of-Day Milestone:** Complete, verified IEEE research paper ready for submission/review.

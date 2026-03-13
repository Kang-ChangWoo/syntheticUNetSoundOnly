# Test Pipeline Fix & Visualization Implementation

**Date:** 2025-02-25
**Project:** `SoundSpacesDataset/`
**Files Modified/Created:** 4

---

## Plan

### Context

The `SoundSpacesDataset` project has a working training pipeline but its `test.py` had multiple bugs preventing it from running, and lacked configurable visualization output. The goals were:

1. Fix test.py to work correctly with trained checkpoints
2. Create `scripts/test.sh` with log capture
3. Create a standalone visualization script with configurable sampling (all, 1-per-100, 1-per-N)

### Bugs in Original test.py

| # | Bug | Location | Root Cause |
|---|-----|----------|------------|
| 1 | **experiment_name mismatch** | Line 89 | Uses `cfg.mode.batch_size` (test BS, e.g. 1) but checkpoint dir was created with training BS (e.g. 16 or 32) |
| 2 | **gpu_ids type error** | Line 69 | `gpu_ids=[device]` passes a `torch.device` object; `DataParallel` expects `list[int]` like `list(range(n_GPU))` |
| 3 | **Relative paths break** | Lines 94-96, 111, 229 | `./checkpoints/` and `./eval/` are relative to CWD; if Hydra or the user changes CWD, paths resolve wrong. `train.py` correctly uses `project_dir = os.path.dirname(os.path.abspath(__file__))` but test.py didn't |
| 4 | **DataLoader unpacking crash** | Line 127 | Unpacks only 2 values `(input_data, depthgt)` but dataset returns 3 `(input, gt_depth, gt_rgb)` — immediate `ValueError` |
| 5 | **torch.load missing map_location** | Line 98 | No `map_location=device`; fails when loading GPU checkpoint on CPU |

### vis_every Behavior

| Value | Meaning | ~Samples for 3000-sample test set |
|-------|---------|-----------------------------------|
| `0` | Skip visualization | 0 |
| `-1` | Visualize all | ~3000 |
| `100` | Every 100th sample | ~30 |
| `50` | Every 50th sample | ~60 |

Override at CLI: `mode.vis_every=-1` for all, `mode.vis_every=0` to skip.

### Planned Output Structure

```
outputs/
├── test_20260225_183000.log
└── unet_256_soundspaces_BS16_Lr0.0003_AdamW_experiment_name/
    └── visualizations/
        └── test/
            ├── vis_00000_17DRP5sb8fy_000.png   (4-panel figure)
            ├── vis_00100_29hnd4uzFmX_012.png
            └── ...
eval/
└── soundspaces/
    └── test/
        └── stats_on_soundspaces_test_set_<experiment_name>_epoch_best.pkl
```

### 4-Panel Layout

```
| GT RGB | GT Depth (plasma, 0–max_depth) | Pred Depth (plasma) | Spectrogram (magma, log scale) |
```

---

## Implementation Results

### 1. `conf/mode/test.yaml` — Updated config

**Changes:**
- Added `train_batch_size: 16` — separate from `batch_size` so experiment_name matches training checkpoint directory
- Added `vis_every: 100` — configurable visualization frequency
- Changed `batch_size: 1` (test doesn't need large batches)
- Changed `checkpoints: best` (default to best model)
- Updated `learning_rate: 0.0003` and `experiment_name: soundspaces_echoes_erp_v2` to realistic defaults

**Final content:**

```yaml
# Test Settings
mode: test
experiment_name: soundspaces_echoes_erp_v2
eval_on: test
checkpoints: best
criterion: L1
stat_dir: ./eval/

batch_size: 1              # Test batch size (can differ from training)
train_batch_size: 16       # Training BS — used to reconstruct experiment_name
learning_rate: 0.0003      # Must match training
optimizer: AdamW           # Must match training

num_threads: 4
vis_every: 100             # 0=skip, -1=all, N=every Nth
```

---

### 2. `visualize.py` — NEW shared visualization module (~200 lines)

**Location:** `SoundSpacesDataset/visualize.py`

**Exported functions:**

| Function | Purpose |
|----------|---------|
| `get_project_dir()` | Returns absolute path to project root via `os.path.dirname(os.path.abspath(__file__))` |
| `load_gt_rgb(dataset_dir, scene, idx, depth_type, target_size)` | Loads `erp_rgb/erp_{idx}.png` or `pinhole_rgb/pinhole_{idx}.png`, returns (H,W,3) float [0,1] |
| `make_spectrogram_image(audio_np)` | Mean of 2 stereo channels + log10 scale, returns (H,W) |
| `save_four_panel_figure(gt_rgb, gt_depth, pred_depth, spectrogram, save_path, max_depth, title)` | 1×4 subplot PNG with plasma/magma colormaps |
| `should_visualize(sample_index, vis_every, total)` | Bool based on vis_every config |

**Standalone entry point:**
- `@hydra.main` at bottom of file
- Loads checkpoint, runs single-sample inference (batch_size=1), saves PNGs
- Usage: `python visualize.py mode=test mode.checkpoints=best mode.vis_every=50`

---

### 3. `test.py` — Fixed 5 bugs + added visualization

**Location:** `SoundSpacesDataset/test.py`

**Bug fixes applied:**

| Bug | Fix |
|-----|-----|
| gpu_ids type | `gpu_ids=list(range(n_GPU))` instead of `gpu_ids=[device]` |
| experiment_name | `train_bs = getattr(cfg.mode, 'train_batch_size', cfg.mode.batch_size)` used in name construction |
| Relative paths | All paths built from `project_dir = get_project_dir()` |
| DataLoader unpacking | `for batch_idx, (input_data, depthgt, gt_rgb_batch) in enumerate(eval_loader)` |
| torch.load | `torch.load(checkpoint_path, map_location=device, weights_only=False)` |

**Additional improvements:**

- **DataParallel key-stripping fallback**: If `model.load_state_dict(state_dict)` raises `RuntimeError`, strips `module.` prefix from keys and retries. Handles loading DataParallel checkpoints on CPU or single-GPU without DataParallel wrapper.
- **vis_every visualization**: Calls `should_visualize()` + `save_four_panel_figure()` inside the eval loop for each sample. Replaced old `max_vis_samples` / `save_sample_results` approach.
- **Removed**: All inline visualization functions (`save_sample_results`, `save_spectrogram`, `save_depth_map`, `save_comparison`, `load_rgb_image`, duplicate `_squeeze_depth`) — replaced by imports from `visualize.py`.
- **Stats path**: Uses `os.path.normpath(os.path.join(project_dir, stat_dir, ...))` for reliable resolution regardless of CWD.

**Key code patterns:**

```python
# experiment_name uses train_batch_size, not test batch_size
train_bs = getattr(cfg.mode, 'train_batch_size', cfg.mode.batch_size)
experiment_name = (cfg.model.generator + '_' + cfg.dataset.name + '_' +
                 'BS' + str(train_bs) + '_' + 'Lr' + str(cfg.mode.learning_rate) + '_' +
                 cfg.mode.optimizer + '_' + cfg.mode.experiment_name)

# DataParallel fallback
try:
    model.load_state_dict(state_dict)
except RuntimeError:
    new_state_dict = {(k[len('module.'):] if k.startswith('module.') else k): v
                      for k, v in state_dict.items()}
    model.load_state_dict(new_state_dict)

# vis_every in eval loop
if should_visualize(dataset_idx, vis_every, len(eval_set)):
    save_four_panel_figure(gt_rgb, gt_2d, pred_2d, spec, save_path, max_depth, title)
```

---

### 4. `scripts/test.sh` — NEW shell wrapper

**Location:** `SoundSpacesDataset/scripts/test.sh`

**Features:**
- Same structure as `train.sh`: server/local dataset path detection, conda env activation
- `PYTHONUNBUFFERED=1` for real-time log output
- Logs to `outputs/test_YYYYMMDD_HHMMSS.log` via `tee`
- Default overrides: `mode=test mode.train_batch_size=16 mode.vis_every=100`
- Passes through extra CLI args via `"$@"`

**Usage examples:**

```bash
# Default (every 100th sample visualized)
bash scripts/test.sh

# Visualize all samples
bash scripts/test.sh mode.vis_every=-1

# Skip visualization, specific epoch
bash scripts/test.sh mode.vis_every=0 mode.checkpoints=50

# Override experiment name directly
bash scripts/test.sh +mode.experiment_name_full=unet_256_soundspaces_BS32_Lr0.0003_AdamW_my_run

# Match different training batch size
bash scripts/test.sh mode.train_batch_size=32 mode.learning_rate=0.0003
```

---

## Verification Checklist

```
[ ] bash scripts/test.sh
[ ] Checkpoint loads without path errors
[ ] All 7 metrics printed (ABS_REL, RMSE, DELTA1/2/3, Log10, MAE)
[ ] Pickle stats saved to eval/soundspaces/test/
[ ] Visualization PNGs appear in outputs/.../visualizations/test/
[ ] Each PNG shows 4 correct panels (GT RGB, GT Depth, Pred Depth, Spectrogram)
[ ] Log saved to outputs/test_*.log
[ ] vis_every=0 skips all visualization
[ ] vis_every=-1 visualizes every sample
```

---

## Existing Checkpoint Directories (for reference)

```
checkpoints/
├── unet_256_soundspaces_BS16_Lr0.0003_AdamW_soundspaces_audio_erp_baseline_v2_20260224
├── unet_256_soundspaces_BS16_Lr0.0003_AdamW_soundspaces_audio_pinhole_baseline_v2_20260224
├── unet_256_soundspaces_BS32_Lr0.0003_AdamW_soundspaces_audio_erp_baseline_v2_20260211_server
├── unet_256_soundspaces_BS32_Lr0.0003_AdamW_soundspaces_audio_pinhole_baseline_v2_20260211_server
├── unet_256_sh_soundspaces_BS16_Lr0.0003_AdamW_soundspaces_audio_erp_sh_v2_20260211
├── unet_256_sh_soundspaces_BS16_Lr0.0003_AdamW_soundspaces_audio_erp_sh_v2_20260224
├── unet_256_sh_soundspaces_BS32_Lr0.0003_AdamW_soundspaces_audio_erp_sh_v2_20260211_server
├── oracle_erp_256_soundspaces_BS16_Lr0.0003_AdamW_soundspaces_oracle_erp_v2_20260224
├── oracle_erp_256_soundspaces_BS32_Lr0.0003_AdamW_soundspaces_oracle_erp_v2_20260211_server
├── oracle_pinhole_256_soundspaces_BS16_Lr0.0003_AdamW_soundspaces_oracle_pinhole_v2_20260224
└── oracle_pinhole_256_soundspaces_BS32_Lr0.0003_AdamW_soundspaces_oracle_pinhole_v2_20260211_server
```

To test against one of these, override the experiment name components accordingly, e.g.:

```bash
bash scripts/test.sh \
    mode.experiment_name=soundspaces_audio_erp_baseline_v2_20260224 \
    mode.train_batch_size=16 \
    mode.learning_rate=0.0003 \
    mode.checkpoints=best
```

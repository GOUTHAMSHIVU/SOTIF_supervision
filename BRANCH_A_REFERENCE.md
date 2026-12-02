# Branch A — Complete Reference: Architecture, Paths & Training Pipeline

---

## 1. What We Are Building

Branch A is a **Disentangled Dual-Branch β-VAE** that takes ResNet-50 feature maps as input
and learns to separate two types of information into two independent latent spaces:

| Latent | What it captures | Used for |
|---|---|---|
| `z_content` (24-dim) | Scene geometry, objects, road structure — weather-invariant | Domain OOD detection |
| `z_weather` (8-dim) | Rain/snow/fog visual degradation — weather-sensitive | Weather OOD detection |

After training + calibration, any new frame gets two KL divergence scores:

```
DKL(z_content) > τ_c  →  DOMAIN OOD   (highway/rural, different from training)
DKL(z_weather) > τ_w  →  WEATHER OOD  (rain/snow/fog degradation)
Both high              →  COMBINED OOD
Both low               →  NOMINAL
```

---

## 2. All Paths — Every Environment

### Windows (local development)

```
C:\SOTIF_supervision\                          ← repo root (edit code here)
  configs\branch_a.yaml                        ← training config (uses {base_workspace})
  src\
    data\
      corruptions.py                           ← rain/snow/fog wrappers (imagecorruptions)
      a2d2_dataset.py                          ← HDF5 dataset class
    models\
      branch_a_disentangled_vae.py             ← full model definition
    common\tracking\
      mlflow_tracker.py                        ← MLflow wrapper
      null_tracker.py                          ← no-op tracker for Colab workaround
  scripts\
    01b_extract_branch_a_features.py           ← feature extraction (run locally)
    train_branch_a.py                          ← training entry point (all 3 phases)
  notebooks\
    train_branch_a_colab.ipynb                 ← Colab notebook
  sync_to_drive.bat                            ← pushes C:\SOTIF_supervision → Drive

D:\SOTIF_supervision_workspace\               ← base_workspace (data + outputs)
  data\raw\a2d2\                              ← 23 sequences of raw A2D2 images
    20180807_145028\camera\cam_front_center\  ← example sequence folder
  features\
    branch_a_features.h5                      ← 48 GB HDF5 (23 seqs × 4 variants)
  checkpoints\branch_a\                       ← phase1_*.pt, phase2_*.pt saved here
  mlruns\                                     ← MLflow experiment tracking
  code\SOTIF_supervision\                     ← Drive sync target (copy of repo)
```

### Google Drive (synced from Windows via robocopy)

```
Othercomputers/My Laptop/SOTIF_supervision_workspace/
  code/SOTIF_supervision/                     ← repo copy (sync_to_drive.bat pushes here)
  features/branch_a_features.h5              ← 48 GB HDF5 (synced from D:\)
  checkpoints/branch_a/                      ← checkpoints written here during Colab training
  mlruns/                                    ← MLflow runs copied here after training
```

### Colab (runtime paths)

```
/content/drive/Othercomputers/My Laptop/SOTIF_supervision_workspace/   ← WORKSPACE
  code/SOTIF_supervision/                    ← REPO (code read from here)
  features/branch_a_features.h5             ← 48 GB on Drive (SLOW to read)
  checkpoints/branch_a/                     ← checkpoints saved here
  mlruns/                                   ← MLflow runs copied here after training

/content/branch_a_features.h5              ← H5_LOCAL: HDF5 copied to SSD (FAST ~3×)
/content/mlruns/                           ← MLflow writes here during training (FAST)
```

### Environment Variables (set in Colab Cell 2)

```bash
SOTIF_WORKSPACE = /content/drive/Othercomputers/My Laptop/SOTIF_supervision_workspace
SOTIF_H5_PATH   = /content/branch_a_features.h5      # overrides config h5_path
SOTIF_NO_MLFLOW = 1                                   # disables MLflow (Colab workaround)
MLFLOW_TRACKING_URI = file:///content/mlruns          # local SSD mlruns
MLFLOW_ALLOW_FILE_STORE = true                        # allow file-based tracking
PYTHONPATH      = /content/drive/.../SOTIF_supervision
```

---

## 3. HDF5 Structure

```
branch_a_features.h5
└── <seq_id>/              e.g. "20180807_145028"
    ├── clean/
    │   ├── features       (N, 512, 28, 28)  float16
    │   └── frame_ids      (N,)              int32
    ├── rain/              (spatter corruption from imagecorruptions)
    │   ├── features
    │   └── frame_ids
    ├── snow/
    └── fog/
```

23 sequences × 4 variants × ~21k frames (clean) = ~48 GB total.

---

## 4. Data Splits

| Split | Sequences | Variants | Purpose |
|---|---|---|---|
| **train** | 10 urban-dry | Phase 1: clean / Phase 2: all 4 | Model training |
| **calibration** | 1 urban-dry (`20180807_145028`) | clean | Compute P-95 thresholds τ_c, τ_w |
| **weather_ood_test** | 1 urban-dry (`20180925_124435`) | all 4 | Evaluate weather OOD detection |
| **domain_ood_test** | 7 highway + 2 rural | clean | Evaluate domain OOD detection |
| **combined_ood_test** | 2 wet highway | clean (real wet) | Evaluate combined OOD |

---

## 5. Model Architecture

```
Input: (B, 512, 28, 28)  ← ResNet-50 layers1+2 feature map
         │
    ┌────┴────┐
    │         │
CONTENT     WEATHER
BRANCH      BRANCH
    │      SpatialAttn(28×28)
    │      SE ChannelAttn(512)
    │         │
Conv(512→256 s2)    Conv(512→256 s2)
Conv(256→128 s2)    Conv(256→128 s2)
(B,128,7,7)         (B,128,7,7)
    │                   │
Flatten              Flatten
FC(6272→256)        FC(6272→256)
    │                   │
μ_c, logvar_c       μ_w, logvar_w
(B,24)              (B,8)
    │                   │
reparameterize      reparameterize
    │                   │
z_content(B,24)     z_weather(B,8)
    │                   │
    └────────┬───────────┘
         concat(B,32)
             │
         DECODER
         FC(32→6272)
         Reshape(B,128,7,7)
         ConvTranspose(128→256 s2)
         ConvTranspose(256→512 s2)
             │
         x̂ (B,512,28,28)

─── Adversarial path ───────────────────────────
z_content → GRL(λ) → Discriminator(24→128→64→4)
                           ↓
                    disc_logits (B,4)

─── Weather supervision path ───────────────────
z_weather → WeatherClassifier(8→32→4)
                   ↓
            weather_logits (B,4)
```

---

## 6. Training Phases

### Phase 1 — Reconstruction Only (25 epochs, clean data)
- **Loss:** `MSE(x, x̂) + β_c·KL(z_c) + β_w·KL(z_w)`
- **β_c = 0.001, β_w = 1.0** — z_weather heavily compressed → decoder forced to use z_content
- **GRL off** (λ=0), **γ=0** (no weather CE)
- **Goal:** stable reconstruction, z_content encodes all scene info

### Phase 2 — Disentanglement (40 epochs, all 4 variants)
- **Loss:** `MSE + β_c·KL(z_c) + β_w·KL(z_w) + γ·CE(z_w, y) + CE(GRL(z_c), y)`
- **GRL ramps up:** λ = λ_max · (2/(1+exp(-10·p)) − 1) where p = epoch/40
- **Goal:** z_content loses weather info, z_weather gains weather info
- **Watch:** `disc_acc` should drift toward 0.25 (random chance = z_c can't predict weather)

### Phase 3 — Calibration (no gradient updates)
- Run calibration sequence through model
- Collect DKL(z_c) and DKL(z_w) for all frames
- τ_c = P-95 of DKL(z_c), τ_w = P-95 of DKL(z_w)
- Written back to `configs/branch_a.yaml`

---

## 7. Run Commands

### Local Windows (feature extraction)
```bash
cd C:\SOTIF_supervision
python scripts/01b_extract_branch_a_features.py \
  --data_root D:\SOTIF_supervision_workspace\data\raw\a2d2 \
  --output D:\SOTIF_supervision_workspace\features\branch_a_features.h5 \
  --fps 25
```

### Sync to Drive (run before each Colab session)
```bat
C:\SOTIF_supervision\sync_to_drive.bat
```

### Colab — Cell 2 (env vars, run every session)
```python
WORKSPACE = '/content/drive/Othercomputers/My Laptop/SOTIF_supervision_workspace'
REPO      = f'{WORKSPACE}/code/SOTIF_supervision'
H5_LOCAL  = '/content/branch_a_features.h5'
os.environ['SOTIF_WORKSPACE'] = WORKSPACE
os.environ['SOTIF_H5_PATH']   = H5_LOCAL
```

### Colab — Training Phase 1
```bash
cd "{REPO}" && PYTHONPATH="{REPO}" SOTIF_NO_MLFLOW=1 \
  SOTIF_WORKSPACE="{WORKSPACE}" SOTIF_H5_PATH="/content/branch_a_features.h5" \
  python -u scripts/train_branch_a.py --config configs/branch_a.yaml --phase 1
```

### Colab — After training, sync mlruns to Drive
```bash
cp -r /content/mlruns "{WORKSPACE}/mlruns"
```

### Local Windows — View MLflow UI
```bash
mlflow ui --backend-store-uri "D:/SOTIF_supervision_workspace/mlruns" --port 5000
# Open http://localhost:5000
```

---

## 8. Known Issues & Fixes Applied (Colab)

| Issue | Root Cause | Fix |
|---|---|---|
| `KeyError: 'rain'` | imagecorruptions has no 'rain' | Use 'spatter' in corruptions.py |
| Over-subsampling frames | A2D2 stores pre-selected frames, not raw video | Changed default fps to 25.0 |
| `src/data/` excluded from sync | robocopy `data\` matched all dirs named data | Use full path `C:\SOTIF_supervision\data\` |
| `ModuleNotFoundError: src` | subprocess doesn't inherit sys.path | Pass `PYTHONPATH="{REPO}"` inline |
| `MLflowException: file store maintenance` | MLflow deprecated file store | Add `MLFLOW_ALLOW_FILE_STORE=true` |
| `AttributeError: DisentangledVAE.training` | `reparameterize` was `@staticmethod` | Changed to regular method |
| Config has Windows path on Colab | YAML patching approach fragile | Use `{base_workspace}` placeholder + env vars |
| `Transport endpoint is not connected` | Drive FUSE mount dropped | Use absolute paths + remount guard |
| Epoch takes 15 min | HDF5 reading from Drive (not SSD) | Copy HDF5 to `/content/` first; pass `SOTIF_H5_PATH` inline |
| DataLoader hangs | `num_workers=4` with h5py fork issues | Changed default to `num_workers=0` |
| MLflow init hangs | `mlflow.set_experiment()` blocks on Drive | `SOTIF_NO_MLFLOW=1` → NullTracker |

---

## 9. What's Left to Do

1. **Get Phase 1 training running** — apply `SOTIF_NO_MLFLOW=1` patch, confirm epoch output every ~1 min
2. **Run Phase 2** — after Phase 1 completes (~45 min), run Phase 2 (~90 min)
3. **Run calibration** — get τ_c and τ_w thresholds
4. **Copy mlruns to Drive** — restore MLflow tracking on Windows
5. **Evaluate** — DKL distribution plots (Cell 10), AUROC on test splits
6. **Write evaluation script** — `scripts/evaluate_branch_a.py` for AUROC/AUPR metrics
7. **Fix MLflow for Colab properly** — use `mlflow.set_tracking_uri` after disabling env override
8. **Update dissertation PPT** — add Branch A architecture + preliminary results slides

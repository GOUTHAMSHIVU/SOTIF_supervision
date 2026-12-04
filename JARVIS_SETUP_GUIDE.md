# JarvisLabs Setup Guide — SOTIF Branch A Training

Complete step-by-step from account creation to dry run. Do these in order, don't skip.

---

## PART 1 — Launch the Instance

**Step 1.** Go to [jarvislabs.ai](https://jarvislabs.ai) → Sign up / Log in → Add payment method.

**Step 2.** Click **New Instance**. Select these settings:
- GPU: **L4** (IN2 region)
- Storage: **250 GB SSD** (HDF5=52 GB + repo + checkpoints + headroom)
- Public IP: **Dynamic IP** (free, fine for our use)
- VPC: leave default (IN2 DEFAULT VPC)
- Startup script: click **Add one**, paste this exactly:
  ```bash
  #!/bin/bash
  if [ -f /home/ubuntu/.sotif_env ]; then
      source /home/ubuntu/.sotif_env
      echo "[$(date)] SOTIF env loaded" >> /home/ubuntu/logs.txt
  fi
  ```

**Step 3.** Click **Create**. Wait ~2 minutes for it to boot. You will see it in your dashboard with a **JupyterLab** button.

---

## PART 2 — First-Time Setup (run once only)

**Step 4.** Click **JupyterLab** in the dashboard. It opens in your browser. Click **Terminal** (the black console icon in the launcher).

**Step 5.** Clone the repo:
```bash
cd /home/ubuntu
git clone https://github.com/YOUR_USERNAME/SOTIF_supervision.git
# If repo is private, use a personal access token:
# git clone https://YOUR_TOKEN@github.com/YOUR_USERNAME/SOTIF_supervision.git
```

**Step 6.** Run the setup script (installs deps, creates workspace, writes env vars):
```bash
bash /home/ubuntu/SOTIF_supervision/scripts/setup_jarvis.sh
```
Expected output at the end:
```
[OK] Env vars written to ~/.sotif_env
[OK] L4  24.0 GB VRAM
[WARN] HDF5 not found at /home/ubuntu/SOTIF_workspace/data/branch_a_features.h5
       Copy it manually: ...
```
The HDF5 warning is expected — we do that next.

**Step 7.** Get the HDF5 from Google Drive. You need the **file ID** from Drive.

Go to Google Drive → find `branch_a_features.h5` (it's under `SOTIF_supervision_workspace/features/`) → right-click → **Share** → **Copy link**. The link looks like:
```
https://drive.google.com/file/d/1AbCdEfGhIjKlMnOpQrStUvWxYz/view
```
The file ID is the part between `/d/` and `/view`: `1AbCdEfGhIjKlMnOpQrStUvWxYz`

Then in the JarvisLabs terminal:
```bash
source ~/.sotif_env
pip install gdown -q
gdown "https://drive.google.com/uc?id=YOUR_FILE_ID_HERE" \
    -O /home/ubuntu/SOTIF_workspace/data/branch_a_features.h5
```
This takes ~15–30 minutes for 52 GB. You can close the browser — the download runs in the background (but keep the terminal open or use tmux).

**To use tmux so the download survives browser close:**
```bash
tmux new -s download
# then run the gdown command
# Ctrl+B then D to detach, come back later with: tmux attach -t download
```

**Step 8.** Verify the HDF5 arrived:
```bash
ls -lh /home/ubuntu/SOTIF_workspace/data/branch_a_features.h5
# Expected: something like 52G branch_a_features.h5
```

---

## PART 3 — Every Session (after pause/resume)

Each time you resume the instance, do just this:

**Step 9.** Open JupyterLab → Terminal:
```bash
source ~/.sotif_env
echo "WORKSPACE: $SOTIF_WORKSPACE"
echo "H5_PATH:   $SOTIF_H5_PATH"
echo "MLFLOW:    $SOTIF_MLFLOW_URI"
# All three should print real paths, not empty
```

If empty: re-run `source ~/.sotif_env`. If the file doesn't exist: re-run `setup_jarvis.sh`.

---

## PART 4 — Dry Run (verify everything works before real training)

The dry run runs 2 epochs of Phase 1 and 2 epochs of Phase 2. Each should complete in ~5 minutes. This confirms: HDF5 loads, model trains, checkpoints save, MLflow writes.

**Step 10.** Open a tmux session so the run survives browser disconnect:
```bash
tmux new -s dryrun
source ~/.sotif_env
cd /home/ubuntu/SOTIF_supervision
```

**Step 11.** Dry run Phase 1 (2 epochs):
```bash
python -u scripts/train_branch_a.py \
    --config configs/branch_a.yaml \
    --phase 1 \
    --max-epochs 2 \
    2>&1 | tee /home/ubuntu/SOTIF_workspace/logs/dryrun_phase1.log
```

**What you should see:**
```
[Phase 1] Device: cuda
[Phase 1] MLflow ready. Starting training loop...
[P1] Epoch 1/2 starting...
  [  9771/9771]  loss=...  recon=...  elapsed=...s  eta=0s
[P1] Epoch   1/ 2  recon=...  total=...
[VAL] Epoch 1  val_loss=...
[BEST] Epoch 1  val_loss=...  → phase1_epoch001_best.pt
[P1] Epoch 2/2 starting...
...
[P1] Epoch   2/ 2  recon=...  total=...
Phase 1 complete. Best checkpoint: .../phase1_epoch002_best.pt
```

**Check after Phase 1:**
```bash
ls -lh /home/ubuntu/SOTIF_workspace/checkpoints/branch_a/
# Should show: phase1_epoch002_best.pt and phase1_epoch002.pt
ls -lh /home/ubuntu/SOTIF_workspace/mlflow/mlflow.db
# Should show: file exists with size > 0
```

**Step 12.** Dry run Phase 2 (2 epochs):
```bash
python -u scripts/train_branch_a.py \
    --config configs/branch_a.yaml \
    --phase 2 \
    --max-epochs 2 \
    2>&1 | tee /home/ubuntu/SOTIF_workspace/logs/dryrun_phase2.log
```

**What you should see:**
```
[Phase 2] Device: cuda
[Phase 2] Starting fresh from Phase 1 checkpoint: .../phase1_epoch002_best.pt
[A2D2Dataset] Preloading 39084 frames (512, 28, 28) → RAM (~15.8 GB as float32) ...
[A2D2Dataset] Preload complete in ...s  (15.8 GB used)
[Phase 2] MLflow ready. Starting training loop...
[P2] Epoch 1/2 starting...  grl_lam=0.000
...
[P2] Epoch   1/ 2  recon=...  disc_acc=...  grl_lam=0.000  total=...  kl_w=...  kl_c=...
[VAL] Epoch 1  val_loss=...
[BEST] Epoch 1 → phase2_epoch001_best.pt
[P2] Epoch 2/2 starting...  grl_lam=0.095
...
Phase 2 complete.
```

**What to verify:**

| Check | Command | Expected |
|-------|---------|----------|
| Phase 1 checkpoints exist | `ls /home/ubuntu/SOTIF_workspace/checkpoints/branch_a/phase1_*` | 2 files |
| Phase 2 checkpoints exist | `ls /home/ubuntu/SOTIF_workspace/checkpoints/branch_a/phase2_*` | 2 files |
| MLflow DB has content | `ls -lh /home/ubuntu/SOTIF_workspace/mlflow/mlflow.db` | > 100 KB |
| RAM preload worked | check log for "Preload complete" | 15–16 GB shown |
| No errors in log | `grep -i error /home/ubuntu/SOTIF_workspace/logs/dryrun_phase2.log` | empty |

**Step 13.** Verify MLflow has the runs:
```bash
source ~/.sotif_env
mlflow ui \
    --backend-store-uri $SOTIF_MLFLOW_URI \
    --port 5000 \
    --host 0.0.0.0 &
```
In JarvisLabs dashboard, find the **Port Forward** button → enter **5000** → open the URL it gives you. You should see 2 experiments: `phase1` and `phase2`, each with 1 run containing metrics.

Kill the MLflow server after checking: `kill %1`

---

## PART 5 — Start Real Training

If the dry run passed all checks, clean up dry run artifacts and start real training:

**Step 14.** Remove dry run checkpoints (they used wrong epoch count):
```bash
rm /home/ubuntu/SOTIF_workspace/checkpoints/branch_a/phase1_*.pt
rm /home/ubuntu/SOTIF_workspace/checkpoints/branch_a/phase2_*.pt
# Keep the mlflow.db — dry run runs are small and harmless
```

**Step 15.** Start Phase 1 in tmux:
```bash
tmux new -s training
source ~/.sotif_env
cd /home/ubuntu/SOTIF_supervision

python -u scripts/train_branch_a.py \
    --config configs/branch_a.yaml \
    --phase 1 \
    2>&1 | tee /home/ubuntu/SOTIF_workspace/logs/phase1.log
```
Detach: `Ctrl+B` then `D`. Phase 1 runs ~7 hours unattended.

**Step 16.** Check progress any time:
```bash
tmux attach -t training          # see live output
# or
tail -f /home/ubuntu/SOTIF_workspace/logs/phase1.log
```

**Step 17.** When Phase 1 finishes, start Phase 2 in the same tmux:
```bash
python -u scripts/train_branch_a.py \
    --config configs/branch_a.yaml \
    --phase 2 \
    2>&1 | tee /home/ubuntu/SOTIF_workspace/logs/phase2.log
```
Phase 2 auto-detects the Phase 1 best checkpoint. Runs ~18–20 hours.
Early stopping will trigger if no improvement for 4 consecutive val checks (20 epochs).

---

## Troubleshooting

**gdown says "Permission denied" or "Cannot download":**
Make the Drive file shareable: Drive → right-click file → Share → "Anyone with the link can view".

**"HDF5 not found" during training:**
```bash
echo $SOTIF_H5_PATH        # should print the path
ls -lh $SOTIF_H5_PATH      # should show 52 GB file
```
If empty: `source ~/.sotif_env` and retry.

**MLflow port forward not working:**
Make sure to start mlflow with `--host 0.0.0.0`, not the default localhost.

**Training killed / OOM:**
Reduce `SOTIF_PRELOAD_RAM=0` in `~/.sotif_env` to disable RAM preloading, then restart. Saves ~16 GB RAM.

**Resuming after session pause:**
```bash
tmux new -s training
source ~/.sotif_env
cd /home/ubuntu/SOTIF_supervision

# Phase 2 resume — auto-detects latest Phase 2 checkpoint:
python -u scripts/train_branch_a.py \
    --config configs/branch_a.yaml \
    --phase 2 \
    2>&1 | tee -a /home/ubuntu/SOTIF_workspace/logs/phase2.log
# Note: tee -a (append) so previous log is preserved
```

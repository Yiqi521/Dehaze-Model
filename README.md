# STMN — Video Person Re-Identification

PyTorch implementation of **STMN** (Spatial–Temporal Memory Network) for **video-based person re-identification**, trained and evaluated on the **MARS** dataset. The model augments a ResNet-50 backbone with spatial and temporal memory modules for clip-level feature learning.

## Model overview

- **Backbone:** ResNet-50 with per-frame feature extraction.
- **Spatial memory (`smem`):** Aggregates spatial keys/values across frames (configurable memory size and margin).
- **Temporal memory (`tmem`):** Models temporal consistency over a video sequence (`seq_len` frames).
- **Training losses:** Identity classification, triplet objectives, and memory-specific triplet terms from spatial and temporal memory.

Core architecture is defined in `model/network.py`; memory blocks live in `model/memory.py`.

## Requirements

- Python 3
- PyTorch (with CUDA recommended)
- `torchvision`, `numpy`, `tqdm`

The training script expects a **parent directory layout** where `util/` (data loaders, `Video_Cmc`, etc.) sits **next to** this project folder, because `main.py` adds the parent path to `sys.path` and imports `util.utils` and `util.cmc`.

## Data (MARS)

`train.sh` and `test.sh` assume MARS metadata under:

```text
../database/MARS_database/
  train_path.txt
  train_info.npy
  test_path.txt
  test_info.npy
  query_IDX.npy
```

Adjust the paths in the shell scripts if your dataset lives elsewhere.

## Training

From this directory:

```bash
bash train.sh
```

Key arguments are set in `train.sh` (epochs, learning rate, batch construction, GPU IDs, checkpoint directory `./log`, etc.). You can override behavior via `parser.py` / CLI flags.

## Evaluation

Place your best checkpoint at `./log/ckpt_best.pth` (or change `LOAD_CKPT` in `test.sh`), then:

```bash
bash test.sh
```

This runs `main.py` with `--eval_only` and reports Rank-1 and mAP on the configured test loader.

## Repository layout

| Path | Role |
|------|------|
| `main.py` | Training / validation / evaluation loop |
| `parser.py` | CLI arguments |
| `model/network.py` | STMN module |
| `model/resnet.py` | ResNet backbone |
| `model/memory.py` | Spatial & temporal memory |
| `model/loss.py` | Combined training losses |
| `train.sh` / `test.sh` | Example MARS train & eval invocations |

## Note

Course report materials in PDF form are not tracked in this repository (see `.gitignore`).

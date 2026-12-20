# X-VGGT

X-VGGT jointly processes ground photos and one satellite crop to reconstruct the ground scene and predict its alignment to the crop. This checkout implements the original direct-regression model, the public KITTI and Metropolis evaluator, and the historical Metropolis replay. The [implementation plan](.codex/implementation/IMPLEMENTATION_PLAN.md) describes the remaining training and evaluation work.

## Install and test

Use Python 3.10 or newer with PyTorch 2.4 or newer. Install into your project environment.

```sh
python -m pip install -e .
python -m unittest discover -s tests -v
```

To include the CPU comparison with CrossView3D, install `einops` and `huggingface-hub` in the test environment and point the test at the original VGGT checkout.

```sh
XVGGT_LEGACY_ROOT=../CrossView3D/vggt python -m unittest discover -s tests -v
```

The CPU tests use reduced synthetic weights and a small image size to run both implementations end to end. A separate check compares the full production parameter names and shapes without allocating their storage.

Install with `python -m pip install -e '.[eval]'` to run the public evaluator and its CPU tests.

## Forward pass

```python
import torch

from xvggt import XVGGT
from xvggt.model.checkpoints import load_trained_weights

model = XVGGT().eval()
load_trained_weights(model, checkpoint_path)
model.to(device)

with torch.inference_mode():
    output = model(ground_rgb.to(device), satellite_rgb.to(device))
```

Supply preprocessed floating-point RGB in `[0,1]`, with ground shape `[B,V,3,518,518]` and satellite shape `[B,3,518,518]`. `output` contains OpenCV world-to-camera poses, camera intrinsics, point maps in the first camera’s local frame, and projected camera and point locations in normalized y-up satellite coordinates. `load_trained_weights` accepts the original training archive or a plain X-VGGT state dict. `initialize_from_vggt` provides the separate vanilla VGGT warm start for future training.

## Stage 1 forward-pass comparison on CRCV

Run this inside a user-requested single-GPU allocation with the original CrossView3D `xview` Conda environment active. Use the clean checkout as the working directory. The comparison loads one model on the GPU at a time and checks all referenced files for the three selected examples before inference. The clean project will use a fresh environment for public evaluation and training after historical parity is established.

```sh
PYTHONPATH=src python tools/parity/compare_metropolis.py \
  --legacy-root /home/da625117/CrossView3D/vggt \
  --checkpoint /home/da625117/CrossView3D/results/xvggt_v2_2gpu_aerialmd_satkitti/ckpts/checkpoint.pt \
  --dataset-root /home/da625117/datasets/MapillaryMetropolis/processed \
  --sequence-dir /home/da625117/datasets/MapillaryMetropolis/updated_seqs/test_full \
  --report runs/parity/metropolis.json
```

The tool uses the original loader and FP16 autocast by default. It evaluates each original prediction twice to measure repeatability. The JSON records checkpoint and metadata SHA-256 hashes, selected frame IDs and crop bounds, and per-output errors. A failed comparison writes its report and exits with status 1.

## Stage 2 Metropolis benchmark on CRCV

Run in the `xview` environment inside a user-requested single-GPU allocation, from the clean checkout. The evaluation uses the original preprocessing, fitted scoring targets, metric functions, aggregation, and FP16 inference. It checks both metadata files and the ordered 1,024-sequence selection against the archive. Each sequence has 16 ground views and the stored satellite crop.

```sh
PYTHONPATH=src python tools/parity/evaluate_metropolis.py run \
  --legacy-root /home/da625117/CrossView3D/vggt \
  --checkpoint /home/da625117/CrossView3D/results/xvggt_v2_2gpu_aerialmd_satkitti/ckpts/checkpoint.pt \
  --dataset-root /home/da625117/datasets/MapillaryMetropolis/processed \
  --sequence-dir /home/da625117/datasets/MapillaryMetropolis/updated_seqs/test_full \
  --output-dir runs/parity/metropolis-stage2
```

For a short GPU smoke run, add `--limit 3` and set `--output-dir runs/parity/metropolis-stage2-smoke`. Data loading runs in the main process by default. `--workers` enables loader subprocesses when the allocation has CPU and shared memory capacity for prefetching.

The output directory contains `metrics.csv` with one row per sequence, `summary.json` with the original dataset-level reductions, and `run.json` with source hashes, effective configuration, hardware, coverage, and the frame IDs and crop metadata for the first three processed sequences.

With the result files available locally, compare the complete run to the archived CrossView3D report. The comparison requires the same sequence coverage, order, row identities, and metric columns. It records aggregate deltas and per-metric worst sequence errors, with an exact-match flag for interpreting numerical differences.

```sh
python3 tools/parity/evaluate_metropolis.py compare \
  --results-dir runs/parity/metropolis-stage2 \
  --archive-dir ../CrossView3D/results/eval_xvggt_v2/metropolis \
  --report runs/parity/metropolis-stage2/comparison.json
```

## Public KITTI and Metropolis evaluation

Activate the fresh `xvggt` environment. The evaluator packages the byte-verified frozen manifests, each with 1,024 ordered 16-view examples and the stored satellite source and crop. The dataset roots supply native RGB, depth, poses, and tiles. SatKITTI uses `sequences/test`, `raw/data`, `depth/data_depth_annotated`, and `sat/data`. Metropolis uses `metadata/val` and the paths referenced in that metadata for the frozen `test_full` examples.

On CRCV, run these commands in a single-GPU allocation. Replace `checkpoint` with the weights to evaluate. Omit `--limit` for a complete benchmark.

```sh
cd ~/xvggt
conda activate xvggt
python -m pip install -e '.[eval]'

checkpoint=/home/da625117/CrossView3D/results/xvggt_v2_2gpu_aerialmd_satkitti/ckpts/checkpoint.pt

python -m xvggt.evaluate --dataset satkitti \
  --dataset-root /home/da625117/datasets/kitti_temp \
  --checkpoint "$checkpoint" --output-dir runs/public/smoke/satkitti --limit 1

python -m xvggt.evaluate --dataset metropolis \
  --dataset-root /home/da625117/datasets/MapillaryMetropolis/processed \
  --checkpoint "$checkpoint" --output-dir runs/public/smoke/metropolis --limit 1
```

Each command writes `metrics.csv` and `summary.json`. Use a new output directory for each run. The summary records whether the benchmark is complete, the manifest and checkpoint hashes, the inference precision, and the metric coverage.

The `xvggt-public-v1` protocol uses deterministic 518 px VGGT-compatible ground preprocessing and the stored north-up crop. Camera localization uses the annotated map positions. Heading uses the projected forward rays. Dense scoring uses valid depth pixels whose analytical targets are within the outer pixel centres of the satellite crop. Predicted locations outside the crop incur their full distance. Dataset means weight each sequence equally among those with a defined metric.

Local reconstruction uses proper Sim(3) alignment, all relative rotation pairs, and signed translation direction for pairs with at least 1 cm annotated horizontal separation. The pose AUC integrates the accuracy curve at 5°, 10°, 15°, and 30° starting from zero at 0°. Joint accuracy takes the minimum of rotation and translation accuracy when both are defined. Rotation-only sequences contribute the rotation curve to joint AUC. The summary leaves undefined metrics as `null` and reports their coverage.

## Training data on CPU

The training dataset reads native Sat-MegaDepth `train` and SatKITTI `sequences/train`. It draws one example from each source per pair of seeded global requests. MegaDepth selects a reference and distinct neighbors within 80 m. KITTI selects distinct frames from one eligible temporal interval. Defaults sample from the common eligible counts in 4–16 views. Explicit requests also support eligible scenes with up to 32 views.

The centroid crop planner samples a feasible physical size and native pixel window using the XView3R bounds. The requested sides are 200–250 m for MegaDepth and 150–250 m for KITTI. Training uses the recorded flip and quarter-turn for both the map and the ground geometry. Images, intrinsics, and depth are aligned before square padding. Each batch supplies normalized camera and point targets, analytical transform and dense UV targets, annotated camera UVs, and validity masks. A seed and global example index make each sample replayable.

The data check can run inside a CRCV CPU allocation. In the `xvggt` environment with PyTorch `2.10.0+cu128`, install matching torchvision, then install the training dependencies.

```sh
cd ~/xvggt
conda activate xvggt
python -m pip install torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e '.[train]'

python -m xvggt.training_data \
  --megadepth-root /home/da625117/datasets/aerialmd \
  --kitti-root /home/da625117/datasets/kitti_temp \
  --samples 2 --views 4
```

This prints native view-count eligibility, sampled frame IDs, crop sizes, augmentation, and supervision coverage. Add `--megadepth-scene 0058 --kitti-scene 2011_09_26_0002 --aspect-ratio 0.6` to replay the local four-view checks. The Python entry point is `xvggt.training_data.TrainingDataset`. Use `collate_training_batches` with a DataLoader and group requests by view count for batches with multiple scenes.

## Upstream components

The model retains VGGT camera, point, transformer, and pose-encoding building blocks. The vendored copies and their copyright notices are under `src/xvggt/model/_vggt/`, with the associated [VGGT](src/xvggt/model/_vggt/LICENSE.txt) and [Apache 2.0](src/xvggt/model/_vggt/LICENSE-APACHE-2.0.txt) texts.

# X-VGGT

X-VGGT jointly processes ground photos and one satellite crop to reconstruct the ground scene and predict its alignment to the crop. This checkout includes the direct-regression model, a resumable trainer, the public KITTI and Metropolis evaluator, and the historical Metropolis replay.

## Model versions

| | v1 (default) | v2 (post-paper experiment) |
|---|---|---|
| Protocol | Paper architecture and loss recipe, with analytical labels and the shared crop protocol | Same direct-regression backbone and schedule with revised alignment supervision |
| Gravity | Predicted directly | Learned correction to the mean camera-up direction |
| Satellite resolution | Used for geometry and scoring | Also provided to the satellite token in the GeoHead |
| Camera alignment | Per-camera location | Trajectory centroid and all pairwise displacements |
| Training data | MegaDepth and KITTI | Same samples, plus offline sky masks for the projected point loss |

Both start independently from the same vanilla VGGT weights. Both use Metropolis only for validation and evaluation. The v2 experiment has no established performance advantage yet. The public and validation protocol names identify the scoring rules and are shared across model versions.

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

from xvggt.model.checkpoints import load_model

model = load_model(checkpoint_path).to(device).eval()
# Example for one 150 m satellite crop resized to 518 x 518.
gsd = torch.tensor([150.0 / 518], device=device)
with torch.inference_mode():
    output = model(ground_rgb.to(device), satellite_rgb.to(device), satellite_gsd=gsd)
```

Construct a fresh model with `XVGGT(version="v1")` or `XVGGT(version="v2")` from `xvggt`. The default `XVGGT()` still accepts `model(ground, satellite)`. v1 ignores `satellite_gsd`. v2 requires a positive finite tensor of shape `[B]` in metres per **resized** satellite pixel. Divide each effective crop side in metres by its output width. Both evaluation commands infer the version from the checkpoint and supply the correct scale from each saved crop.

Supply preprocessed floating-point RGB in `[0,1]`, with ground shape `[B,V,3,518,518]` and satellite shape `[B,3,518,518]`. `output` contains OpenCV world-to-camera poses, camera intrinsics, point maps in the first camera’s local frame, and projected camera and point locations in normalized y-up satellite coordinates. `load_trained_weights` accepts the original training archive or a plain X-VGGT state dict. Fresh training uses `initialize_from_vggt` with vanilla VGGT weights.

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

For v2 add `--version v2` to `xvggt.training_data`, `xvggt.profile_training`, and `xvggt.train` (including resume). v2 expects source-resolution SkySeg PNGs with 255 for sky and 0 for other pixels.

- MegaDepth uses `<megadepth-root>/sky_masks/skyseg_xvggt_v1/<scene>/<stem>.png`.
- KITTI uses `<kitti-root>/sky_masks/skyseg_xvggt_v1/raw/data/<frame rgb path with .png suffix>`.

The masks follow the RGB flip, crop, resize and padding. Missing or mismatched masks fail training. Neither version needs masks for inference, validation or public evaluation.

## Training objective

The v1 loss uses the original experiment's weights, with `5` for VGGT camera reconstruction and `1` each for VGGT point reconstruction, transform parameters, dense satellite projection, and camera-center satellite projection. Transform and dense supervision use the analytical targets. Camera-center satellite supervision uses the annotated map locations. The loss returns the objective and the individual terms as FP32 scalars.

```python
from xvggt.training.losses import compute_training_losses

predictions = model(batch.ground, batch.satellite, satellite_gsd=batch.satellite_gsd)
losses = compute_training_losses(predictions, batch)
losses["objective"].backward()
```

`batch` is a `TrainingBatch` on the same device as `model`. The CPU loss tests cover the weights, sparse supervision, outlier filtering, and gradient paths through the heads.

v2 uses the following objective. The camera and projected point errors are normalized by the effective side length of the crop.

```text
5 × VGGT camera + VGGT point
+ camera centroid + relative camera displacements + projected points
+ gravity cosine error + 5 × absolute log-scale error
```

The final GeoHead output receives alignment supervision. Yaw and translation learn through projected camera and point errors. Gradients flow through the sum of the four refinements, while each step conditions on a detached previous estimate. The camera-up prior is detached and its correction starts at zero. The log-GSD embedding also starts with zero output.

v2 checks camera supervision per frame and averages the VGGT point losses per eligible scene. Surface normals use spatial neighbours within each view. The projected point loss uses depth-valid non-sky pixels, including those whose analytical targets fall outside the satellite crop. Reconstruction retains its own depth mask. Validation uses the same in-crop metric for both versions.

## Four-A100 training on CRCV

After a single-GPU smoke test, choose one launcher from the repository root on the login node. Both request four 80 GB GPUs, 16 CPUs and 144 GB RAM. The shared launcher verifies the A100 devices. It uses the `xvggt` environment, the expandable CUDA allocator, NCCL tracing and two workers per GPU.

```sh
cd ~/xvggt
mkdir -p slurm/logs

# Fresh v1 run in runs/train/a100-4gpu-full
sbatch slurm/crcv/xvggt_a100_4gpu.sh

# Fresh v2 run in runs/train/v2-a100-4gpu-full
sbatch slurm/crcv/xvggt_v2_a100_4gpu.sh
```

Both launchers use `/home/da625117/CrossView3D/checkpoints/vggt_1B_commercial.pt` for fresh runs. Use a new output directory for each experiment. To resume, append `--resume` to the matching launcher and keep the same directory. For example, if you chose a custom v2 directory, resume with

```sh
XVGGT_OUTPUT_DIR=runs/train/my-v2-run sbatch slurm/crcv/xvggt_v2_a100_4gpu.sh --resume
```

Both runs use seed 42 and 80,000 updates with validation every 4,000 updates. The GeoHead and satellite tokens train first. The last four global blocks begin warming up after 8,000 updates and the remaining pretrained layers after 32,000. Each GPU has a budget of 32 ground images and up to six scenes. One update in ten uses 24–32 ground views, the others use 4–16.

## Stage 5 training smoke on CRCV

After syncing the checkout, use the `xvggt` environment with the training dependencies installed. Run the following inside a single-GPU allocation. The first command pauses after update 3. The second resumes through update 6, exercising every LR group and validating after updates 2, 4, and 6.

```sh
cd ~/xvggt
conda activate xvggt
python -m pip install -e '.[train]'

base=/home/da625117/CrossView3D/checkpoints/vggt_1B_commercial.pt
train_args=(
  --megadepth-root /home/da625117/datasets/aerialmd
  --kitti-root /home/da625117/datasets/kitti_temp
  --metropolis-root /home/da625117/datasets/MapillaryMetropolis/processed
  --smoke --log-every 1
)

python -m xvggt.train "${train_args[@]}" --output-dir runs/train/a100-smoke \
  --base-checkpoint "$base" --stop-after 3
python -m xvggt.train "${train_args[@]}" --output-dir runs/train/a100-smoke --resume
```

For a v2 smoke run, add `--version v2` to both commands and change both output paths to `runs/train/v2-a100-smoke`. The smoke run uses the same v2 masks and objective as full training.

The reference schedule uses 20 epochs of 4,000 updates, BF16 autocast on CUDA, AdamW with weight decay `0.05`, and a separate L2 gradient cap of `1.0` for the aggregator and each of the three heads. All ranks take one optimizer step on the mean of the rank-local objectives. The seeded sampler uses one shared view count per update. The reference batch size per rank is `floor(32 / ground_views)` before an optional scene cap, and each scene adds one satellite image. The six-update smoke uses a compressed schedule and validates one saved sequence per dataset.

New epoch archives store `model_version` and `model` (the state dict). `load_model` also accepts legacy archives and plain weights. The trainer rejects cross-version resumes. Existing unversioned runs resume as v1.

The run directory holds `run.json`, `steps.jsonl`, the latest `resume.pt`, and per-epoch validation reports and `model.pt` weights under `epochs/`. `resume.pt` records the completed update count, next global request, optimizer moments, and each rank's RNG state. `--checkpoint-every` defaults to 1,000 updates, with additional saves at epoch boundaries and a requested stop. For resume, use the same dataset, sampling, precision, and rank settings. `best.json` points to the earliest lowest score among complete validation passes. `final.json` points to the last epoch's weights. Smoke validation leaves model selection unset.

## TensorBoard and validation figures

The `train` extra installs TensorBoard. The trainer writes events under `<output-dir>/tensorboard` at update 1 and every 50 updates by default. It records training loss components, learning rates, gradient norms before clipping, time waiting for the batch, update time, throughput, and peak allocated and reserved GPU memory across ranks.

Validation follows each completed epoch. After scoring all sequences, it records mean camera localization and dense point georegistration errors in metres for each dataset and their equal-dataset aggregate. The validation events use the global optimizer step. Resume restores the events at the last committed step from the saved training row and any published validation summary.

The training seed selects 16 sequences per dataset once and records their IDs in `figure_sequences.json`. Each epoch renders those same 48 sequences during its regular validation pass. `figures/epoch-0001/<dataset>/` contains the paired `<sequence_id>_satellite_alignment.png` and `<sequence_id>_ground_views.png` files. The satellite overlay shows annotated and predicted camera centres and their errors. The ground grid shows the network inputs. A smoke run renders the one sequence it scores per dataset.

```sh
tensorboard --logdir runs/train/a100-4gpu-full/tensorboard
```

## Training capacity on one A100

Run the capacity probe inside one A100 allocation. Each case starts a fresh process and runs six BF16 optimizer updates with all learning-rate groups active at 518 px. Each process writes a small `profile.json`. A CUDA out-of-memory result is recorded as `oom` so the next configuration can run.

```sh
cd ~/xvggt
conda activate xvggt

probe_args=(
  --megadepth-root /home/da625117/datasets/aerialmd
  --kitti-root /home/da625117/datasets/kitti_temp
  --base-checkpoint /home/da625117/CrossView3D/checkpoints/vggt_1B_commercial.pt
)
probe() {
  python -m xvggt.profile_training "${probe_args[@]}" --views "$1" --scenes "$2" \
    --output-dir "runs/train/a100-capacity/v${1}-b${2}"
}

probe 16 1 && probe 16 2 && probe 24 1 && probe 32 1 && probe 4 8
```

`v16-b2` checks the 32-ground-image budget at 16 views. `v4-b8` checks the 40 joint images produced at the low end of that same budget. The reports include per-step memory peaks, the mix of dataset scenes, and median update time after two warmup updates. The fixed-batch time projection covers 80,000 updates at that measured configuration. Validation, checkpoint I/O, and multi-GPU communication contribute separate costs.

### Mixed-view pilot on one A100

The A100 fixed-batch probes all fit. The eight-scene, four-view case reserved 78.6 GiB. Use a six-scene cap for the mixed-view pilot to keep the two-scene, 16-view batch and limit the total to 36 joint images per update. `--mix-long-views` randomly chooses one update in each block of ten for 24–32 views and uses 4–16 views for the other nine. With a 32-ground-image budget, each long-view update uses one scene. Use the `probe_args` from above in the same shell, or pass the three arguments directly.

```sh
python -m xvggt.train "${probe_args[@]}" \
  --metropolis-root /home/da625117/datasets/MapillaryMetropolis/processed \
  --output-dir runs/train/a100-mixed-long-pilot --ground-image-budget 32 \
  --max-scenes-per-rank 6 --mix-long-views --stop-after 190 --log-every 1
```

This runs the first 190 updates of the 80,000-update schedule, including 19 long-view updates. The default seed covers every count in 4–16 and 24–32 by that stop point. Use `steps.jsonl` to check peak reserved memory across the view counts and estimate update time. To continue the same run, keep `--mix-long-views`, replace `--base-checkpoint` and its path with `--resume`, and set a new absolute stop point or omit `--stop-after`. Run a separate experiment with the default 4–16 view policy for comparison.

## Fixed checkpoint validation

The [packaged XView3R manifest](src/xvggt/benchmarks/validation.yaml) contains 256 fixed 16-view sequences from each of MegaDepth `test`, KITTI `test`, and Metropolis `val`. Replay uses the listed views in order and the stored satellite source and crop. KITTI and Metropolis use 150 m crops. MegaDepth uses its saved 200–250 m crops. Validation uses deterministic 518 px preprocessing and no augmentation.

Use the `.[eval]` dependencies and run a fresh output directory for each checkpoint. On CRCV, the smoke command is:

```sh
python -m xvggt.validation \
  --megadepth-root /home/da625117/datasets/aerialmd \
  --kitti-root /home/da625117/datasets/kitti_temp \
  --metropolis-root /home/da625117/datasets/MapillaryMetropolis/processed \
  --checkpoint "$checkpoint" --limit-per-dataset 1 \
  --output-dir runs/validation/smoke
```

Omit `--limit-per-dataset` for the full 768-sequence pass. Use `--device cpu` for CPU execution. The reports contain per-sequence scores, per-dataset coverage, and the manifest and checkpoint hashes. A complete pass produces `selection_score_m`, the mean of the three dataset mean camera localization errors. The Python entry point `xvggt.validation.validate` accepts an already loaded model and restores its training modes after scoring.

## Upstream components

The model retains VGGT camera, point, transformer, and pose-encoding building blocks. The vendored copies and their copyright notices are under `src/xvggt/model/_vggt/`, with the associated [VGGT](src/xvggt/model/_vggt/LICENSE.txt) and [Apache 2.0](src/xvggt/model/_vggt/LICENSE-APACHE-2.0.txt) texts.

"""Seeded native training requests and model-ready analytical supervision."""

import argparse
from collections.abc import Iterator
from dataclasses import dataclass, fields
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch
from torch import Tensor
from torch.nn.functional import pad
from torch.utils.data import Dataset

from .augmentation import (
    SatelliteAugmentation, augment_ground_colors, augment_ground_poses,
    augment_satellite_colors, sample_satellite_augmentation,
)
from .crops import CropPlan, InfeasibleCrop, plan_centroid_crop
from .datasets import ViewSelection, load_ground_view, read_native_satellite_crop
from .geometry import analytical_geo_transform, normalize_ground_geometry
from .model.projection import project_to_satellite
from .training_sources import load_kitti_scenes, load_megadepth_scenes


DATASETS = ("satmegadepth", "satkitti")
CROP_RANGES_M = {"satmegadepth": (200.0, 250.0), "satkitti": (150.0, 250.0)}
MAX_PROPOSALS = 16


class _EmptyDepth(RuntimeError):
    """A ground crop removed every supervised pixel in the selected views."""


@dataclass(frozen=True)
class TrainingRequest:
    """A request indexed by global example number, independent of worker and rank."""

    index: int
    num_views: int | None = None
    aspect_ratio: float | None = None  # H/W before centre-padding.


@dataclass(frozen=True)
class TrainingPlan:
    """Resolved native views, source window, and augmentation for one request."""

    request: TrainingRequest
    dataset: str
    scene_id: str
    selection: ViewSelection
    satellite: CropPlan
    target_hw: tuple[int, int]
    augmentation: SatelliteAugmentation
    augmentation_seed: int
    crop_retries: int
    mask_dataset_root: Path | None = None

    def sky_path(self, rgb: Path) -> Path | None:
        """SkySeg mirrors KITTI raw/data and omits MegaDepth's processed prefix."""
        root = self.mask_dataset_root
        if root is None:
            return None
        base = root / "processed" if self.dataset == "satmegadepth" else root
        return root / "sky_masks/skyseg_xvggt_v1" / rgb.relative_to(base).with_suffix(".png")


@dataclass(frozen=True)
class TrainingBatch:
    """Shared model inputs and analytical supervision in y-up satellite UVs."""

    ground: Tensor  # [B,V,3,H,W], RGB in [0,1]
    satellite: Tensor  # [B,3,H,W], RGB in [0,1]
    intrinsics: Tensor  # [B,V,3,3], final model-input pixels
    depth_m: Tensor  # [B,V,H,W], camera-Z metres
    depth_valid: Tensor  # [B,V,H,W]
    content_valid: Tensor  # [B,V,H,W], excludes image padding
    camera_poses: Tensor  # [B,V,3,4], normalized camera-0 gauge
    points_camera0: Tensor  # [B,V,H,W,3], normalized camera-0 gauge
    mean_radius_m: Tensor  # [B], physical scale of one normalized scene unit
    geo_parameters: Tensor  # [B,8], activated legacy GeoHead order
    dense_target_uv: Tensor  # [B,V,H,W,2], y-up satellite coordinates
    dense_target_valid: Tensor  # [B,V,H,W], v1 in-crop or v2 non-sky, with valid depth
    annotated_camera_uv: Tensor  # [B,V,2], map annotations in y-up UV
    camera_annotation_residual_m: Tensor  # [B,V], analytical reprojection vs. annotations
    plans: tuple[TrainingPlan, ...]
    satellite_gsd: Tensor | None = None  # [B] resized metres/pixel for v2

    def to(self, device: torch.device | str, *, non_blocking: bool = False) -> "TrainingBatch":
        return self._map_tensors(lambda tensor: tensor.to(device, non_blocking=non_blocking))

    def pin_memory(self) -> "TrainingBatch":
        return self._map_tensors(Tensor.pin_memory)

    def _map_tensors(self, transform) -> "TrainingBatch":
        values = {field.name: transform(getattr(self, field.name))
                  for field in fields(self) if field.name != "plans" and getattr(self, field.name) is not None}
        return TrainingBatch(**values, plans=self.plans)


def collate_training_batches(samples: list[TrainingBatch]) -> TrainingBatch:
    """Stack scenes with a common view count. Scene requests determine that count."""
    if len(samples) == 1:
        return samples[0]
    if not samples or any(sample.ground.shape[1:] != samples[0].ground.shape[1:] for sample in samples):
        raise ValueError("A training batch needs at least one scene and a common view count and image size.")
    if any((sample.satellite_gsd is None) != (samples[0].satellite_gsd is None) for sample in samples):
        raise ValueError("Cannot mix v1 and v2 training supervision.")
    values = {field.name: torch.cat([getattr(sample, field.name) for sample in samples])
              for field in fields(TrainingBatch) if field.name != "plans" and getattr(samples[0], field.name) is not None}
    return TrainingBatch(**values, plans=tuple(plan for sample in samples for plan in sample.plans))


class TrainingDataset(Dataset[TrainingBatch]):
    """A stable indexed stream with one example from each training source per pair."""

    def __init__(
        self, *, megadepth_root: Path, kitti_root: Path, samples: int, seed: int = 0, image_size: int = 518,
        version: str = "v1",
        megadepth_scenes: tuple[str, ...] | None = None, kitti_scenes: tuple[str, ...] | None = None,
    ) -> None:
        if samples <= 0 or seed < 0 or image_size <= 0 or image_size % 14:
            raise ValueError("Expected positive sample count, nonnegative seed, and image size divisible by 14.")
        if version not in ("v1", "v2"):
            raise ValueError(f"Unknown training version {version!r}.")
        self.mask_roots = {"satmegadepth": megadepth_root, "satkitti": kitti_root} if version == "v2" else {}
        self.samples, self.seed, self.image_size = samples, seed, image_size
        catalogs = {
            "satmegadepth": load_megadepth_scenes(megadepth_root, megadepth_scenes),
            "satkitti": load_kitti_scenes(kitti_root, kitti_scenes),
        }
        self._eligible = {}
        for name, scenes in catalogs.items():
            capacities = [(scene, scene.view_capacity) for scene in scenes]
            self._eligible[name] = {
                count: tuple(scene for scene, capacity in capacities if capacity >= count)
                for count in range(4, 33)
            }
        self.default_counts = tuple(count for count in range(4, 17) if all(self._eligible[name][count] for name in DATASETS))
        if not self.default_counts:
            raise ValueError("The native training sources have no common eligible view counts in 4–16.")

    def __len__(self) -> int:
        return self.samples

    def dataset_at(self, index: int) -> str:
        """Use a seeded permutation in each consecutive pair of global requests."""
        if not 0 <= index < self.samples:
            raise IndexError(f"Training request {index} is outside [0,{self.samples}).")
        rng = np.random.default_rng(np.random.SeedSequence((self.seed, index // 2, 0x4D4958)))
        return DATASETS[(index % 2) ^ int(rng.integers(2))]

    def eligible_scene_counts(self) -> dict[str, dict[int, int]]:
        """Report native scene eligibility before view/crop proposals."""
        return {name: {count: len(scenes) for count, scenes in by_count.items()} for name, by_count in self._eligible.items()}

    def plan(self, request: TrainingRequest) -> TrainingPlan:
        """Resolve the first feasible satellite crop without decoding RGB or depth."""
        return next(self._proposals(request))

    def _proposals(self, request: TrainingRequest) -> Iterator[TrainingPlan]:
        """Share one proposal budget across satellite placement and ground depth."""
        dataset = self.dataset_at(request.index)
        rng = np.random.default_rng(np.random.SeedSequence((self.seed, request.index, 0x524551)))
        views = int(rng.choice(self.default_counts)) if request.num_views is None else request.num_views
        if not 4 <= views <= 32 or not self._eligible[dataset][views]:
            raise ValueError(f"No {dataset} training scene supports requested V={views} in the 4–32 range.")
        aspect = float(rng.uniform(0.33, 1.0)) if request.aspect_ratio is None else request.aspect_ratio
        if not 0.33 <= aspect <= 1.0:
            raise ValueError("Ground training aspect ratio H/W must be in [0.33,1].")
        target_hw = (max(14, int(self.image_size * aspect) // 14 * 14), self.image_size)
        eligible = self._eligible[dataset][views]
        scene = eligible[int(rng.integers(len(eligible)))]
        start_seed = int(rng.integers(2**31 - 1))
        for attempt in range(MAX_PROPOSALS):
            seed = _retry_seed(start_seed, attempt)
            try:
                selection = scene.select(views, seed)
                if len({frame.rgb for frame in selection.frames}) != views:
                    raise ValueError("The selected native view IDs do not refer to distinct ground images.")
                crop = plan_centroid_crop(
                    selection.camera_source_xy, source_wh=selection.source_wh, gsd=selection.native_gsd,
                    side_range_m=CROP_RANGES_M[dataset], output_side=self.image_size,
                    rng=np.random.default_rng(np.random.SeedSequence((seed, 0x43524F50))),
                )
            except InfeasibleCrop as exc:
                if attempt + 1 == MAX_PROPOSALS:
                    raise InfeasibleCrop(
                        f"{dataset} {scene.scene_id}, request {request.index}, V={views} exhausted {MAX_PROPOSALS} crop proposals: {exc}"
                    ) from exc
                continue
            except Exception as exc:
                raise RuntimeError(f"{dataset} {scene.scene_id}, request {request.index}: {exc}") from exc
            yield TrainingPlan(request, dataset, scene.scene_id, selection, crop, target_hw,
                               sample_satellite_augmentation(seed), seed, attempt, self.mask_roots.get(dataset))

    def __getitem__(self, request: int | TrainingRequest) -> TrainingBatch:
        request = TrainingRequest(request) if isinstance(request, int) else request
        for plan in self._proposals(request):
            try:
                return load_training_plan(plan)
            except _EmptyDepth as exc:
                attempt = plan.crop_retries + 1
                if attempt == MAX_PROPOSALS:
                    raise RuntimeError(f"{exc} Exhausted {MAX_PROPOSALS} proposals.") from exc
                print(f"{exc} Retrying with proposal {attempt + 1}/{MAX_PROPOSALS}.", file=sys.stderr, flush=True)


def _retry_seed(seed: int, attempt: int) -> int:
    if attempt == 0:
        return seed
    return int(np.random.SeedSequence((seed, 0x43525052, attempt)).generate_state(1)[0]) % (2**31 - 1)


def load_training_plan(plan: TrainingPlan) -> TrainingBatch:
    """Decode and augment one resolved scene, keeping annotation provenance."""
    try:
        return _load_training_plan(plan)
    except _EmptyDepth:
        raise
    except Exception as exc:
        raise RuntimeError(f"{plan.dataset} {plan.scene_id}, request {plan.request.index}: {exc}") from exc


def _load_training_plan(plan: TrainingPlan) -> TrainingBatch:
    selection, aug = plan.selection, plan.augmentation
    crop = plan.satellite.crop
    size = crop.output_side_px
    cropped = read_native_satellite_crop(
        selection.satellite_path, selection.source_wh, crop, stitched_jpeg=plan.dataset == "satmegadepth",
    )
    resized = Image.fromarray(aug.apply_raster(cropped)).resize((size, size), Image.Resampling.BICUBIC)
    satellite = torch.from_numpy(np.array(resized)).permute(2, 0, 1).contiguous().float().div_(255)
    satellite = augment_satellite_colors(satellite, aug, plan.augmentation_seed)

    raster_m, world_m = aug.matrices()
    annotated = crop.source_pixels_to_metric(torch.from_numpy(selection.camera_source_xy)).float()
    annotated = annotated @ torch.from_numpy(raster_m.T)
    world_to_crop = torch.from_numpy(raster_m @ world_m[:2, :2].T)[None]
    camera_to_world = augment_ground_poses(np.stack([frame.camera_to_world for frame in selection.frames]), aug)
    views = [load_ground_view(
        frame.rgb, frame.depth, frame.intrinsics, pose[:, :3], pose[:, 3], plan.target_hw,
        rng=np.random.default_rng(np.random.SeedSequence((plan.augmentation_seed, index))),
        horizontal_flip=aug.horizontal_flip, sky_path=plan.sky_path(frame.rgb),
    ) for index, (frame, pose) in enumerate(zip(selection.frames, camera_to_world, strict=True))]
    if not any(view.depth_valid.any() for view in views):
        raise _EmptyDepth(
            f"{plan.dataset} {plan.scene_id}, request {plan.request.index}, V={len(views)}, "
            f"seed={plan.augmentation_seed}: no valid depth after ground preprocessing."
        )

    def stack(name: str) -> Tensor:
        return torch.from_numpy(np.stack([getattr(view, name) for view in views]))

    rgb = stack("rgb").permute(0, 3, 1, 2).contiguous().float().div_(255)
    rgb = augment_ground_colors(rgb, plan.augmentation_seed)
    height, width = plan.target_hw
    left, top = (size - width) // 2, (size - height) // 2
    padding = (left, size - width - left, top, size - height - top)
    intrinsics = stack("intrinsics")
    intrinsics[:, 0, 2] += left
    intrinsics[:, 1, 2] += top
    poses = stack("pose")[None]
    world_points = pad(stack("world_points_m"), (0, 0, *padding))[None]
    valid = pad(stack("depth_valid"), padding)[None]
    local_poses, local_points, radius = normalize_ground_geometry(poses, world_points, valid)
    span = crop.legacy_uv_span_m
    geo = analytical_geo_transform(poses, annotated[None], radius, span, enu_to_crop=world_to_crop)
    dense_uv = project_to_satellite(local_points, geo)
    gsd = None
    if plan.mask_dataset_root is None:
        dense_valid = valid & ((dense_uv >= 0) & (dense_uv <= 1)).all(dim=-1)
    else:
        dense_valid = valid & pad(stack("non_sky"), padding)[None]
        gsd = torch.tensor([crop.output_gsd_m_per_px], dtype=torch.float32)
    local_centres = -(local_poses[..., :3].mT @ local_poses[..., 3:4])[..., 0]
    camera_uv = 0.5 + annotated[None] / span
    residuals = (project_to_satellite(local_centres, geo) - camera_uv).norm(dim=-1) * span

    return TrainingBatch(
        ground=pad(rgb, padding)[None], satellite=satellite[None], intrinsics=intrinsics[None],
        depth_m=pad(stack("depth_m"), padding)[None], depth_valid=valid, content_valid=pad(stack("content_valid"), padding)[None],
        camera_poses=local_poses, points_camera0=local_points, mean_radius_m=radius,
        geo_parameters=geo.parameters, dense_target_uv=torch.where(valid[..., None], dense_uv, 0.0),
        dense_target_valid=dense_valid, annotated_camera_uv=camera_uv, camera_annotation_residual_m=residuals,
        plans=(plan,), satellite_gsd=gsd,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Check native X-VGGT training samples on CPU.")
    parser.add_argument("--megadepth-root", type=Path, required=True)
    parser.add_argument("--kitti-root", type=Path, required=True)
    parser.add_argument("--megadepth-scene", action="append", help="Optional native training scene to sample")
    parser.add_argument("--kitti-scene", action="append", help="Optional native training scene to sample")
    parser.add_argument("--version", choices=("v1", "v2"), default="v1")
    parser.add_argument("--samples", type=int, default=2)
    parser.add_argument("--views", type=int, default=4)
    parser.add_argument("--aspect-ratio", type=float, help="Use a fixed ground H/W before square padding")
    parser.add_argument("--seed", type=int, default=20260912)
    args = parser.parse_args()
    torch.set_num_threads(2)
    dataset = TrainingDataset(
        megadepth_root=args.megadepth_root, kitti_root=args.kitti_root, samples=args.samples, seed=args.seed, version=args.version,
        megadepth_scenes=tuple(args.megadepth_scene) if args.megadepth_scene else None,
        kitti_scenes=tuple(args.kitti_scene) if args.kitti_scene else None,
    )
    rows = []
    for index in range(len(dataset)):
        batch = dataset[TrainingRequest(index, args.views, args.aspect_ratio)]
        plan, = batch.plans
        rows.append({
            "index": index, "dataset": plan.dataset, "scene": plan.scene_id,
            "views": [frame.view_id for frame in plan.selection.frames],
            "satellite_path": str(plan.selection.satellite_path),
            "crop_origin_xy": plan.satellite.crop.origin_xy,
            "requested_side_m": plan.satellite.requested_side_m,
            "effective_side_m": plan.satellite.effective_side_m,
            "augmentation": {"flip": plan.augmentation.horizontal_flip, "rot90_k": plan.augmentation.rot90_k,
                             "satellite_color_jitter": plan.augmentation.color_jitter},
            "crop_retries": plan.crop_retries, "ground_unpadded_hw": plan.target_hw,
            "input_shape": list(batch.ground.shape), "point_radius_m": float(batch.mean_radius_m[0]),
            "valid_depth_pixels": int(batch.depth_valid.sum()), "dense_target_pixels": int(batch.dense_target_valid.sum()),
            "camera_annotation_residual_mean_m": float(batch.camera_annotation_residual_m.mean()),
        })
    print(json.dumps({"version": args.version, "seed": args.seed, "eligible_scene_counts": dataset.eligible_scene_counts(), "examples": rows},
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

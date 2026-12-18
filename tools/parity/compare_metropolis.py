"""Compare historical and clean X-VGGT on the same CRCV benchmark inputs."""

import argparse
from contextlib import nullcontext
from hashlib import sha256
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import torch
from torch import Tensor

from xvggt import XVGGT
from xvggt.model.checkpoints import load_model_state, read_model_state


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy-root", type=Path, required=True, help="Path to CrossView3D/vggt")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True, help="Processed Metropolis asset root")
    parser.add_argument("--sequence-dir", type=Path, required=True, help="Directory with frames.json and seqs_16.json")
    parser.add_argument("--indices", type=int, nargs="+", default=(9, 1659, 3313))
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--precision", choices=("fp16", "fp32"), default="fp16")
    parser.add_argument("--atol", type=float, default=0.0, help="Extra absolute tolerance beyond legacy repeat error")
    parser.add_argument("--rtol", type=float, default=0.0, help="Extra relative tolerance beyond legacy repeat error")
    args = parser.parse_args()
    if args.device == "cpu" and args.precision != "fp32":
        parser.error("CPU comparison requires --precision fp32.")
    if not all(math.isfinite(value) and value >= 0 for value in (args.atol, args.rtol)):
        parser.error("Tolerances must be finite and nonnegative.")
    if len(args.indices) != len(set(args.indices)) or min(args.indices) < 0:
        parser.error("Sequence indices must be unique and nonnegative.")
    return args


def checked_inputs(dataset, indices, prepare_ground, prepare_satellite):
    """Resolve every asset for a sequence and preprocess with the legacy evaluator."""
    fixtures = {}
    cpu = torch.device("cpu")
    for index in indices:
        sequence = dataset.sequences[index]
        frame_ids = sequence["frames"]
        if len(frame_ids) != 16 or len(set(frame_ids)) != 16:
            raise ValueError(f"Sequence {index} must contain 16 distinct frames.")
        satellite = sequence["sat_crop"]["path"]
        paths = [satellite, *(dataset.frames[frame][key] for frame in frame_ids for key in ("rgb", "depth"))]
        for path in paths:
            if not (dataset.root / path).is_file():
                raise FileNotFoundError(f"Sequence {index}: {dataset.root / path}")
        example = dataset[index]
        ground = prepare_ground(example["images"], device=cpu)[None]
        sat = prepare_satellite(example["sat_image"], device=cpu)[None]
        fixtures[index] = (ground, sat, {"frame_ids": frame_ids, "satellite_crop": sequence["sat_crop"]})
        print(f"Prepared sequence {index}", flush=True)
    return fixtures


def prediction_tensors(poses, geo, extrinsics, intrinsics, centers, points, confidence, camera_uv, point_uv):
    """Collect matching named tensors on CPU for a comparison."""
    tensors = {
        **{f"camera_stage_{i}": tensor for i, tensor in enumerate(poses, 1)},
        **{f"geo_stage_{i}": tensor for i, tensor in enumerate(geo, 1)},
        "world_to_camera": extrinsics,
        "intrinsics": intrinsics,
        "camera_centers": centers,
        "world_points": points,
        "point_confidence": confidence,
        "camera_uv": camera_uv,
        "point_uv": point_uv,
    }
    return {key: tensor.cpu() for key, tensor in tensors.items()}


def compare(actual: Tensor, reference: Tensor, repeat: Tensor, *, atol: float, rtol: float):
    """Measure deviations against the same legacy model's observed repeat error."""
    shapes = [tuple(tensor.shape) for tensor in (actual, reference, repeat)]
    dtypes = [str(tensor.dtype) for tensor in (actual, reference, repeat)]
    if len(set(shapes)) != 1 or len(set(dtypes)) != 1:
        return {"passed": False, "shapes": shapes, "dtypes": dtypes}
    if not all(torch.isfinite(tensor).all() for tensor in (actual, reference, repeat)):
        return {"passed": False, "nonfinite_counts": [int((~torch.isfinite(t)).sum()) for t in (actual, reference, repeat)]}
    reference_float = reference.float()
    error = (actual.float() - reference_float).abs()
    repeat_error = (repeat.float() - reference_float).abs()
    allowed = repeat_error + atol + rtol * reference_float.abs()
    return {
        "passed": bool((error <= allowed).all()),
        "max_abs_error": float(error.max()),
        "mean_abs_error": float(error.mean()),
        "legacy_repeat_max_abs_error": float(repeat_error.max()),
    }


def file_sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@torch.inference_mode()
def main() -> int:
    args = parse_args()
    legacy_root = args.legacy_root.resolve(strict=True)
    sys.path[:0] = [str(legacy_root / "training"), str(legacy_root), str(legacy_root.parent)]
    from data.eval_dataset import EvalDataset
    from eval_utils import decode_pose_predictions, prepare_model_images, prepare_sat_image
    from vggt.models.xvggt_v2 import VGGT

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Run this comparison in the CRCV GPU allocation.")
    dataset = EvalDataset(
        dataset_config=SimpleNamespace(
            root=args.dataset_root,
            frames_json=args.sequence_dir / "frames.json",
            sequences_json=args.sequence_dir / "seqs_16.json",
            aspect_ratio=1.0,
            has_depth=True,
        ),
        common_config=SimpleNamespace(img_size=518, patch_size=14, rescale=False, landscape_check=False, sat_dim=518),
    )
    fixtures = checked_inputs(dataset, args.indices, prepare_model_images, prepare_sat_image)
    weights = read_model_state(args.checkpoint)

    def autocast():
        return torch.autocast("cuda", dtype=torch.float16) if args.precision == "fp16" else nullcontext()

    def run_legacy(legacy, ground, satellite):
        with autocast():
            out = legacy(ground, satellite)
            extrinsics, intrinsics, centers = decode_pose_predictions(out["pose_enc"], ground.shape[-2:])
        return prediction_tensors(
            out["pose_enc_list"], (stage["theta"] for stage in out["theta_list"]),
            extrinsics, intrinsics, centers, out["world_points"], out["world_points_conf"],
            out["sat_cam_uv"], out["sat_uv"],
        )

    legacy = VGGT(enable_depth=False, enable_track=False, enable_geo=True).eval()
    load_model_state(legacy, weights)
    legacy.to(args.device)
    references = {}
    for index, (ground, satellite, _) in fixtures.items():
        inputs = ground.to(args.device), satellite.to(args.device)
        references[index] = (run_legacy(legacy, *inputs), run_legacy(legacy, *inputs))
        print(f"Ran legacy model twice for sequence {index}", flush=True)
    del legacy, inputs
    if args.device == "cuda":
        torch.cuda.empty_cache()

    model = XVGGT().eval()
    load_model_state(model, weights)
    del weights
    model.to(args.device)
    sequences = []
    for index, (ground, satellite, metadata) in fixtures.items():
        with autocast():
            out = model(ground.to(args.device), satellite.to(args.device))
        actual = prediction_tensors(
            out.camera_pose_stages, (stage.parameters for stage in out.geo_stages),
            out.world_to_camera, out.intrinsics, out.camera_centers, out.world_points,
            out.point_confidence, out.camera_uv, out.point_uv,
        )
        del out
        reference, repeat = references.pop(index)
        if actual.keys() != reference.keys() or reference.keys() != repeat.keys():
            raise RuntimeError(f"Sequence {index} produced different prediction fields.")
        errors = {
            key: compare(value, reference[key], repeat[key], atol=args.atol, rtol=args.rtol)
            for key, value in actual.items()
        }
        passed = all(error["passed"] for error in errors.values())
        sequences.append({"index": index, **metadata, "passed": passed, "outputs": errors})
        print(f"Sequence {index} {'passed' if passed else 'failed'}", flush=True)

    passed = all(sequence["passed"] for sequence in sequences)
    report = {
        "passed": passed,
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": file_sha256(args.checkpoint),
        "metadata_sha256": {file: file_sha256(args.sequence_dir / file) for file in ("frames.json", "seqs_16.json")},
        "legacy_root": str(legacy_root),
        "dataset_root": str(args.dataset_root),
        "torch_version": torch.__version__,
        "device": torch.cuda.get_device_name() if args.device == "cuda" else "cpu",
        "precision": args.precision,
        "extra_atol": args.atol,
        "extra_rtol": args.rtol,
        "sequences": sequences,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Parity report written to {args.report}", flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

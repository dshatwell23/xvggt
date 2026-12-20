"""Run the historical Metropolis benchmark with the standalone X-VGGT model."""

import argparse
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import sys


DATASET = "metropolis"
CATALOG_SIZE = 3315
BENCHMARK_SIZE = 1024
SELECTION_SHA256 = "d9fde4d4808de98081d24f9b7dc81fcc5a015c7ebc0eb6564848c0d8d6470306"
METADATA_SHA256 = {
    "frames.json": "249b6fc34af6e810c3de640497bce36b7f557228cf1a02c284124175fe941503",
    "seqs_16.json": "0b4504829931cc64c3f99809940d7732cd1b216c1dda1ffd028a712abbe9e90d",
}
IDENTITY_FIELDS = ("dataset_name", "seq_index", "seq_name", "frame_num")
HEADLINE_METRICS = ("proj_cam_pos_m_mean", "proj_cam_rot_deg_mean", "geo_loc_m_mean", "rel_pose_auc@30")


def check_selection(indices):
    """Guard the ordered benchmark against changes to the catalog or sampler."""
    digest = sha256("\n".join(map(str, indices)).encode("ascii")).hexdigest()
    if len(indices) != BENCHMARK_SIZE or digest != SELECTION_SHA256:
        raise ValueError("The ordered indices differ from the 1,024 archived Metropolis indices.")


def scorer_inputs(output):
    """Adapt the clean prediction to the original scorer's input dictionary."""
    return {
        "pose_enc": output.camera_pose,
        "world_points": output.world_points,
        "theta": {"theta": output.geo_transform.parameters},
        "sat_cam_uv": output.camera_uv,
        "sat_uv": output.point_uv,
    }


def score_sequence(legacy, cfg, model, dataset, index, batch, device, amp_dtype):
    sequence = dataset.sequences[index]
    frame_ids = sequence["frames"]
    if len(set(frame_ids)) != 16 or len(frame_ids) != 16 or batch["ids"].tolist() != frame_ids:
        raise ValueError(f"Metropolis sequence {index} must load its 16 distinct frames in metadata order.")
    ground = legacy.prepare_model_images(batch["images"], device=device).unsqueeze(0)
    satellite = legacy.prepare_sat_image(batch["sat_image"], device=device).unsqueeze(0)
    with legacy._autocast_context(device, amp_dtype):
        output = model(ground, satellite)
    row, _ = legacy._compute_sequence_metrics(
        dataset_name=DATASET, seq_index=index, batch=batch, outputs=scorer_inputs(output), device=device, cfg=cfg,
    )
    return row


def run(args):
    import torch
    from omegaconf import OmegaConf
    from torch.utils.data import DataLoader, Subset

    from compare_metropolis import file_sha256
    from xvggt import XVGGT
    from xvggt.model.checkpoints import load_trained_weights

    if args.output_dir.exists():
        raise FileExistsError(f"Choose a new output directory: {args.output_dir}")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Run the benchmark in the CRCV GPU allocation.")
    legacy_root = args.legacy_root.resolve(strict=True)
    config_path = legacy_root / "training/config/eval_xvggt_v2.yaml"
    sys.path[:0] = [str(legacy_root / "training"), str(legacy_root), str(legacy_root.parent)]
    import eval_xvggt_v2 as legacy

    cfg = OmegaConf.load(config_path)
    cfg.eval.output_dir = str(args.output_dir)
    cfg.eval.save_predictions = False
    dataset_cfg = cfg.data.datasets[DATASET]
    dataset_cfg.root = str(args.dataset_root.resolve(strict=True))
    dataset_cfg.frames_json = str((args.sequence_dir / "frames.json").resolve(strict=True))
    dataset_cfg.sequences_json = str((args.sequence_dir / "seqs_16.json").resolve(strict=True))
    metadata = {
        name: file_sha256(args.sequence_dir / name)
        for name in METADATA_SHA256
    }
    if metadata != METADATA_SHA256:
        raise ValueError(f"Expected the archived test_full Metropolis metadata. Received SHA-256 hashes {metadata}.")

    dataset = legacy._make_eval_dataset(dataset_cfg, cfg.data.common_config)
    if len(dataset) != CATALOG_SIZE:
        raise ValueError(f"Expected {CATALOG_SIZE} source sequences, found {len(dataset)}.")
    indices = legacy._select_dataset_indices(
        len(dataset), DATASET, int(cfg.seed_value), cfg.eval.debug_num_sequences_per_dataset,
    )
    check_selection(indices)
    selected = indices[:args.limit]
    loader = DataLoader(
        Subset(dataset, selected), batch_size=1, shuffle=False,
        num_workers=args.workers, collate_fn=legacy._single_item_collate,
    )
    device = args.device  # The original autocast helper tests for the string "cuda".
    amp_dtype = legacy._resolve_amp_dtype(cfg.eval.amp_dtype)
    checkpoint = args.checkpoint.resolve(strict=True)
    print(f"Loading checkpoint for {len(selected)} Metropolis sequences", flush=True)
    model = XVGGT(image_size=int(cfg.img_size)).eval()
    load_trained_weights(model, checkpoint)
    model.to(device)

    rows, input_examples = [], []
    with torch.inference_mode():
        for count, (index, batch) in enumerate(zip(selected, loader, strict=True), 1):
            rows.append(score_sequence(legacy, cfg, model, dataset, index, batch, device, amp_dtype))
            if count <= 3:
                input_examples.append({
                    "seq_index": index,
                    "frame_ids": batch["ids"].tolist(),
                    "satellite_crop": dataset.sequences[index]["sat_crop"],
                    "sat_mpp": float(batch["sat_mpp"]),
                    "geo_theta_valid": bool(batch["geo_theta_valid"]),
                })
            if count == 1 or count % 16 == 0 or count == len(selected):
                print(f"Scored {count}/{len(selected)} sequences (latest index {index})", flush=True)

    summary = legacy._aggregate_rows(
        rows, dataset_name=DATASET, selected_indices=selected, num_sequences_total=len(dataset),
    )
    provenance = {
        "complete_benchmark": selected == indices,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": file_sha256(checkpoint),
        "legacy_config": str(config_path),
        "legacy_config_sha256": file_sha256(config_path),
        "effective_data_config": OmegaConf.to_container(cfg.data.common_config, resolve=True),
        "effective_dataset_config": OmegaConf.to_container(dataset_cfg, resolve=True),
        "effective_eval_config": OmegaConf.to_container(cfg.eval, resolve=True),
        "metadata_sha256": metadata,
        "selection_sha256": SELECTION_SHA256,
        "seed": int(cfg.seed_value),
        "workers": args.workers,
        "torch_version": torch.__version__,
        "device": torch.cuda.get_device_name() if device == "cuda" else "cpu",
        "precision": str(amp_dtype) if device == "cuda" else "torch.float32",
        "input_examples": input_examples,
    }
    args.output_dir.mkdir(parents=True)
    legacy._write_csv(args.output_dir / "metrics.csv", rows)
    legacy._write_json(args.output_dir / "summary.json", summary)
    legacy._write_json(args.output_dir / "run.json", provenance)
    print(f"Wrote evaluation to {args.output_dir}")
    for metric in HEADLINE_METRICS:
        print(f"{metric} = {summary[metric]:.8g}")


def read_results(directory):
    with (directory / "metrics.csv").open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        columns = set(reader.fieldnames or ())
        if not set(IDENTITY_FIELDS + HEADLINE_METRICS) <= columns:
            raise ValueError(f"Missing benchmark columns in {directory / 'metrics.csv'}.")
        rows = list(reader)
    indices = [int(row["seq_index"]) for row in rows]
    check_selection(indices)
    if any(row["dataset_name"] != DATASET or int(row["frame_num"]) != 16 for row in rows):
        raise ValueError(f"Expected every row in {directory / 'metrics.csv'} to describe 16-view Metropolis.")
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    if (
        summary["dataset_name"], summary["num_sequences_total"], summary["num_sequences_evaluated"],
        summary["selected_sequence_indices"],
    ) != (DATASET, CATALOG_SIZE, BENCHMARK_SIZE, indices):
        raise ValueError(f"Invalid benchmark coverage in {directory / 'summary.json'}.")
    return rows, summary, columns.difference(IDENTITY_FIELDS)


def equal_metric(actual, archived):
    return actual == archived or (math.isnan(actual) and math.isnan(archived))


def compare(args):
    rows, summary, metrics = read_results(args.results_dir)
    archived_rows, archived_summary, archived_metrics = read_results(args.archive_dir)
    if metrics != archived_metrics:
        raise ValueError(f"CSV metric columns differ: {sorted(metrics ^ archived_metrics)}.")
    # read_results has already checked both ordered 1,024-row selections.
    row_pairs = list(zip(rows, archived_rows))
    for actual, archived in row_pairs:
        if any(actual[key] != archived[key] for key in IDENTITY_FIELDS):
            raise ValueError(f"Row identity differs for sequence {actual['seq_index']}.")

    columns = {}
    different_indices = set()
    for metric in sorted(metrics):
        differences, different, nonfinite = [], 0, 0
        for actual, archived in row_pairs:
            value, reference = float(actual[metric]), float(archived[metric])
            index = int(actual["seq_index"])
            if not equal_metric(value, reference):
                different_indices.add(index)
                different += 1
                nonfinite += int(not (math.isfinite(value) and math.isfinite(reference)))
            if math.isfinite(value) and math.isfinite(reference):
                differences.append((abs(value - reference), index))

        value, reference = float(summary[metric]), float(archived_summary[metric])
        max_difference, worst_index = max(differences, default=(None, None))
        columns[metric] = {
            "rows_different": different,
            "nonfinite_row_mismatches": nonfinite,
            "max_absolute_row_delta": max_difference,
            "worst_sequence_index": worst_index if max_difference else None,
            "aggregate_actual": value if math.isfinite(value) else str(value),
            "aggregate_archived": reference if math.isfinite(reference) else str(reference),
            "aggregate_delta": value - reference if math.isfinite(value) and math.isfinite(reference) else None,
            "aggregate_exact_match": equal_metric(value, reference),
        }

    report = {
        "archive_dir": str(args.archive_dir),
        "results_dir": str(args.results_dir),
        "sequence_count": len(rows),
        "selection_sha256": SELECTION_SHA256,
        "exact_match": not different_indices and all(m["aggregate_exact_match"] for m in columns.values()),
        "different_sequence_indices": sorted(different_indices),
        "metrics": columns,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open("w", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"Compared {len(rows)} sequences. {len(different_indices)} sequences have numeric differences.")
    for metric in HEADLINE_METRICS:
        column = columns[metric]
        print(f"{metric} = {column['aggregate_actual']} (archived {column['aggregate_archived']})")
    print(f"Wrote comparison to {args.report}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    evaluate = commands.add_parser("run", help="Evaluate the clean model with the original loader and scorer")
    evaluate.add_argument("--legacy-root", type=Path, required=True, help="Path to CrossView3D/vggt")
    evaluate.add_argument("--checkpoint", type=Path, required=True)
    evaluate.add_argument("--dataset-root", type=Path, required=True)
    evaluate.add_argument("--sequence-dir", type=Path, required=True, help="Directory with archived test_full metadata")
    evaluate.add_argument("--output-dir", type=Path, required=True, help="New directory for metrics.csv, summary.json, run.json")
    evaluate.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    evaluate.add_argument("--workers", type=int, default=0, help="Loader subprocesses (default: load in the main process)")
    evaluate.add_argument("--limit", type=int, help="Run only the first N archived sequences for a smoke test")
    audit = commands.add_parser("compare", help="Compare all 1,024 rows and aggregates to the archive")
    audit.add_argument("--results-dir", type=Path, required=True)
    audit.add_argument("--archive-dir", type=Path, required=True)
    audit.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "compare":
        compare(args)
    else:
        if args.limit is not None and not 1 <= args.limit <= BENCHMARK_SIZE:
            parser.error(f"--limit must be between 1 and {BENCHMARK_SIZE}.")
        if args.workers < 0:
            parser.error("--workers must be nonnegative.")
        run(args)


if __name__ == "__main__":
    main()

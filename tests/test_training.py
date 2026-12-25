"""CPU tests for update boundaries, distributed data cursors, and exact restart."""

from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn

from test_model import IMAGE_SIZE, tiny_model
from xvggt.training.schedule import REFERENCE, build_optimizer


class ScheduleTests(unittest.TestCase):
    def test_reference_boundaries(self):
        self.assertEqual(REFERENCE.total_updates, 80000)
        self.assertTrue(all(rate == 0 for rate in REFERENCE.rates(0).values()))
        for name, start, peak in (
            ("geo_head", 0, 5e-5), ("satellite_tokens", 0, 2e-5), ("top_global_blocks", 8000, 3e-6),
            ("reconstruction_heads", 32000, 1e-5), ("remaining_pretrained", 32000, 3e-6),
        ):
            with self.subTest(group=name):
                self.assertEqual(REFERENCE.rates(start)[name], 0)
                self.assertGreater(REFERENCE.rates(start + 1)[name], 0)
                self.assertEqual(REFERENCE.rates(start + 4000)[name], peak)
                self.assertAlmostEqual(REFERENCE.rates(79999)[name], peak * 0.05)
                self.assertEqual(REFERENCE.rates(80000)[name], REFERENCE.rates(79999)[name])

    def test_zero_lr_accumulates_moments_and_group_membership_is_unique(self):
        model = nn.Module()
        model.aggregator = nn.Module()
        model.aggregator.global_blocks = nn.ModuleList(nn.Linear(1, 1) for _ in range(24))
        model.aggregator.sat_camera_token = nn.Parameter(torch.ones(1))
        model.aggregator.sat_register_token = nn.Parameter(torch.ones(1))
        model.aggregator.fixed = nn.Parameter(torch.ones(1), requires_grad=False)
        model.geo_head = nn.Linear(1, 1)
        model.camera_head = nn.Linear(1, 1)
        model.point_head = nn.Linear(1, 1)
        optimizer, clipping = build_optimizer(model)
        by_group = {group["name"]: {id(param) for param in group["params"]} for group in optimizer.param_groups}
        sizes = {"geo_head": 2, "satellite_tokens": 2, "top_global_blocks": 8,
                 "reconstruction_heads": 4, "remaining_pretrained": 40}
        self.assertEqual({name: len(params) for name, params in by_group.items()}, sizes)
        self.assertEqual(len(set.union(*by_group.values())), sum(sizes.values()))
        self.assertEqual(len({id(param) for group in clipping.values() for param in group}), sum(sizes.values()))

        top = model.aggregator.global_blocks[20].weight
        with torch.no_grad():
            top.zero_()
        original = top.clone()
        for completed in (8000, 8001):
            for group in optimizer.param_groups:
                group["lr"] = REFERENCE.rates(completed)[group["name"]]
            top.grad = torch.ones_like(top)
            optimizer.step()
            self.assertEqual(optimizer.state[top]["step"].item(), completed - 7999)
            self.assertGreater(optimizer.state[top]["exp_avg"].item(), 0)
            self.assertEqual(torch.equal(top, original), completed == 8000)


class _Catalog:
    seed = 42
    default_counts = tuple(range(4, 17))

    def __len__(self):
        return 100000

    def eligible_scene_counts(self):
        return {name: {count: 1 for count in range(4, 33)} for name in ("satmegadepth", "satkitti")}


def _train_module():
    try:
        from xvggt import train
    except ModuleNotFoundError as exc:
        if exc.name not in {"cv2", "PIL", "yaml"}:
            raise
        raise unittest.SkipTest("Install the xvggt train extra to test the trainer.") from exc
    return train


class TrainingTests(unittest.TestCase):
    def test_rank_batches_cover_each_request_once_and_resume_by_update(self):
        _train_module()
        from xvggt.training.batches import TrainingBatches

        batches = TrainingBatches(_Catalog(), updates=12, world_size=4, ground_budget=32, max_scenes=None, fixed_views=None)
        streams = [list(batches.for_rank(rank, 0, 12)) for rank in range(4)]
        ids = []
        for step, rank_batches in enumerate(zip(*streams, strict=True)):
            views = rank_batches[0][0].num_views
            self.assertEqual({request.num_views for batch in rank_batches for request in batch}, {views})
            self.assertTrue(4 <= views <= 16)
            self.assertTrue(all(len(batch) == 32 // views for batch in rank_batches))
            self.assertEqual(len(ids), batches.offsets[step])
            ids.extend(request.index for batch in rank_batches for request in batch)
        self.assertEqual(ids, list(range(batches.offsets[-1])))
        self.assertEqual(list(batches.for_rank(2, 5, 12)), streams[2][5:])
        probe = TrainingBatches(_Catalog(), updates=3, world_size=4, ground_budget=32, max_scenes=1, fixed_views=32)
        self.assertEqual([batch[0].num_views for batch in probe.for_rank(0, 0, 3)], [32] * 3)

    def test_long_view_mix_has_one_long_update_per_block_and_replays_after_resume(self):
        _train_module()
        from xvggt.training.batches import TrainingBatches

        options = dict(updates=100, world_size=4, ground_budget=32, max_scenes=6, fixed_views=None)
        reference = TrainingBatches(_Catalog(), **options)
        mixed = TrainingBatches(_Catalog(), **options, mix_long_views=True)
        long = mixed.views >= 24
        self.assertEqual(long.reshape(-1, 10).sum(axis=1).tolist(), [1] * 10)
        self.assertTrue((mixed.views[long] <= 32).all())
        self.assertTrue((mixed.views[~long] == reference.views[~long]).all())
        self.assertTrue((mixed.scenes_per_rank[long] == 1).all())

        ranks = [list(mixed.for_rank(rank, 0, 100)) for rank in range(4)]
        ids = [request.index for batches in zip(*ranks, strict=True) for batch in batches for request in batch]
        self.assertEqual(ids, list(range(mixed.offsets[-1])))
        resumed = TrainingBatches(_Catalog(), **options, mix_long_views=True)
        for rank, batches in enumerate(ranks):
            self.assertEqual(list(resumed.for_rank(rank, 53, 100)), batches[53:])
        with self.assertRaisesRegex(ValueError, "batch policy"):
            TrainingBatches(_Catalog(), **(options | {"ground_budget": 31}), mix_long_views=True)

    def test_best_uses_complete_validation_and_breaks_ties_by_epoch(self):
        _train_module()
        from xvggt.training.state import epoch_directory, refresh_checkpoint_pointers, write_json

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for epoch, complete, score in ((1, True, 2.0), (2, True, 2.0), (3, False, None)):
                path = epoch_directory(root, epoch)
                path.mkdir(parents=True)
                write_json(path / "summary.json", dict(epoch=epoch, complete_validation=complete, selection_score_m=score,
                                                      completed_updates=epoch * 2, weights=f"{epoch}.pt"))
            refresh_checkpoint_pointers(root, through_epoch=3, final_epoch=3)
            self.assertEqual(json.loads((root / "best.json").read_text())["epoch"], 1)
            self.assertEqual(json.loads((root / "final.json").read_text())["epoch"], 3)

    def test_resume_finishes_pending_validation_and_matches_uninterrupted_updates(self):
        train = _train_module()
        try:
            from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        except ModuleNotFoundError as exc:
            if exc.name != "tensorboard":
                raise
            raise unittest.SkipTest("Install the xvggt train extra to test TensorBoard events.") from exc
        from xvggt.datasets import EvaluationSample
        from xvggt.manifest import VALIDATION_SPLITS, load_validation_manifest
        torch.set_num_threads(2)
        torch.manual_seed(19)
        from xvggt.training_data import TrainingBatch

        class FixtureDataset(_Catalog):
            def __init__(self, *, seed, version, **kwargs):
                self.seed = seed
                self.version = version

            def dataset_at(self, index):
                return ("satmegadepth", "satkitti")[index % 2]

            def __getitem__(self, request):
                views = request.num_views
                shape = (1, views, IMAGE_SIZE, IMAGE_SIZE)
                generator = torch.Generator().manual_seed(request.index)
                mask = torch.ones(shape, dtype=torch.bool)
                points = torch.rand(*shape, 3, generator=generator)
                source = self.dataset_at(request.index)
                plan = SimpleNamespace(dataset=source, request=request)
                return TrainingBatch(
                    torch.rand(1, views, 3, IMAGE_SIZE, IMAGE_SIZE, generator=generator),
                    torch.rand(1, 3, IMAGE_SIZE, IMAGE_SIZE, generator=generator),
                    torch.diag(torch.tensor([20., 20., 1.])).expand(1, views, 3, 3),
                    points[..., 2], mask, mask, torch.eye(4)[:3].expand(1, views, 3, 4),
                    points, torch.ones(1), torch.tensor([[0., 0., 1., 1., 0., -1., 0.5, 0.5]]),
                    points[..., :2], mask, torch.full((1, views, 2), 0.5), torch.zeros(1, views), (plan,),
                    satellite_gsd=torch.tensor([0.35]) if self.version == "v2" else None,
                )

        def make_model(*, version):
            model = tiny_model(version)
            # Force the check to exercise per-rank RNG restoration as well as the data cursor.
            model.register_forward_pre_hook(lambda _model, inputs: (inputs[0] * (0.9 + 0.1 * torch.rand(())), inputs[1]))
            return model

        manifest = load_validation_manifest(image_size=IMAGE_SIZE)
        episodes = [next(ep for ep in manifest if ep.dataset == dataset) for dataset in VALIDATION_SPLITS]
        image = torch.full((1, 3, IMAGE_SIZE, IMAGE_SIZE), 0.5)
        sample = EvaluationSample(
            ground=image[:, None].expand(-1, 16, -1, -1, -1), satellite=image,
            world_to_camera_m=torch.eye(4)[:3].expand(1, 16, 3, 4),
            world_points_m=torch.zeros(1, 16, IMAGE_SIZE, IMAGE_SIZE, 3),
            depth_valid=torch.ones(1, 16, IMAGE_SIZE, IMAGE_SIZE, dtype=torch.bool),
            annotated_camera_xy_m=torch.zeros(1, 16, 2), satellite_path="fixture.png",
        )
        prediction = SimpleNamespace(camera_uv=torch.full((1, 16, 2), 0.6))

        def score(*args, on_episode, **kwargs):
            rows, datasets = [], {}
            for index, episode in enumerate(episodes, start=1):
                metrics = {"camera_localization_m_mean": float(index), "dense_georegistration_m_mean": 2.0 * index}
                on_episode(episode, sample, prediction, metrics)
                rows.append({"dataset": episode.dataset, "sequence_id": episode.sequence_id, **metrics})
                datasets[episode.dataset] = {"metrics": metrics}
            return rows, {"complete_validation": False, "selection_score_m": None, "datasets": datasets}

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            base = root / "vanilla.pt"
            torch.save({key: value for key, value in tiny_model().state_dict().items()
                        if not key.startswith(("geo_head.", "aggregator.sat_"))}, base)
            common = ["xvggt.train", "--device", "cpu", "--smoke", "--workers", "0", "--log-every", "1", "--seed", "19",
                      "--megadepth-root", str(root), "--kitti-root", str(root), "--metropolis-root", str(root)]

            def run(name, flags, validator=score):
                with (
                    patch("sys.argv", common + ["--output-dir", str(root / name)] + flags),
                    patch.object(train, "TrainingDataset", FixtureDataset), patch.object(train, "XVGGT", make_model),
                    patch.object(train, "validate", side_effect=validator), redirect_stdout(StringIO()),
                ):
                    train.main()

            with (
                patch.object(FixtureDataset, "__getitem__", side_effect=RuntimeError("bad depth file")),
                redirect_stderr(StringIO()) as errors,
                self.assertRaisesRegex(RuntimeError, "bad depth file"),
            ):
                run("failed", ["--base-checkpoint", str(base)])
            self.assertIn("[rank 0] Update 1 failed for examples satmegadepth 0", errors.getvalue())
            self.assertIn("RuntimeError: bad depth file", errors.getvalue())

            run("straight", ["--base-checkpoint", str(base)])
            with redirect_stderr(StringIO()), self.assertRaisesRegex(RuntimeError, "interrupted during validation"):
                run("restart", ["--base-checkpoint", str(base)], RuntimeError("interrupted during validation"))
            self.assertFalse((root / "restart/epochs/epoch-0001").exists())
            # A pre-versioned v1 run still resumes with the default CLI.
            metadata = root / "restart/run.json"
            legacy = json.loads(metadata.read_text())
            del legacy["settings"]["model_version"]
            metadata.write_text(json.dumps(legacy))
            run("restart", ["--resume", "--stop-after", "3"])
            self.assertTrue((root / "restart/epochs/epoch-0001/model.pt").is_file())
            with (root / "restart/steps.jsonl").open("ab") as stream:
                stream.write(b'{"uncommitted log tail":')
            run("restart", ["--resume"])

            def read_run(name):
                path = root / name
                state = torch.load(path / "resume.pt", weights_only=True)
                rows = [json.loads(line) for line in (path / "steps.jsonl").read_text().splitlines()]
                self.assertEqual([row["completed_updates"] for row in rows], list(range(1, 7)))
                self.assertEqual(Counter(name for row in rows for name in row["ranks"][0]["datasets"]),
                                 {"satmegadepth": 3, "satkitti": 3})
                self.assertEqual(state["completed_updates"], 6)
                self.assertEqual(state["next_example"], 6)
                self.assertFalse((path / "best.json").exists())
                self.assertTrue((path / "final.json").is_file())
                event_log = EventAccumulator(str(path / "tensorboard")).Reload()
                self.assertEqual([event.step for event in event_log.Scalars("train/loss_total")], list(range(1, 7)))
                for metric, expected in (("camera_localization_m_mean", 2.0), ("dense_georegistration_m_mean", 4.0)):
                    events = event_log.Scalars(f"validation/aggregate/{metric}")
                    self.assertEqual([(event.step, event.value) for event in events], [(2, expected), (4, expected), (6, expected)])
                    self.assertTrue(all(f"validation/{dataset}/{metric}" in event_log.Tags()["scalars"] for dataset in VALIDATION_SPLITS))
                selection = json.loads((path / "figure_sequences.json").read_text())["sequences"]
                for epoch in range(1, 4):
                    figures = path / "figures" / f"epoch-{epoch:04d}"
                    expected = {f"{dataset}/{ids[0]}_{kind}.png" for dataset, ids in selection.items()
                                for kind in ("satellite_alignment", "ground_views")}
                    self.assertEqual({file.relative_to(figures).as_posix() for file in figures.glob("*/*.png")}, expected)
                equivalent_rows = [{key: row[key] for key in ("learning_rates", "losses")} for row in rows]
                return state, equivalent_rows

            first, first_rows = read_run("straight")
            second, second_rows = read_run("restart")
            self.assertEqual(first_rows, second_rows)
            self.assertEqual(first["optimizer"]["param_groups"], second["optimizer"]["param_groups"])
            torch.testing.assert_close(first["optimizer"]["state"], second["optimizer"]["state"], atol=0, rtol=0)
            torch.testing.assert_close(first["model"], second["model"], atol=0, rtol=0)
            self.assertTrue(torch.equal(first["rng"][0]["cpu"], second["rng"][0]["cpu"]))

            run("v2", ["--version", "v2", "--base-checkpoint", str(base), "--stop-after", "3"])
            with redirect_stderr(StringIO()), self.assertRaisesRegex(ValueError, "model_version"):
                run("v2", ["--resume"])
            run("v2", ["--version", "v2", "--resume"])
            state, rows = read_run("v2")
            self.assertEqual(state["model_version"], "v2")
            self.assertIn("loss_camera_relative", rows[-1]["losses"])
            self.assertEqual([r["learning_rates"] for r in rows], [r["learning_rates"] for r in first_rows])
            from xvggt.model.checkpoints import load_model
            with patch("xvggt.model.checkpoints.XVGGT", tiny_model):
                for name, version in (("straight", "v1"), ("v2", "v2")):
                    loaded = load_model(root / name / "epochs/epoch-0003/model.pt")
                    self.assertEqual(loaded.version, version)
                    torch.testing.assert_close(loaded.state_dict(), (first if version == "v1" else state)["model"])

    def test_production_tensorboard_cadence(self):
        _train_module()
        from xvggt.training.telemetry import training_log_step

        self.assertEqual([step for step in range(157) if training_log_step(step, 50)], [1, 50, 100, 150])

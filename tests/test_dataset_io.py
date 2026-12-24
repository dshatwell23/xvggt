"""Dataset reads retry the same asset without resampling or masking corrupt data."""

from contextlib import redirect_stderr
import errno
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import call, patch

import numpy as np

try:
    from PIL import Image
    from xvggt.datasets import _read_depth, _read_metadata, read_native_satellite_crop
    from xvggt.geometry import SquareSatelliteCrop
    from xvggt.training_sources import KITTIScene
except ModuleNotFoundError as exc:
    if exc.name not in {"cv2", "PIL", "yaml"}:
        raise
    raise unittest.SkipTest("Install the xvggt eval extra to test dataset reads.") from exc


class DatasetReadTests(unittest.TestCase):
    def test_kitti_reopens_same_tile_and_preserves_frame_selection(self):
        frames = tuple(dict(rgb=f"{i}.png", depth=f"{i}.png", sat=f"{i}.png", K=np.eye(3),
                            R_c2w=np.eye(3), t_c2w=np.zeros(3), gps=[49., 8.]) for i in range(12))
        scene = KITTIScene(Path("kitti"), "drive", frames, ((0, len(frames)),))
        with patch.object(Image, "open", return_value=Image.new("RGB", (32, 32))):
            reference = scene.select(4, seed=42)
        with (
            patch.object(Image, "open", side_effect=[
                FileNotFoundError(errno.ENOENT, "missing tile"),
                OSError(errno.ESTALE, "stale handle"),
                Image.new("RGB", (32, 32)),
            ]) as opened,
            patch("xvggt.dataset_io.time.sleep") as sleep,
            redirect_stderr(StringIO()) as log,
        ):
            recovered = scene.select(4, seed=42)
        self.assertEqual(opened.call_args_list, [call(reference.satellite_path)] * 3)
        self.assertEqual(sleep.call_args_list, [call(2), call(4)])
        self.assertEqual([f.view_id for f in recovered.frames], [f.view_id for f in reference.frames])
        self.assertIn(str(reference.satellite_path), log.getvalue())
        self.assertIn("missing tile", log.getvalue())
        self.assertIn("Retry 2/6 in 4s", log.getvalue())

    def test_persistent_error_stops_after_six_retries(self):
        failure = OSError(errno.EIO, "read failed")
        with (
            patch.object(Path, "read_bytes", side_effect=failure) as read,
            patch("xvggt.dataset_io.time.sleep") as sleep,
            redirect_stderr(StringIO()) as log,
            self.assertRaises(OSError) as raised,
        ):
            _read_depth(Path("depth.png"))
        self.assertIs(raised.exception, failure)
        self.assertEqual(read.call_count, 7)
        self.assertEqual(sleep.call_args_list, [call(s) for s in (2, 4, 8, 16, 30, 60)])
        self.assertEqual(len(log.getvalue().splitlines()), 6)

    def test_satellite_retry_includes_lazy_pixel_reads(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "tile.png"
            Image.new("RGB", (16, 16), "white").save(path)
            crop = SquareSatelliteCrop((2, 2), 4, 1., 4)
            with (
                patch.object(Image, "open", wraps=Image.open) as opened,
                patch.object(Image.Image, "crop", side_effect=[
                    OSError(errno.EIO, "read failed"), Image.new("RGB", (4, 4), "white"),
                ]),
                patch("xvggt.dataset_io.time.sleep") as sleep,
                redirect_stderr(StringIO()),
            ):
                pixels = read_native_satellite_crop(path, (16, 16), crop, stitched_jpeg=False)
            self.assertEqual(opened.call_args_list, [call(path), call(path)])
            sleep.assert_called_once_with(2)
            self.assertTrue((pixels == 255).all())

    def test_permanent_and_decode_errors_fail_immediately(self):
        with TemporaryDirectory() as folder, patch("xvggt.dataset_io.time.sleep") as sleep:
            path = Path(folder) / "corrupt.png"
            path.write_bytes(b"not an image")
            with self.assertRaisesRegex(ValueError, "Could not decode depth"):
                _read_depth(path)
            with patch.object(Path, "read_text", side_effect=PermissionError(errno.EACCES, "denied")):
                with self.assertRaises(PermissionError):
                    _read_metadata(path)
            sleep.assert_not_called()

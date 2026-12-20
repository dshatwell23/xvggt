"""Render fixed validation scenes in the model's input and satellite coordinates."""

from collections.abc import Mapping, Sequence
import math
from pathlib import Path

from PIL import Image, ImageDraw
from torch import Tensor

from .datasets import EvaluationSample
from .manifest import Episode
from .model.network import XVGGTOutput


def _rgb(image: Tensor) -> Image.Image:
    pixels = image.detach().cpu().float().clamp(0, 1).mul(255).round().byte()
    return Image.fromarray(pixels.permute(1, 2, 0).numpy())


def _satellite(episode: Episode, sample: EvaluationSample, output: XVGGTOutput, caption: str) -> Image.Image:
    image = _rgb(sample.satellite[0])
    draw = ImageDraw.Draw(image)
    crop = episode.crop
    targets = 0.5 + sample.annotated_camera_xy_m[0].float() / crop.legacy_uv_span_m
    expected_xy = crop.legacy_uv_to_output_pixels(targets).tolist()
    predicted_xy = crop.legacy_uv_to_output_pixels(output.camera_uv[0].detach().float().cpu()).tolist()
    radius = max(2, min(image.size) // 100)
    for expected, predicted in zip(expected_xy, predicted_xy, strict=True):
        draw.line((*expected, *predicted), fill=(255, 222, 0), width=2)
    for points, color in ((expected_xy, (34, 197, 94)), (predicted_xy, (239, 68, 68))):
        for x, y in points:
            draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color)

    panel = Image.new("RGB", (image.width, image.height + 40))
    panel.paste(image, (0, 40))
    header = ImageDraw.Draw(panel)
    header.text((4, 3), caption, fill="white")
    header.text((4, 22), "Green: annotation   Red: prediction   Yellow: residual", fill="white")
    return panel


def _ground(ground: Tensor, caption: str) -> Image.Image:
    views, _, height, width = ground.shape  # [V,3,H,W] without display resampling.
    columns = math.ceil(math.sqrt(views))
    rows = math.ceil(views / columns)
    header, label = 20, 16
    grid = Image.new("RGB", (columns * width, header + rows * (height + label)))
    draw = ImageDraw.Draw(grid)
    draw.text((4, 3), caption, fill="white")
    for index, view in enumerate(ground):
        row, column = divmod(index, columns)
        x, y = column * width, header + row * (height + label)
        draw.text((x + 3, y + 2), f"View {index}", fill="white")
        grid.paste(_rgb(view), (x, y + label))
    return grid


def _figure_paths(directory: Path, dataset: str, sequence_id: str) -> tuple[Path, Path]:
    stem = directory / dataset / sequence_id
    return stem.with_name(f"{stem.name}_satellite_alignment.png"), stem.with_name(f"{stem.name}_ground_views.png")


def write_validation_figures(
    episode: Episode, sample: EvaluationSample, output: XVGGTOutput, metrics: dict,
    *, directory: Path, selection: Mapping[str, Sequence[str]],
) -> None:
    """Save the selected scene's annotated and predicted camera positions and input grid."""
    if episode.sequence_id not in selection[episode.dataset]:
        return
    satellite, ground = _figure_paths(directory, episode.dataset, episode.sequence_id)
    satellite.parent.mkdir(parents=True, exist_ok=True)
    caption = f"{episode.dataset}/{episode.sequence_id}"
    error = metrics["camera_localization_m_mean"]
    _satellite(episode, sample, output, f"{caption} | Camera error {error:.2f} m").save(satellite)
    _ground(sample.ground[0], f"{caption} | Ground inputs").save(ground)


def check_validation_figures(directory: Path, selection: Mapping[str, Sequence[str]]) -> None:
    """Verify each selected scene contributed its pair before publishing the epoch."""
    for dataset, sequences in selection.items():
        for sequence_id in sequences:
            for path in _figure_paths(directory, dataset, sequence_id):
                if not path.is_file():
                    raise RuntimeError(f"Validation did not produce the selected figure {path}.")

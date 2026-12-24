"""Hide the operator's side of the overview camera in a recorded dataset.

The leader arm and the operator's hand are visible at the right edge of the overview image.
They move with the demonstrated action, so a policy could learn to watch them instead of the
part, and they are missing when the policy runs alone. This tool writes a copy of a dataset
with that area painted black. The original dataset is never changed.

During a rollout the same area is hidden by the camera plugin in ``plugins/``; the rectangle
is set once as TOP_MASK in ``scripts/config.sh``.

The image statistics in ``meta/stats.json`` are copied unchanged. They are not used by the
training jobs, which normalise images with ImageNet statistics (LeRobot's default).
"""

import argparse
import json
import multiprocessing
import shutil
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import numpy.typing as npt

CODEC = "libsvtav1"
CRF = 24  # finer than the recording (30), because this is a second compression
GOP = 2  # a key frame every 2 frames, like LeRobot, for fast random access in training
PRESET = 8

BLACK_Y, BLACK_UV = 16, 128


@dataclass(frozen=True)
class Box:
    """Pixel rectangle; x1 and y1 are exclusive. Even values align with the colour planes."""

    x0: int
    y0: int
    x1: int
    y1: int

    def __post_init__(self) -> None:
        values = (self.x0, self.y0, self.x1, self.y1)
        if min(values) < 0 or self.x0 >= self.x1 or self.y0 >= self.y1:
            raise ValueError(f"invalid mask rectangle {values}")
        if any(v % 2 for v in values):
            raise ValueError(f"mask coordinates must be even, got {values}")

    @classmethod
    def parse(cls, text: str) -> "Box":
        try:
            x0, y0, x1, y1 = (int(v) for v in text.split(","))
        except ValueError:
            raise ValueError(f"mask must be 'x0,y0,x1,y1', got {text!r}") from None
        return cls(x0, y0, x1, y1)


def paint_black(yuv: npt.NDArray[np.uint8], box: Box) -> None:
    """Paint the box black in a planar yuv420p image of shape (height * 3 / 2, width)."""
    height, width = yuv.shape[0] * 2 // 3, yuv.shape[1]
    if box.x1 > width or box.y1 > height:
        raise ValueError(f"mask {box} does not fit in a {width}x{height} image")
    yuv[box.y0 : box.y1, box.x0 : box.x1] = BLACK_Y
    chroma = yuv[height:].reshape(2, height // 2, width // 2)
    chroma[:, box.y0 // 2 : box.y1 // 2, box.x0 // 2 : box.x1 // 2] = BLACK_UV


def mask_video(src: Path, dst: Path, box: Box) -> int:
    """Write a masked copy of a video with the same frames and timestamps."""
    times: list[Fraction] = []
    with av.open(str(src)) as reader, av.open(str(dst), "w") as writer:
        source = reader.streams.video[0]
        if source.average_rate is None or source.time_base is None:
            raise ValueError(f"{src}: no frame rate")
        options = {"crf": str(CRF), "g": str(GOP), "preset": str(PRESET)}
        target = writer.add_stream(CODEC, source.average_rate, options=options)
        assert isinstance(target, av.VideoStream)
        encoder, decoder = target.codec_context, source.codec_context
        encoder.width, encoder.height = decoder.width, decoder.height
        encoder.pix_fmt = "yuv420p"
        for frame in reader.decode(source):
            if frame.pts is None:
                raise ValueError(f"{src}: frame without timestamp")
            image = frame.to_ndarray(format="yuv420p").astype(np.uint8, copy=False)
            paint_black(image, box)
            masked = av.VideoFrame.from_ndarray(image, format="yuv420p")
            masked.pts, masked.time_base = frame.pts, source.time_base
            times.append(frame.pts * source.time_base)
            writer.mux(target.encode(masked))
        writer.mux(target.encode(None))
    written = frame_times(dst)
    if len(written) != len(times) or any(
        abs(a - b) > Fraction(1, 1000) for a, b in zip(written, times, strict=True)
    ):
        raise RuntimeError(f"{dst}: frames or timestamps differ from {src}")
    return len(times)


def frame_times(path: Path) -> list[Fraction]:
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        return sorted(
            p.pts * p.time_base
            for p in container.demux(stream)
            if p.pts is not None and p.time_base is not None
        )


def mask_dataset(src: Path, dst: Path, camera: str, box: Box, workers: int = 4) -> int:
    """Copy the dataset folder ``src`` to ``dst`` with one camera masked; return its frames."""
    feature = f"observation.images.{camera}"
    info = json.loads((src / "meta" / "info.json").read_text())
    if feature not in info["features"]:
        raise ValueError(f"{src} has no camera {camera!r}")
    if dst.exists():
        raise FileExistsError(f"{dst} already exists")
    videos = sorted((src / "videos" / feature).rglob("*.mp4"))

    partial = dst.with_name(dst.name + ".partial")
    if partial.exists():
        raise FileExistsError(f"{partial} is left over from an interrupted run; remove it first")
    shutil.copytree(
        src, partial, ignore=lambda folder, _: [feature] if folder == str(src / "videos") else []
    )
    targets = [partial / video.relative_to(src) for video in videos]
    for target in targets:
        target.parent.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(workers, multiprocessing.get_context("spawn")) as pool:
        frames = sum(pool.map(mask_video, videos, targets, [box] * len(videos)))
    if frames != info["total_frames"]:
        raise RuntimeError(f"masked {frames} frames, dataset has {info['total_frames']}")

    details = info["features"][feature].setdefault("info", {})
    details.update({"video.crf": CRF, "video.preset": PRESET, "video.g": GOP})
    (partial / "meta" / "info.json").write_text(json.dumps(info, indent=4))
    partial.rename(dst)
    return frames


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0] if __doc__ else None)
    parser.add_argument("source", type=Path, help="folder of the recorded dataset")
    parser.add_argument("target", type=Path, help="folder of the masked copy (must not exist)")
    parser.add_argument("--box", required=True, type=Box.parse, help="x0,y0,x1,y1 in pixels")
    parser.add_argument("--camera", default="top")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    frames = mask_dataset(args.source, args.target, args.camera, args.box, args.workers)
    print(f"{args.target}: {frames} frames masked in camera '{args.camera}'")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

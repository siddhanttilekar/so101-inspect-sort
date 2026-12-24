import json
import re
from pathlib import Path

import av
import numpy as np
import pytest

from so101_inspect_sort.mask import Box, frame_times, main, mask_dataset, mask_video, paint_black

CONFIG = Path(__file__).parents[1] / "scripts" / "config.sh"
BOX = Box(96, 32, 128, 96)
FRAMES = 12


def write_video(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w") as out:
        stream = out.add_stream("libsvtav1", 30, options={"crf": "20", "g": "2", "preset": "12"})
        stream.width, stream.height, stream.pix_fmt = 128, 96, "yuv420p"
        for i in range(FRAMES):
            image = np.full((96, 128, 3), 100 + 8 * i, dtype=np.uint8)
            out.mux(stream.encode(av.VideoFrame.from_ndarray(image, format="rgb24")))
        out.mux(stream.encode(None))


def read_video(path: Path) -> np.ndarray:
    with av.open(str(path)) as container:
        return np.stack([f.to_ndarray(format="rgb24") for f in container.decode(video=0)])


@pytest.fixture
def dataset(tmp_path):
    root = tmp_path / "data_v1"
    for camera in ("top", "wrist"):
        write_video(root / f"videos/observation.images.{camera}/chunk-000/file-000.mp4")
    (root / "meta").mkdir()
    features = {f"observation.images.{c}": {"dtype": "video"} for c in ("top", "wrist")}
    info = {"total_frames": FRAMES, "features": features}
    (root / "meta/info.json").write_text(json.dumps(info))
    return root


@pytest.mark.parametrize("text", ["1,2,3", "a,b,c,d", "4,0,2,8", "-2,0,2,8", "1,0,4,8"])
def test_bad_box_is_rejected(text):
    with pytest.raises(ValueError, match="mask"):
        Box.parse(text)


def test_box_must_fit_in_the_image():
    with pytest.raises(ValueError, match="does not fit"):
        paint_black(np.zeros((144, 128), dtype=np.uint8), Box(0, 0, 130, 10))


def test_video_is_black_inside_and_unchanged_outside(tmp_path):
    src, dst = tmp_path / "a.mp4", tmp_path / "b.mp4"
    write_video(src)
    assert mask_video(src, dst, BOX) == FRAMES
    before, after = read_video(src).astype(int), read_video(dst).astype(int)
    assert after[:, 36:, 100:].max() < 12
    assert abs(after[:, :, :90] - before[:, :, :90]).max() < 8
    assert frame_times(src) == pytest.approx(frame_times(dst))


def test_dataset_copy_masks_one_camera_and_keeps_the_original(dataset, tmp_path):
    original = {p: p.read_bytes() for p in dataset.rglob("*") if p.is_file()}
    target = tmp_path / "data_v1_masked"
    assert main([str(dataset), str(target), "--box", "96,32,128,96", "--workers", "1"]) == 0
    assert {p: p.read_bytes() for p in dataset.rglob("*") if p.is_file()} == original
    wrist = "videos/observation.images.wrist/chunk-000/file-000.mp4"
    assert (target / wrist).read_bytes() == (dataset / wrist).read_bytes()
    top = read_video(target / "videos/observation.images.top/chunk-000/file-000.mp4")
    assert top[:, 36:, 100:].max() < 12
    assert not list(tmp_path.glob("*.partial"))


def test_existing_target_and_unknown_camera_are_refused(dataset, tmp_path):
    with pytest.raises(FileExistsError):
        mask_dataset(dataset, dataset, "top", BOX)
    with pytest.raises(ValueError, match="no camera"):
        mask_dataset(dataset, tmp_path / "x", "side", BOX)


def test_configured_mask_is_valid_and_used_for_rollouts():
    text = CONFIG.read_text()
    match = re.search(r"^TOP_MASK=([\d,]+)$", text, flags=re.MULTILINE)
    assert match
    box = Box.parse(match.group(1))
    assert box.x1 <= 640
    assert box.y1 <= 480
    assert "mask: [${TOP_MASK}]" in text
    for name in ("rollout.sh", "rollout_eval.sh"):
        assert '--robot.cameras="$ROLLOUT_CAMERAS"' in (CONFIG.parent / name).read_text()

"""OpenCV camera that paints a fixed rectangle black, to match a masked training dataset.

LeRobot finds this package by its name prefix and registers the camera type ``masked_opencv``.
"""

import logging
import subprocess
import sys
from dataclasses import dataclass, field
from typing import Any

from lerobot.cameras.configs import CameraConfig
from lerobot.cameras.opencv import OpenCVCamera, OpenCVCameraConfig
from numpy.typing import NDArray

logger = logging.getLogger(__name__)

# Opens the camera and reads one frame; exit code 0 means a frame arrived.
WAKE_SCRIPT = """
import sys, cv2
source = sys.argv[1]
camera = cv2.VideoCapture(int(source) if source.isdigit() else source)
sys.exit(0 if camera.isOpened() and camera.read()[0] else 1)
"""


def wake_camera(source: str, attempts: int = 4, timeout_s: float = 6.0) -> None:
    """Read one frame in a separate process, repeating if the camera hangs.

    After a longer pause the RealSense D415 sometimes delivers no frame on its first start.
    A blocked read cannot be cancelled inside this process, but a separate one can be killed.
    """
    for attempt in range(1, attempts + 1):
        try:
            command = [sys.executable, "-c", WAKE_SCRIPT, source]
            if subprocess.run(command, timeout=timeout_s, check=False).returncode == 0:
                return
        except subprocess.TimeoutExpired:
            pass
        logger.warning("Camera %s gave no frame (attempt %d of %d)", source, attempt, attempts)
    raise ConnectionError(f"Camera {source} gave no frame in {attempts} attempts; replug it")


@CameraConfig.register_subclass("masked_opencv")
@dataclass
class MaskedOpenCVCameraConfig(OpenCVCameraConfig):
    mask: list[int] = field(default_factory=list)  # x0, y0, x1, y1 in pixels, end exclusive

    def __post_init__(self) -> None:
        super().__post_init__()
        if len(self.mask) != 4:
            raise ValueError(f"mask must be [x0, y0, x1, y1], got {self.mask}")
        x0, y0, x1, y1 = self.mask
        if not (0 <= x0 < x1 and 0 <= y0 < y1):
            raise ValueError(f"invalid mask rectangle {self.mask}")


class MaskedOpenCVCamera(OpenCVCamera):
    def __init__(self, config: MaskedOpenCVCameraConfig):
        super().__init__(config)
        self.mask = config.mask

    def connect(self, warmup: bool = True) -> None:
        wake_camera(str(self.index_or_path))
        super().connect(warmup)

    def _postprocess_image(self, image: NDArray[Any]) -> NDArray[Any]:
        frame = super()._postprocess_image(image)
        x0, y0, x1, y1 = self.mask
        frame[y0:y1, x0:x1] = 0
        return frame

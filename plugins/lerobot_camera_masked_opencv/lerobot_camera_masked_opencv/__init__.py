"""OpenCV camera that paints a fixed rectangle black, to match a masked training dataset.

LeRobot finds this package by its name prefix and registers the camera type ``masked_opencv``.
"""

from dataclasses import dataclass, field
from typing import Any

from lerobot.cameras.configs import CameraConfig
from lerobot.cameras.opencv import OpenCVCamera, OpenCVCameraConfig
from numpy.typing import NDArray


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

    def _postprocess_image(self, image: NDArray[Any]) -> NDArray[Any]:
        frame = super()._postprocess_image(image)
        x0, y0, x1, y1 = self.mask
        frame[y0:y1, x0:x1] = 0
        return frame

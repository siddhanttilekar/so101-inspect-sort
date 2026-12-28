"""Inspector: tells the variant of a part, or that it is unknown, from wrist-camera pictures.

Patch features of a pretrained ResNet18 are compared with a memory of patches of the known parts
(as in PatchCore). A large distance means an unknown part. A linear classifier on the same
features names the variant. Runs in the LeRobot environment.
"""

import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torchvision.models import resnet18

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from so101_inspect_sort.inspection import (  # noqa: E402
    VARIANTS,
    ApproachWatcher,
    Evidence,
    decide,
)

EVERY = 5  # steps between two judged pictures
WINDOW = 55  # steps before the grip that count (1.8 s)
SKIP = 8  # last steps before the grip: the fingers close
SIZE = 224
BACKGROUND = 200
MEMORY = 40_000


def crop_part(image: np.ndarray) -> np.ndarray | None:
    """Cut out the blue part of an RGB picture on a plain background; None if not fully visible."""
    image = cv2.GaussianBlur(image, (3, 3), 0)
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    blue = cv2.inRange(hsv, (95, 90, 20), (130, 255, 255))
    blue = cv2.morphologyEx(blue, cv2.MORPH_OPEN, np.ones((5, 5)))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(blue)
    if count < 2:
        return None
    part = 1 + stats[1:, cv2.CC_STAT_AREA].argmax()
    x, y, w, h, area = stats[part]
    height, width = image.shape[:2]
    if area < 2500 or x <= 1 or y <= 1 or x + w >= width - 1 or y + h >= height - 1:
        return None
    mask = np.uint8(labels == part) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((25, 25)))  # keeps the hole
    scale = SIZE / (1.24 * max(w, h))
    center = SIZE / 2
    move = np.float32(
        [[scale, 0, center - (x + w / 2) * scale], [0, scale, center - (y + h / 2) * scale]]
    )
    border = (BACKGROUND,) * 3
    picture = cv2.warpAffine(image, move, (SIZE, SIZE), borderValue=border)
    mask = cv2.dilate(cv2.warpAffine(mask, move, (SIZE, SIZE)), np.ones((5, 5)))
    return np.where(mask[..., None] > 0, picture, BACKGROUND).astype(np.uint8)


class Features(torch.nn.Module):
    """Normalised patch features of layers 2 and 3 of ResNet18 (28 x 28 patches)."""

    def __init__(self) -> None:
        super().__init__()
        self.net = resnet18(weights="IMAGENET1K_V1").eval()
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406])[:, None, None])
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225])[:, None, None])

    @torch.no_grad()
    def forward(self, pictures: torch.Tensor) -> torch.Tensor:
        net = self.net
        x = (pictures.permute(0, 3, 1, 2).float() / 255 - self.mean) / self.std
        x = net.layer1(net.maxpool(net.relu(net.bn1(net.conv1(x)))))
        second = net.layer2(x)
        third = net.layer3(second)
        fine = F.avg_pool2d(second, 3, 1, 1)
        coarse = F.interpolate(F.avg_pool2d(third, 3, 1, 1), size=fine.shape[-2:], mode="bilinear")
        both = torch.cat([F.normalize(fine, dim=1), F.normalize(coarse, dim=1)], 1)
        return both.permute(0, 2, 3, 1)


def pool(features: torch.Tensor) -> torch.Tensor:
    return F.adaptive_avg_pool2d(features.permute(0, 3, 1, 2), 4).flatten(1)


def fit(features: torch.Tensor, labels: torch.Tensor, device: str) -> dict[str, torch.Tensor]:
    """Memory of patches and linear classifier for pictures with known variants."""
    labels = labels.to(device)
    patches = features.reshape(-1, features.shape[-1])
    order = torch.randperm(len(patches), generator=torch.Generator().manual_seed(0))
    x = pool(features).to(device)
    mean, std = x.mean(0), x.std(0) + 1e-6
    x = (x - mean) / std
    torch.manual_seed(0)
    linear = torch.nn.Linear(x.shape[1], len(VARIANTS)).to(device)
    optimizer = torch.optim.AdamW(linear.parameters(), 1e-3, weight_decay=1e-2)
    for _ in range(300):
        optimizer.zero_grad()
        F.cross_entropy(linear(x), labels).backward()
        optimizer.step()
    return {
        "memory": patches[order[:MEMORY]].to(device),
        "mean": mean,
        "std": std,
        "weight": linear.weight.detach(),
        "bias": linear.bias.detach(),
    }


@torch.no_grad()
def judge(model: dict[str, torch.Tensor], features: torch.Tensor) -> tuple[Any, Any]:
    """Distance to the known parts and variant probabilities of each picture."""
    memory = model["memory"]
    n = len(features)
    patches = features.reshape(-1, features.shape[-1]).split(2048)
    nearest = torch.cat([torch.cdist(p.to(memory.device), memory).min(1)[0] for p in patches])
    scores = nearest.reshape(n, -1).topk(5, 1)[0].mean(1)
    x = (pool(features).to(memory.device) - model["mean"]) / model["std"]
    probabilities = (x @ model["weight"].T + model["bias"]).softmax(1)
    return scores.cpu().numpy(), probabilities.cpu().numpy()


class Inspector:
    """Judge the pictures of one approach after the other and answer when the gripper closes."""

    def __init__(self, path: str, device: str = "cuda") -> None:
        self.model = torch.load(path, map_location=device, weights_only=True)
        self.limit = float(self.model.pop("limit"))
        self.device = device
        self.features = Features().to(device)
        self.trial = 0
        self.reset()
        self.judge_picture(np.full((SIZE, SIZE, 3), BACKGROUND, np.uint8))  # warm up

    def reset(self) -> None:
        self.step = 0
        self.watcher = ApproachWatcher()
        self.evidence = Evidence(WINDOW, SKIP)

    def judge_picture(self, picture: np.ndarray) -> tuple[float, np.ndarray]:
        batch = torch.from_numpy(picture)[None].to(self.device)
        scores, probabilities = judge(self.model, self.features(batch))
        return float(scores[0]), probabilities[0]

    def observe(self, image: np.ndarray, gripper: float) -> tuple[str, float] | None:
        """Process one control step; returns (variant or unknown, score) at the grip.

        There is one answer until reset() is called, see ApproachWatcher.finished().
        """
        closing = self.watcher.update(gripper)
        if closing:
            return decide(*self.evidence.select(self.step), self.limit)
        if self.watcher.opened and not self.watcher.closed and self.step % EVERY == 0:
            picture = crop_part(image)
            if picture is not None:
                self.evidence.add(self.step, *self.judge_picture(picture))
        self.step += 1
        return None

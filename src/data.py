"""Dataset loading and paper-matched image preprocessing for PulmoX-Net."""

from __future__ import annotations

import csv
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


IMAGE_SIZE = 299


def set_seed(seed: int) -> None:
    """Make data order and model initialization reproducible where possible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def preprocess_cxr(image_bgr: np.ndarray) -> np.ndarray:
    """Apply the conservative PulmoX-Net preprocessing described in the paper.

    Input is OpenCV BGR. Output is a 299x299 float32 RGB array in [0, 1].
    """
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    denoised = cv2.medianBlur(gray, 3)
    smoothed = cv2.GaussianBlur(denoised, (3, 3), sigmaX=1.0)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(smoothed)
    resized = cv2.resize(enhanced, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)
    normalized = resized.astype(np.float32) / 255.0
    return np.repeat(normalized[..., None], repeats=3, axis=2)


def augment_train(image: np.ndarray, rng: random.Random) -> np.ndarray:
    """Training-only flip, rotation, zoom, and shift from the paper protocol."""
    height, width = image.shape[:2]
    if rng.random() < 0.5:
        image = cv2.flip(image, 1)
    angle = rng.uniform(-15.0, 15.0)
    zoom = rng.uniform(0.8, 1.2)
    shift_x = rng.uniform(-0.1, 0.1) * width
    shift_y = rng.uniform(-0.1, 0.1) * height
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, zoom)
    matrix[:, 2] += (shift_x, shift_y)
    return cv2.warpAffine(
        image,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )


class ChestXrayDataset(Dataset[tuple[torch.Tensor, int]]):
    """Loads only the records assigned to one immutable manifest split."""

    def __init__(self, data_dir: Path, manifest_path: Path, split: str, training: bool, seed: int) -> None:
        with manifest_path.open(newline="", encoding="utf-8") as file:
            records = [row for row in csv.DictReader(file) if row["split"] == split]
        if not records:
            raise ValueError(f"No records marked '{split}' in {manifest_path}.")
        self.data_dir = data_dir
        self.records = records
        self.training = training
        self.rng = random.Random(seed)
        self.class_names = sorted({row["label"] for row in records})
        self.class_to_index = {name: index for index, name in enumerate(self.class_names)}

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        record = self.records[index]
        path = self.data_dir / record["relative_path"]
        # OpenCV's Windows ``imread`` can fail for the dataset's accented
        # Portuguese directory names.  Reading bytes through pathlib/NumPy and
        # decoding them in OpenCV preserves Unicode paths without modifying
        # the source image.
        try:
            encoded = np.fromfile(path, dtype=np.uint8)
            image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        except OSError as error:
            raise RuntimeError(f"Could not read audited image: {path}") from error
        if image is None:
            raise RuntimeError(f"Could not read audited image: {path}")
        image = preprocess_cxr(image)
        if self.training:
            image = augment_train(image, self.rng)
        tensor = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1)))
        return tensor, self.class_to_index[record["label"]]

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageOps
from torch.utils.data import Dataset


@dataclass(frozen=True)
class CocoSample:
    image_id: int
    file_name: str
    width: int
    height: int
    annotations: tuple[dict[str, Any], ...]


def load_coco_samples(data_dir: str | Path, annotation_name: str = "_annotations.coco.json") -> list[CocoSample]:
    data_dir = Path(data_dir)
    annotation_path = data_dir / annotation_name
    with annotation_path.open("r", encoding="utf-8") as f:
        coco = json.load(f)

    annotations_by_image: dict[int, list[dict[str, Any]]] = {}
    for annotation in coco.get("annotations", []):
        image_id = int(annotation["image_id"])
        annotations_by_image.setdefault(image_id, []).append(annotation)

    samples: list[CocoSample] = []
    for image in coco.get("images", []):
        file_name = image["file_name"]
        image_path = data_dir / file_name
        if not image_path.exists():
            continue
        image_id = int(image["id"])
        annotations = tuple(annotations_by_image.get(image_id, []))
        samples.append(
            CocoSample(
                image_id=image_id,
                file_name=file_name,
                width=int(image["width"]),
                height=int(image["height"]),
                annotations=annotations,
            )
        )

    if not samples:
        raise RuntimeError(f"No samples found in {data_dir}")
    return samples


def split_samples(
    samples: list[CocoSample],
    val_fraction: float = 0.2,
    seed: int = 42,
) -> tuple[list[CocoSample], list[CocoSample]]:
    samples = list(samples)
    rng = random.Random(seed)
    rng.shuffle(samples)

    val_count = max(1, int(round(len(samples) * val_fraction))) if len(samples) > 1 else 0
    val_samples = samples[:val_count]
    train_samples = samples[val_count:]
    if not train_samples:
        train_samples, val_samples = samples, []
    return train_samples, val_samples


class CocoSegmentationDataset(Dataset):
    def __init__(
        self,
        data_dir: str | Path,
        samples: list[CocoSample],
        image_size: int = 256,
        augment: bool = False,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.samples = samples
        self.image_size = int(image_size)
        self.augment = augment

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        sample = self.samples[index]
        image = Image.open(self.data_dir / sample.file_name).convert("L")
        mask = self.render_mask(sample)

        image = image.resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)
        mask = mask.resize((self.image_size, self.image_size), Image.Resampling.NEAREST)

        if self.augment:
            if random.random() < 0.5:
                image = ImageOps.mirror(image)
                mask = ImageOps.mirror(mask)
            if random.random() < 0.5:
                image = ImageOps.flip(image)
                mask = ImageOps.flip(mask)

        image_array = np.asarray(image, dtype=np.float32) / 255.0
        image_array = (image_array - 0.5) / 0.5
        mask_array = (np.asarray(mask, dtype=np.float32) > 127).astype(np.float32)

        image_tensor = torch.from_numpy(image_array[None, :, :])
        mask_tensor = torch.from_numpy(mask_array[None, :, :])
        return image_tensor, mask_tensor, sample.file_name

    def render_mask(self, sample: CocoSample) -> Image.Image:
        mask = Image.new("L", (sample.width, sample.height), 0)
        draw = ImageDraw.Draw(mask)

        for annotation in sample.annotations:
            if int(annotation.get("category_id", 1)) == 0:
                continue
            segmentation = annotation.get("segmentation")
            if not segmentation:
                continue

            if isinstance(segmentation, list):
                for polygon in segmentation:
                    self._draw_polygon(draw, polygon)
            elif isinstance(segmentation, dict):
                self._draw_uncompressed_rle(mask, segmentation)

        return mask

    def estimate_pixel_balance(self) -> tuple[int, int]:
        positive = 0
        total = 0
        for sample in self.samples:
            mask = self.render_mask(sample)
            mask = mask.resize((self.image_size, self.image_size), Image.Resampling.NEAREST)
            mask_array = np.asarray(mask, dtype=np.uint8) > 0
            positive += int(mask_array.sum())
            total += int(mask_array.size)
        negative = total - positive
        return positive, negative

    @staticmethod
    def _draw_polygon(draw: ImageDraw.ImageDraw, polygon: Any) -> None:
        if not isinstance(polygon, list) or len(polygon) < 6:
            return
        points = []
        for i in range(0, len(polygon) - 1, 2):
            points.append((float(polygon[i]), float(polygon[i + 1])))
        if len(points) >= 3:
            draw.polygon(points, outline=255, fill=255)

    @staticmethod
    def _draw_uncompressed_rle(mask: Image.Image, rle: dict[str, Any]) -> None:
        counts = rle.get("counts")
        size = rle.get("size")
        if not isinstance(counts, list) or not isinstance(size, list) or len(size) != 2:
            return

        height, width = int(size[0]), int(size[1])
        values = []
        current = 0
        for count in counts:
            values.extend([current] * int(count))
            current = 1 - current

        array = np.asarray(values, dtype=np.uint8)
        if array.size != height * width:
            return

        array = array.reshape((width, height)).T * 255
        rle_mask = Image.fromarray(array).resize(mask.size, Image.Resampling.NEAREST)
        mask.paste(ImageChops_lighter(mask, rle_mask))


def ImageChops_lighter(left: Image.Image, right: Image.Image) -> Image.Image:
    from PIL import ImageChops

    return ImageChops.lighter(left, right)

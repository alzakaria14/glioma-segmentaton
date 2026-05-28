from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch import nn
from torch.utils.data import DataLoader

from coco_segmentation_dataset import CocoSegmentationDataset, load_coco_samples, split_samples
from unet_model import UNet


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def dice_loss(logits: torch.Tensor, targets: torch.Tensor, smooth: float = 1.0) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    dims = (1, 2, 3)
    intersection = (probs * targets).sum(dims)
    denominator = probs.sum(dims) + targets.sum(dims)
    dice = (2.0 * intersection + smooth) / (denominator + smooth)
    return 1.0 - dice.mean()


@torch.no_grad()
def batch_metrics(logits: torch.Tensor, targets: torch.Tensor, threshold: float = 0.5) -> tuple[float, float]:
    preds = (torch.sigmoid(logits) >= threshold).float()
    dims = (1, 2, 3)
    intersection = (preds * targets).sum(dims)
    pred_sum = preds.sum(dims)
    target_sum = targets.sum(dims)
    union = pred_sum + target_sum - intersection

    dice = (2.0 * intersection + 1.0) / (pred_sum + target_sum + 1.0)
    iou = (intersection + 1.0) / (union + 1.0)
    return float(dice.mean().item()), float(iou.mean().item())


def resolve_pos_weight(value: str, dataset: CocoSegmentationDataset) -> float | None:
    if value.lower() in {"none", "0", "false"}:
        return None
    if value.lower() != "auto":
        return float(value)

    positive, negative = dataset.estimate_pixel_balance()
    if positive <= 0:
        return None
    return float(max(1.0, min(20.0, negative / positive)))


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    scaler: torch.amp.GradScaler,
    use_amp: bool,
) -> tuple[float, float, float]:
    model.train()
    total_loss = 0.0
    total_dice = 0.0
    total_iou = 0.0

    for images, masks, _ in loader:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, masks) + dice_loss(logits, masks)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        dice, iou = batch_metrics(logits.detach(), masks)
        batch_size = images.size(0)
        total_loss += float(loss.item()) * batch_size
        total_dice += dice * batch_size
        total_iou += iou * batch_size

    count = len(loader.dataset)
    return total_loss / count, total_dice / count, total_iou / count


@torch.no_grad()
def validate_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float, float]:
    model.eval()
    total_loss = 0.0
    total_dice = 0.0
    total_iou = 0.0

    for images, masks, _ in loader:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        logits = model(images)
        loss = criterion(logits, masks) + dice_loss(logits, masks)
        dice, iou = batch_metrics(logits, masks)

        batch_size = images.size(0)
        total_loss += float(loss.item()) * batch_size
        total_dice += dice * batch_size
        total_iou += iou * batch_size

    count = len(loader.dataset)
    return total_loss / count, total_dice / count, total_iou / count


@torch.no_grad()
def evaluate_dataset(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> dict[str, float]:
    loss, dice, iou = validate_epoch(model, loader, criterion, device)
    return {"loss": loss, "dice": dice, "iou": iou}


def save_checkpoint(
    path: Path,
    model: UNet,
    epoch: int,
    metrics: dict[str, float],
    args: argparse.Namespace,
) -> None:
    checkpoint = {
        "model_state": model.state_dict(),
        "epoch": epoch,
        "metrics": metrics,
        "config": {
            "image_size": int(args.image_size),
            "in_channels": 1,
            "out_channels": 1,
            "base_channels": int(args.base_channels),
            "threshold": float(args.threshold),
            "min_area_ratio": float(args.min_area_ratio),
            "min_component_area_ratio": float(args.min_component_area_ratio),
            "min_component_pixels": int(args.min_component_pixels),
            "min_component_mean_probability": float(args.min_component_mean_probability),
            "min_component_peak_probability": float(args.min_component_peak_probability),
            "normalization": {"mean": 0.5, "std": 0.5},
        },
    }
    torch.save(checkpoint, path)


@torch.no_grad()
def save_preview(
    model: UNet,
    dataset: CocoSegmentationDataset,
    device: torch.device,
    output_path: Path,
    threshold: float,
) -> None:
    if len(dataset) == 0:
        return

    image_tensor, mask_tensor, file_name = dataset[0]
    logits = model(image_tensor.unsqueeze(0).to(device))
    pred = (torch.sigmoid(logits)[0, 0].cpu().numpy() >= threshold).astype(np.uint8) * 255

    image = Image.open(dataset.data_dir / file_name).convert("RGB")
    true_mask = Image.fromarray((mask_tensor[0].numpy() * 255).astype(np.uint8))
    pred_mask = Image.fromarray(pred)
    true_mask = true_mask.resize(image.size, Image.Resampling.NEAREST)
    pred_mask = pred_mask.resize(image.size, Image.Resampling.NEAREST)

    overlay = image.convert("RGBA")
    red = Image.new("RGBA", image.size, (255, 0, 0, 0))
    red.putalpha(pred_mask.point(lambda value: 120 if value > 0 else 0))
    overlay = Image.alpha_composite(overlay, red)

    draw = ImageDraw.Draw(overlay)
    draw.text((8, 8), "red: prediction", fill=(255, 255, 255, 255))
    draw.text((8, 28), "validation preview", fill=(255, 255, 255, 255))

    canvas = Image.new("RGB", (image.width * 3, image.height), (20, 20, 20))
    canvas.paste(image, (0, 0))
    canvas.paste(Image.merge("RGB", (true_mask, true_mask, true_mask)), (image.width, 0))
    canvas.paste(overlay.convert("RGB"), (image.width * 2, 0))
    canvas.save(output_path)


def write_metadata(output_dir: Path, metadata: dict) -> None:
    with (output_dir / "metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)


def default_split_dir(train_dir: Path, name: str) -> Path | None:
    candidate = train_dir.resolve().parent / name
    return candidate if (candidate / "_annotations.coco.json").exists() else None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train U-Net for glioma segmentation from Roboflow COCO data.")
    parser.add_argument("--data-dir", default="train", help="Training folder containing images and _annotations.coco.json")
    parser.add_argument("--valid-dir", default=None, help="Validation folder. Defaults to sibling folder named valid.")
    parser.add_argument("--test-dir", default=None, help="Test folder. Defaults to sibling folder named test.")
    parser.add_argument("--output-dir", default="runs/unet_glioma", help="Output folder for checkpoints")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--min-area-ratio", type=float, default=0.003)
    parser.add_argument("--min-component-area-ratio", type=float, default=0.003)
    parser.add_argument("--min-component-pixels", type=int, default=80)
    parser.add_argument("--min-component-mean-probability", type=float, default=0.58)
    parser.add_argument("--min-component-peak-probability", type=float, default=0.75)
    parser.add_argument("--pos-weight", default="auto", help="'auto', 'none', or a numeric BCE positive weight")
    parser.add_argument("--cpu", action="store_true", help="Force CPU training")
    parser.add_argument("--no-amp", action="store_true", help="Disable CUDA mixed precision")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    data_dir = Path(args.data_dir)
    valid_dir = Path(args.valid_dir) if args.valid_dir else default_split_dir(data_dir, "valid")
    test_dir = Path(args.test_dir) if args.test_dir else default_split_dir(data_dir, "test")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True

    train_samples = load_coco_samples(data_dir)
    using_folder_splits = valid_dir is not None and valid_dir.exists()
    if using_folder_splits:
        val_samples = load_coco_samples(valid_dir)
    else:
        train_samples, val_samples = split_samples(train_samples, args.val_fraction, args.seed)

    train_dataset = CocoSegmentationDataset(data_dir, train_samples, args.image_size, augment=True)
    val_dataset = CocoSegmentationDataset(
        valid_dir if using_folder_splits else data_dir,
        val_samples,
        args.image_size,
        augment=False,
    )
    test_dataset = None
    if test_dir is not None and test_dir.exists():
        test_dataset = CocoSegmentationDataset(
            test_dir,
            load_coco_samples(test_dir),
            args.image_size,
            augment=False,
        )

    pos_weight = resolve_pos_weight(args.pos_weight, train_dataset)
    if pos_weight is None:
        criterion = nn.BCEWithLogitsLoss()
    else:
        criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], device=device))

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
    )

    model = UNet(in_channels=1, out_channels=1, base_channels=args.base_channels).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))
    use_amp = device.type == "cuda" and not args.no_amp
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Samples: train={len(train_dataset)} val={len(val_dataset)} test={len(test_dataset) if test_dataset else 0}")
    print(f"Train dir: {data_dir}")
    print(f"Valid dir: {valid_dir if using_folder_splits else 'random split from train'}")
    print(f"Test dir: {test_dir if test_dataset else 'none'}")
    print(f"Image size: {args.image_size}x{args.image_size}")
    print(f"BCE pos_weight: {pos_weight if pos_weight is not None else 'none'}")

    history_path = output_dir / "history.csv"
    best_dice = -1.0
    best_metrics: dict[str, float] = {}

    with history_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "epoch",
                "lr",
                "train_loss",
                "train_dice",
                "train_iou",
                "val_loss",
                "val_dice",
                "val_iou",
            ],
        )
        writer.writeheader()

        for epoch in range(1, args.epochs + 1):
            train_loss, train_dice, train_iou = train_epoch(
                model, train_loader, optimizer, criterion, device, scaler, use_amp
            )

            if len(val_dataset) > 0:
                val_loss, val_dice, val_iou = validate_epoch(model, val_loader, criterion, device)
            else:
                val_loss, val_dice, val_iou = train_loss, train_dice, train_iou

            scheduler.step()
            lr = optimizer.param_groups[0]["lr"]
            row = {
                "epoch": epoch,
                "lr": lr,
                "train_loss": train_loss,
                "train_dice": train_dice,
                "train_iou": train_iou,
                "val_loss": val_loss,
                "val_dice": val_dice,
                "val_iou": val_iou,
            }
            writer.writerow(row)
            f.flush()

            print(
                f"Epoch {epoch:03d}/{args.epochs} "
                f"loss={train_loss:.4f} dice={train_dice:.4f} iou={train_iou:.4f} "
                f"val_loss={val_loss:.4f} val_dice={val_dice:.4f} val_iou={val_iou:.4f}"
            )

            metrics = {
                "train_loss": train_loss,
                "train_dice": train_dice,
                "train_iou": train_iou,
                "val_loss": val_loss,
                "val_dice": val_dice,
                "val_iou": val_iou,
            }
            save_checkpoint(output_dir / "last_model.pt", model, epoch, metrics, args)
            if val_dice > best_dice:
                best_dice = val_dice
                best_metrics = metrics
                save_checkpoint(output_dir / "best_model.pt", model, epoch, metrics, args)

    best_checkpoint = torch.load(output_dir / "best_model.pt", map_location=device, weights_only=False)
    model.load_state_dict(best_checkpoint["model_state"])

    test_metrics = None
    if test_dataset is not None:
        test_loader = DataLoader(
            test_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=device.type == "cuda",
            persistent_workers=args.num_workers > 0,
        )
        test_metrics = evaluate_dataset(model, test_loader, criterion, device)
        with (output_dir / "test_metrics.json").open("w", encoding="utf-8") as f:
            json.dump(test_metrics, f, indent=2)
        print(
            "Test metrics "
            f"loss={test_metrics['loss']:.4f} "
            f"dice={test_metrics['dice']:.4f} "
            f"iou={test_metrics['iou']:.4f}"
        )

    save_preview(model, val_dataset if len(val_dataset) else train_dataset, device, output_dir / "preview.png", args.threshold)

    metadata = {
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "samples": {
            "train": len(train_dataset),
            "val": len(val_dataset),
            "test": len(test_dataset) if test_dataset else 0,
            "total": len(train_dataset) + len(val_dataset) + (len(test_dataset) if test_dataset else 0),
        },
        "split_dirs": {
            "train": str(data_dir),
            "valid": str(valid_dir) if using_folder_splits else None,
            "test": str(test_dir) if test_dataset else None,
        },
        "best_metrics": best_metrics,
        "test_metrics": test_metrics,
        "args": vars(args),
    }
    write_metadata(output_dir, metadata)

    print(f"Best model saved to: {output_dir / 'best_model.pt'}")
    print(f"Training history saved to: {history_path}")


if __name__ == "__main__":
    main()

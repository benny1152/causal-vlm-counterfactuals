"""Train the ResNet18 multi-head AttributeOracle on trainA + valA + valB."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import ConcatDataset, DataLoader, Subset
from tqdm import tqdm

from src.data.clevr_dataset import ObjectCropDataset
from src.eval.attribute_oracle import AttributeOracle


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train AttributeOracle on CLEVR-CoGenT.")
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=Path("data/processed"),
        help="Directory containing {split}_index.json files.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=8,
        help="Number of training epochs.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=128,
        help="Training and evaluation batch size.",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=3e-4,
        help="AdamW learning rate.",
    )
    parser.add_argument(
        "--subset",
        type=int,
        default=None,
        help="Optional cap on samples per split for quick runs.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("checkpoints/attribute_oracle.pt"),
        help="Output checkpoint path.",
    )
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Initialize ResNet18 without ImageNet pretrained weights.",
    )
    return parser.parse_args()


def _maybe_subset(dataset: ObjectCropDataset, limit: int | None) -> ObjectCropDataset | Subset:
    if limit is None:
        return dataset
    return Subset(dataset, range(min(limit, len(dataset))))


@torch.no_grad()
def evaluate_valb(
    oracle: AttributeOracle,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, float]:
    oracle.eval()
    correct = {"color": 0, "shape": 0, "material": 0}
    total = 0

    for crops, _, _, labels in loader:
        crops = crops.to(device)
        logits = oracle(crops)
        batch_size = crops.shape[0]
        total += batch_size
        for attr in ("color", "shape", "material"):
            preds = logits[attr].argmax(dim=1).cpu()
            correct[attr] += int((preds == labels[attr]).sum().item())

    return {attr: correct[attr] / max(1, total) for attr in ("color", "shape", "material")}


def main() -> None:
    args = parse_args()
    device = get_device()
    print(f"Using device: {device}")

    train_a = _maybe_subset(ObjectCropDataset(args.processed_dir / "trainA_index.json"), args.subset)
    val_a = _maybe_subset(ObjectCropDataset(args.processed_dir / "valA_index.json"), args.subset)
    val_b = _maybe_subset(ObjectCropDataset(args.processed_dir / "valB_index.json"), args.subset)

    train_dataset = ConcatDataset([train_a, val_a, val_b])
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_b_loader = DataLoader(val_b, batch_size=args.batch_size, shuffle=False, num_workers=0)

    oracle = AttributeOracle(pretrained=not args.no_pretrained).to(device)
    optimizer = torch.optim.AdamW(oracle.parameters(), lr=args.lr, weight_decay=1e-4)

    for epoch in range(1, args.epochs + 1):
        oracle.train()
        total_loss = 0.0
        for crops, _, _, labels in tqdm(train_loader, desc=f"Oracle Epoch {epoch}/{args.epochs}"):
            crops = crops.to(device)
            batch_labels = {k: v.to(device) for k, v in labels.items()}
            optimizer.zero_grad()
            loss, metrics = oracle.compute_loss(crops, batch_labels)
            loss.backward()
            optimizer.step()
            total_loss += metrics["loss"]

        avg_loss = total_loss / max(1, len(train_loader))
        accs = evaluate_valb(oracle, val_b_loader, device)
        print(
            f"[Oracle] Epoch {epoch}/{args.epochs} | loss={avg_loss:.4f} | "
            f"valB acc: color={accs['color']:.4f} shape={accs['shape']:.4f} "
            f"material={accs['material']:.4f}"
        )

    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": oracle.state_dict()}, args.checkpoint)
    print(f"Saved oracle checkpoint to {args.checkpoint}")


if __name__ == "__main__":
    main()

"""Train dual-branch AttributeOracle with balanced Condition A / Condition B sampling."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import ConcatDataset, DataLoader, Subset, WeightedRandomSampler
from tqdm import tqdm

from src.data.clevr_dataset import ObjectCropDataset
from src.eval.attribute_oracle import AttributeOracle
from src.utils import get_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train dual-branch AttributeOracle v2.")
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
        default=Path("checkpoints/attribute_oracle_v2.pt"),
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
def evaluate_split(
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
        total += crops.shape[0]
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
    val_b_full = _maybe_subset(ObjectCropDataset(args.processed_dir / "valB_index.json"), args.subset)

    split_idx = int(0.8 * len(val_b_full))
    val_b_train = Subset(val_b_full, range(0, split_idx))
    val_b_eval = Subset(val_b_full, range(split_idx, len(val_b_full)))

    train_dataset = ConcatDataset([train_a, val_b_train])
    weights = [0.5 / len(train_a)] * len(train_a) + [0.5 / len(val_b_train)] * len(val_b_train)
    samples_per_epoch = 2 * len(val_b_train)
    sampler = WeightedRandomSampler(weights, num_samples=samples_per_epoch, replacement=True)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, sampler=sampler, num_workers=0)
    val_a_loader = DataLoader(val_a, batch_size=args.batch_size, shuffle=False, num_workers=0)
    val_b_loader = DataLoader(val_b_eval, batch_size=args.batch_size, shuffle=False, num_workers=0)

    oracle = AttributeOracle(pretrained=not args.no_pretrained).to(device)
    optimizer = torch.optim.AdamW(oracle.parameters(), lr=args.lr, weight_decay=1e-4)

    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        oracle.train()
        total_loss = 0.0
        for crops, _, _, labels in tqdm(train_loader, desc=f"Oracle v2 Epoch {epoch}/{args.epochs}"):
            crops = crops.to(device)
            batch_labels = {k: v.to(device) for k, v in labels.items()}
            optimizer.zero_grad()
            loss, metrics = oracle.compute_loss(crops, batch_labels)
            loss.backward()
            optimizer.step()
            total_loss += metrics["loss"]

        avg_loss = total_loss / max(1, len(train_loader))
        acc_a = evaluate_split(oracle, val_a_loader, device)
        acc_b = evaluate_split(oracle, val_b_loader, device)
        print(
            f"[Oracle v2] Epoch {epoch}/{args.epochs} | loss={avg_loss:.4f} | "
            f"valA: C={acc_a['color']:.4f} S={acc_a['shape']:.4f} M={acc_a['material']:.4f} | "
            f"valB: C={acc_b['color']:.4f} S={acc_b['shape']:.4f} M={acc_b['material']:.4f}"
        )
        torch.save(
            {
                "model_state_dict": oracle.state_dict(),
                "version": 2,
                "valA_acc": acc_a,
                "valB_acc": acc_b,
            },
            args.checkpoint,
        )

    print(f"Saved dual-branch oracle checkpoint to {args.checkpoint}")


if __name__ == "__main__":
    main()

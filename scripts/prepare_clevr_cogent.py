"""Download and preprocess CLEVR-CoGenT v1.0 into 224x224 images and compact scene indices."""

from __future__ import annotations

import argparse
import json
import urllib.request
import zipfile
from pathlib import Path

from PIL import Image
from tqdm import tqdm

CLEVR_COGENT_URL = "https://dl.fbaipublicfiles.com/clevr/CLEVR_CoGenT_v1.0.zip"
DEFAULT_SPLIT_LIMITS = {
    "trainA": 15000,
    "valA": 3000,
    "valB": 3000,
}

ORIG_WIDTH = 480.0
ORIG_HEIGHT = 320.0
TARGET_SIZE = 224
FOCAL_PX = 525.0
SIZE_RADIUS = {
    "large": 0.7,
    "small": 0.35,
}


def download_file(url: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = dst.with_suffix(".zip.part")
    with urllib.request.urlopen(url) as response:
        total = int(response.headers.get("Content-Length", 0))
        with open(tmp_dst, "wb") as f, tqdm(
            total=total,
            unit="B",
            unit_scale=True,
            desc=f"Downloading {dst.name}",
        ) as pbar:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)
                pbar.update(len(chunk))
    tmp_dst.rename(dst)


def extract_zip(zip_path: Path, extract_dir: Path) -> None:
    with zipfile.ZipFile(zip_path, "r") as zf:
        members = zf.infolist()
        for member in tqdm(members, desc="Extracting CLEVR-CoGenT"):
            zf.extract(member, extract_dir)


def compute_bbox_224(pixel_coords: list[float], size: str) -> list[int]:
    u, v, depth = pixel_coords
    world_radius = SIZE_RADIUS[size]
    r_orig = world_radius * (FOCAL_PX / max(float(depth), 1e-3)) * 1.15 + 2.0

    sx = TARGET_SIZE / ORIG_WIDTH
    sy = TARGET_SIZE / ORIG_HEIGHT
    cx = u * sx
    cy = v * sy
    rx = r_orig * sx
    ry = r_orig * sy

    x1 = max(0, min(TARGET_SIZE - 1, int(round(cx - rx))))
    y1 = max(0, min(TARGET_SIZE - 1, int(round(cy - ry))))
    x2 = max(x1 + 1, min(TARGET_SIZE, int(round(cx + rx))))
    y2 = max(y1 + 1, min(TARGET_SIZE, int(round(cy + ry))))
    return [x1, y1, x2, y2]


def preprocess_split(
    raw_root: Path,
    processed_root: Path,
    split: str,
    max_images: int,
) -> None:
    scenes_path = raw_root / "scenes" / f"CLEVR_{split}_scenes.json"
    with open(scenes_path, "r") as f:
        scenes = json.load(f)["scenes"][:max_images]

    src_img_dir = raw_root / "images" / split
    dst_img_dir = processed_root / "images" / split
    dst_img_dir.mkdir(parents=True, exist_ok=True)

    index_entries = []
    for scene in tqdm(scenes, desc=f"Processing {split}"):
        filename = scene["image_filename"]
        src_path = src_img_dir / filename
        dst_path = dst_img_dir / filename

        if not dst_path.exists():
            with Image.open(src_path) as img:
                resized = img.convert("RGB").resize(
                    (TARGET_SIZE, TARGET_SIZE),
                    Image.Resampling.BICUBIC,
                )
                resized.save(dst_path)

        objects = []
        for obj in scene["objects"]:
            objects.append(
                {
                    "bbox": compute_bbox_224(obj["pixel_coords"], obj["size"]),
                    "color": obj["color"],
                    "shape": obj["shape"],
                    "material": obj["material"],
                    "size": obj["size"],
                    "3d_coords": [round(float(c), 4) for c in obj["3d_coords"]],
                }
            )

        index_entries.append(
            {
                "image_path": f"images/{split}/{filename}",
                "image_index": scene["image_index"],
                "objects": objects,
            }
        )

    index_path = processed_root / f"{split}_index.json"
    with open(index_path, "w") as f:
        json.dump(index_entries, f, separators=(",", ":"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare CLEVR-CoGenT v1.0 dataset.")
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("data/raw"),
        help="Directory for raw CLEVR-CoGenT archive and extracted files.",
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=Path("data/processed"),
        help="Directory for resized 224x224 images and index JSONs.",
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=None,
        help="Max images per split (defaults: 15000 trainA, 3000 valA/valB).",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["trainA", "valA", "valB"],
        choices=["trainA", "valA", "valB"],
        help="Dataset splits to preprocess.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    zip_path = args.raw_dir / "CLEVR_CoGenT_v1.0.zip"
    extracted_root = args.raw_dir / "CLEVR_CoGenT_v1.0"

    if not zip_path.exists() and not extracted_root.exists():
        download_file(CLEVR_COGENT_URL, zip_path)

    if not (extracted_root / "scenes").exists():
        extract_zip(zip_path, args.raw_dir)

    args.processed_dir.mkdir(parents=True, exist_ok=True)
    for split in args.splits:
        limit = args.max_images if args.max_images is not None else DEFAULT_SPLIT_LIMITS[split]
        preprocess_split(extracted_root, args.processed_dir, split, limit)


if __name__ == "__main__":
    main()

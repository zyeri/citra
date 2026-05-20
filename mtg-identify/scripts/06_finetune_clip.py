"""
Optional: Fine-tune CLIP ViT-B/32 visual encoder for MTG card recognition.
Uses supervised contrastive loss (InfoNCE) with oracle_id as the positive pair label.
Requires: pip install -e ".[finetune]"
Recommended on GPU; CPU training is ~20h per epoch.

Usage:
    python scripts/06_finetune_clip.py [--epochs 3] [--batch-size 64] [--lr 1e-5]
"""
import argparse
import asyncio
import json
import random
import sys
from pathlib import Path

DATA_DIR = Path("data")
NORMAL_DIR = DATA_DIR / "images" / "normal"
DB_PATH = DATA_DIR / "mtg_cards.db"


async def load_card_groups() -> dict[str, list[str]]:
    """Returns dict of oracle_id -> [scryfall_id, ...] for cards with images."""
    import aiosqlite
    groups: dict[str, list[str]] = {}
    async with aiosqlite.connect(str(DB_PATH)) as db:
        async with db.execute(
            "SELECT oracle_id, scryfall_id FROM printings WHERE phash IS NOT NULL"
        ) as cur:
            async for row in cur:
                oid, sid = row
                img = NORMAL_DIR / f"{sid}.jpg"
                if img.exists():
                    groups.setdefault(oid, []).append(sid)
    # Keep only oracle IDs with at least 2 printings (needed for contrastive pairs)
    return {k: v for k, v in groups.items() if len(v) >= 2}


class MTGContrastiveDataset:
    def __init__(self, groups: dict[str, list[str]], transform):
        self.groups = groups
        self.oracle_ids = list(groups.keys())
        self.transform = transform

    def __len__(self):
        return len(self.oracle_ids) * 2  # 2 samples per oracle per "epoch step"

    def __getitem__(self, idx):
        import cv2
        oracle_id = self.oracle_ids[idx % len(self.oracle_ids)]
        sid = random.choice(self.groups[oracle_id])
        img = cv2.imread(str(NORMAL_DIR / f"{sid}.jpg"))
        if img is None:
            img = __import__("numpy").zeros((336, 469, 3), dtype="uint8")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        augmented = self.transform(image=img)["image"]
        label = self.oracle_ids.index(oracle_id)
        return augmented, label


def build_transform(train: bool):
    try:
        import albumentations as A
        from albumentations.pytorch import ToTensorV2
    except ImportError:
        print("Install finetune extras: pip install -e '.[finetune]'", file=sys.stderr)
        sys.exit(1)

    CLIP_MEAN = [0.48145466, 0.4578275, 0.40821073]
    CLIP_STD = [0.26862954, 0.26130258, 0.27577711]

    if train:
        return A.Compose([
            A.RandomResizedCrop(224, 224, scale=(0.8, 1.0)),
            A.Perspective(scale=(0.05, 0.15), p=0.5),
            A.Rotate(limit=15, p=0.5),
            A.OneOf([
                A.GaussianBlur(blur_limit=(3, 7)),
                A.MotionBlur(blur_limit=7),
            ], p=0.4),
            A.ImageCompression(quality_lower=40, quality_upper=85, p=0.5),
            A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15, hue=0.05, p=0.6),
            A.GaussNoise(var_limit=(500, 2000), p=0.3),
            A.Normalize(mean=CLIP_MEAN, std=CLIP_STD),
            ToTensorV2(),
        ])
    return A.Compose([
        A.Resize(224, 224),
        A.Normalize(mean=CLIP_MEAN, std=CLIP_STD),
        ToTensorV2(),
    ])


def supcon_loss(features, labels, temperature=0.07):
    """Supervised contrastive loss (Khosla et al. 2020)."""
    import torch
    import torch.nn.functional as F
    features = F.normalize(features, dim=1)
    sim = torch.matmul(features, features.T) / temperature
    N = features.shape[0]
    mask_same = (labels.unsqueeze(0) == labels.unsqueeze(1)).float()
    mask_self = torch.eye(N, device=features.device)
    mask_pos = mask_same - mask_self
    # Exclude self from denominator
    exp_sim = torch.exp(sim) * (1 - mask_self)
    log_prob = sim - torch.log(exp_sim.sum(dim=1, keepdim=True) + 1e-8)
    n_pos = mask_pos.sum(dim=1).clamp(min=1)
    loss = -(mask_pos * log_prob).sum(dim=1) / n_pos
    return loss.mean()


def main(epochs: int, batch_size: int, lr: float, no_quantize: bool):
    try:
        import torch
        from torch.utils.data import DataLoader
        from transformers import CLIPModel
    except ImportError:
        print("Install finetune extras: pip install -e '.[finetune]'", file=sys.stderr)
        sys.exit(1)

    print("Loading card groups from DB...")
    groups = asyncio.run(load_card_groups())
    print(f"Found {len(groups)} oracle IDs with ≥2 printings")

    print("Loading CLIP ViT-B/32...")
    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")

    # Freeze all but the last 2 transformer blocks + visual projection
    for name, param in model.vision_model.named_parameters():
        if not any(f"encoder.layers.{i}" in name for i in [10, 11]):
            param.requires_grad = False
    for param in model.visual_projection.parameters():
        param.requires_grad = True

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Trainable: {trainable:,} / {total:,} params ({100*trainable/total:.1f}%)")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on: {device}")
    model = model.to(device)

    dataset = MTGContrastiveDataset(groups, build_transform(train=True))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr, weight_decay=0.01
    )
    total_steps = epochs * len(loader)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)

    model.train()
    step = 0
    for epoch in range(epochs):
        epoch_loss = 0.0
        for imgs, labels in loader:
            imgs = imgs.to(device)
            labels = labels.to(device)
            outputs = model.vision_model(pixel_values=imgs)
            embs = model.visual_projection(outputs.pooler_output)
            loss = supcon_loss(embs, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            epoch_loss += loss.item()
            step += 1
            if step % 100 == 0:
                print(f"  Epoch {epoch+1}/{epochs}, step {step}, loss={loss.item():.4f}")
        print(f"Epoch {epoch+1} avg loss: {epoch_loss/len(loader):.4f}")

    # Export fine-tuned model to ONNX
    print("Exporting fine-tuned model to ONNX...")
    model.eval()
    import sys as _sys
    _sys.path.insert(0, str(Path(__file__).parent))
    from importlib import import_module
    script_05 = import_module("05_export_clip_onnx".replace("-", "_"))

    ft_path = DATA_DIR / "models" / "clip_vit_b32_visual_ft.onnx"
    dummy = torch.zeros(1, 3, 224, 224, device=device)

    class VisionWithProj(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m
        def forward(self, pixel_values):
            out = self.m.vision_model(pixel_values=pixel_values)
            return self.m.visual_projection(out.pooler_output)

    wrapped = VisionWithProj(model).cpu().eval()
    dummy_cpu = dummy.cpu()
    torch.onnx.export(
        wrapped, (dummy_cpu,), str(ft_path),
        input_names=["pixel_values"], output_names=["pooler_output"],
        dynamic_axes={"pixel_values": {0: "batch_size"}, "pooler_output": {0: "batch_size"}},
        opset_version=17,
    )
    print(f"Saved fine-tuned ONNX model to {ft_path}")
    print("Re-run scripts/04_build_faiss_index.py with the new model to rebuild the index.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--no-quantize", action="store_true")
    args = parser.parse_args()
    main(args.epochs, args.batch_size, args.lr, args.no_quantize)

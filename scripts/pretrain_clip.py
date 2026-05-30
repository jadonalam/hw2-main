"""§3 — CLIP-style pretraining on EuroSAT.

Usage:
    uv run python scripts/pretrain_clip.py --config configs/clip_eurosat.yaml
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import torch
import torch.nn as nn
import yaml

from basics.vit import ViT
from basics.text_encoder import FrozenTextEncoder
from vlm.clip import ProjectionHeads, init_logit_scale, clip_loss
from vlm.data import build_eurosat_loaders, EUROSAT_CLASSES
from vlm.eval import zeroshot_classification_accuracy


def save_metrics_and_plots(metrics: list[dict[str, float]], output_dir: Path) -> None:
    metrics_path = output_dir / "metrics.csv"
    with open(metrics_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "val_acc"])
        writer.writeheader()
        writer.writerows(metrics)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = [row["epoch"] for row in metrics]
    train_loss = [row["train_loss"] for row in metrics]
    val_acc = [row["val_acc"] for row in metrics]

    plt.figure(figsize=(7, 4))
    plt.plot(epochs, train_loss, marker="o")
    plt.xlabel("Epoch")
    plt.ylabel("Training loss")
    plt.title("CLIP Pretraining Loss on EuroSAT")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "train_loss_curve.png", dpi=200)
    plt.close()

    plt.figure(figsize=(7, 4))
    plt.plot(epochs, val_acc, marker="o")
    plt.xlabel("Epoch")
    plt.ylabel("Zero-shot validation accuracy")
    plt.title("CLIP Zero-shot Validation Accuracy on EuroSAT")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "val_accuracy_curve.png", dpi=200)
    plt.close()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, default=Path("runs/clip_eurosat"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--wandb", action="store_true", help="Log to W&B")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)

    # 1. Build train, val, test loaders
    train_loader, val_loader, test_loader = build_eurosat_loaders(
        img_size=cfg["vit"]["img_size"],
        batch_size=cfg["train"]["batch_size"],
        num_workers=cfg["train"]["num_workers"],
    )

    # 2. Build ViT image encoder
    vit = ViT(
        img_size=cfg["vit"]["img_size"],
        patch_size=cfg["vit"]["patch_size"],
        d_model=cfg["vit"]["d_model"],
        num_heads=cfg["vit"]["num_heads"],
        num_blocks=cfg["vit"]["num_blocks"],
        dropout=cfg["vit"]["dropout"],
    ).to(device)

    # 3. Build frozen text encoder
    text_encoder = FrozenTextEncoder().to(device)
    text_encoder.eval()

    for p in text_encoder.parameters():
        p.requires_grad = False

    # 4. Build projection heads and logit scale
    projection_heads = ProjectionHeads(
        d_image=cfg["vit"]["d_model"],
        d_text=text_encoder.embedding_dim,
        d_proj=cfg["projection"]["d_proj"],
    ).to(device)

    logit_scale = nn.Parameter(init_logit_scale().detach().to(device))

    # 5. Build optimizer
    optimizer = torch.optim.AdamW(
        list(vit.parameters()) + list(projection_heads.parameters()) + [logit_scale],
        lr=cfg["optim"]["lr"],
        weight_decay=cfg["optim"]["weight_decay"],
        betas=tuple(cfg["optim"]["betas"]),
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=cfg["train"]["num_epochs"],
    )

    best_val_acc = 0.0
    class_prompts = [f"a satellite image of {name}" for name in EUROSAT_CLASSES]
    class_indices = list(range(len(class_prompts)))
    metrics: list[dict[str, float]] = []

    # 6. Training loop
    for epoch in range(cfg["train"]["num_epochs"]):
        vit.train()
        projection_heads.train()
        text_encoder.eval()

        total_loss = 0.0
        total_examples = 0

        for batch in train_loader:
            # Depending on your dataset, batch may be:
            # (images, captions) or (images, captions, labels)
            if len(batch) == 3:
                images, captions, labels = batch
            else:
                images, captions = batch

            images = images.to(device)

            optimizer.zero_grad(set_to_none=True)

            # ViT already returns CLS embedding: (B, d_model)
            image_embeds = vit(images)

            # Text encoder expects captions as text, not tensor on GPU
            with torch.no_grad():
                text_embeds = text_encoder(captions).to(device).clone()
            
            # Project both into shared CLIP space and L2 normalize
            image_proj, text_proj = projection_heads(image_embeds, text_embeds)

            # Symmetric InfoNCE loss
            loss = clip_loss(image_proj, text_proj, logit_scale)

            loss.backward()
            optimizer.step()

            # Clamp logit_scale after optimizer step
            with torch.no_grad():
                logit_scale.clamp_(max=math.log(100.0))

            batch_size = images.size(0)
            total_loss += loss.item() * batch_size
            total_examples += batch_size

        avg_loss = total_loss / total_examples

        val_acc = zeroshot_classification_accuracy(
            vit,
            projection_heads,
            text_encoder,
            val_loader,
            class_prompts,
            class_indices,
            device,
        )

        # 8. Save best checkpoint
        if val_acc > best_val_acc:
            best_val_acc = val_acc

            torch.save(
                {
                    "vit_state_dict": vit.state_dict(),
                    "projection_heads_state_dict": projection_heads.state_dict(),
                    "logit_scale": logit_scale.detach().cpu(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "epoch": epoch,
                    "val_acc": val_acc,
                    "config": cfg,
                },
                args.output_dir / "best.pt",
            )

        print(
            f"Epoch {epoch + 1}/{cfg['train']['num_epochs']} "
            f"| Loss: {avg_loss:.4f} "
            f"| Val Acc: {val_acc:.4f} "
            f"| Best Val Acc: {best_val_acc:.4f}"
        )

        metrics.append(
            {
                "epoch": epoch + 1,
                "train_loss": avg_loss,
                "val_acc": val_acc,
            }
        )
        save_metrics_and_plots(metrics, args.output_dir)
        scheduler.step()

    print(f"Saved CLIP metrics to {args.output_dir / 'metrics.csv'}")
    print(f"Saved CLIP loss plot to {args.output_dir / 'train_loss_curve.png'}")
    print(f"Saved CLIP accuracy plot to {args.output_dir / 'val_accuracy_curve.png'}")


if __name__ == "__main__":
    main()

"""§4 — Compare full FT, LoRA, and linear probe on RESISC45.

Usage:
    uv run python scripts/finetune_resisc.py --config configs/lora_resisc.yaml \\
        --method lora --rank 8 --pretrained runs/clip_eurosat/best.pt
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
import yaml

from basics.lora import apply_lora_to_attention
from basics.vit import ViT
from vlm.data import build_resisc45_loaders


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--method", choices=["linear_probe", "lora", "full_ft"], required=True)
    p.add_argument("--rank", type=int, default=8, help="LoRA rank (only for --method lora)")
    p.add_argument("--alpha", type=float, default=16.0, help="LoRA alpha (only for --method lora)")
    p.add_argument("--pretrained", type=Path, required=True,
                   help="Path to CLIP-pretrained ViT checkpoint from §3")
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


class RESISCClassifier(nn.Module):
    def __init__(self, vit: ViT, num_classes: int) -> None:
        super().__init__()
        self.vit = vit
        self.head = nn.Linear(vit.d_model, num_classes)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.head(self.vit(images))


def load_pretrained_vit(checkpoint_path: Path, device: torch.device) -> tuple[ViT, dict]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    vit_config = checkpoint.get("config", {}).get("vit")
    if vit_config is None:
        vit_config = checkpoint.get("vit_config")
    if vit_config is None:
        raise ValueError("Pretrained checkpoint does not contain a ViT config")

    vit = ViT(**vit_config)
    state_dict = checkpoint.get("vit_state_dict", checkpoint.get("state_dict"))
    if state_dict is None:
        raise ValueError("Pretrained checkpoint does not contain ViT weights")
    vit.load_state_dict(state_dict)
    return vit.to(device), vit_config


@torch.no_grad()
def evaluate(model: nn.Module, loader, device: torch.device) -> float:
    was_training = model.training
    model.eval()
    correct = 0
    total = 0
    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        preds = model(images).argmax(dim=-1)
        correct += (preds == labels).sum().item()
        total += labels.numel()
    model.train(was_training)
    return correct / max(total, 1)


def count_trainable_params(model: nn.Module) -> int:
    return sum(param.numel() for param in model.parameters() if param.requires_grad)


def save_metrics_and_plots(history: list[dict[str, float]], output_dir: Path) -> None:
    metrics_path = output_dir / "metrics.csv"
    with open(metrics_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["epoch", "train_loss", "test_accuracy"],
        )
        writer.writeheader()
        writer.writerows(history)

    if not history:
        return

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = [row["epoch"] for row in history]

    plt.figure(figsize=(7, 4))
    plt.plot(epochs, [row["train_loss"] for row in history], marker="o")
    plt.xlabel("Epoch")
    plt.ylabel("Training loss")
    plt.title("RESISC45 Fine-tuning Loss")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "train_loss_curve.png", dpi=200)
    plt.close()

    plt.figure(figsize=(7, 4))
    plt.plot(epochs, [row["test_accuracy"] for row in history], marker="o")
    plt.xlabel("Epoch")
    plt.ylabel("Test accuracy")
    plt.title("RESISC45 Test Accuracy")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "test_accuracy_curve.png", dpi=200)
    plt.close()


def main() -> None:
    args = parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    if args.output_dir is None:
        args.output_dir = Path("runs") / f"resisc_{args.method}_rank{args.rank}"
    args.output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)
    vit, vit_config = load_pretrained_vit(args.pretrained, device)
    train_loader, test_loader = build_resisc45_loaders(
        img_size=vit_config["img_size"],
        batch_size=cfg["train"]["batch_size"],
        num_workers=cfg["train"]["num_workers"],
    )
    if args.method == "linear_probe":
        for param in vit.parameters():
            param.requires_grad_(False)
    elif args.method == "lora":
        vit = apply_lora_to_attention(vit, rank=args.rank, alpha=args.alpha)
    elif args.method == "full_ft":
        for param in vit.parameters():
            param.requires_grad_(True)
    else:
        raise ValueError(f"Unsupported method: {args.method}")

    model = RESISCClassifier(vit, cfg["num_classes"]).to(device)
    trainable_params = count_trainable_params(model)
    method_cfg = cfg.get("methods", {}).get(args.method, {})
    lr = method_cfg.get("lr", cfg["optim"]["lr"])
    optimizer = torch.optim.AdamW(
        [param for param in model.parameters() if param.requires_grad],
        lr=lr,
        weight_decay=cfg["optim"]["weight_decay"],
        betas=tuple(cfg["optim"]["betas"]),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=cfg["train"]["num_epochs"],
    )
    criterion = nn.CrossEntropyLoss()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    start_time = time.perf_counter()
    best_acc = 0.0
    history: list[dict[str, float]] = []

    for epoch in range(cfg["train"]["num_epochs"]):
        model.train()
        total_loss = 0.0
        total_examples = 0

        for step, (images, labels) in enumerate(train_loader, start=1):
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            batch_size = images.size(0)
            total_loss += loss.item() * batch_size
            total_examples += batch_size

            if step % cfg["train"].get("log_every", 25) == 0:
                print(
                    f"epoch {epoch + 1} step {step} "
                    f"loss {total_loss / max(total_examples, 1):.4f}"
                )

        scheduler.step()
        test_acc = evaluate(model, test_loader, device)
        avg_loss = total_loss / max(total_examples, 1)
        is_best = test_acc >= best_acc
        best_acc = max(best_acc, test_acc)
        history.append(
            {
                "epoch": epoch + 1,
                "train_loss": avg_loss,
                "test_accuracy": test_acc,
            }
        )

        if is_best:
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "vit_config": vit_config,
                    "method": args.method,
                    "rank": args.rank,
                    "alpha": args.alpha,
                    "num_classes": cfg["num_classes"],
                    "epoch": epoch,
                    "test_accuracy": test_acc,
                    "config": cfg,
                },
                args.output_dir / "best.pt",
            )

        print(
            f"epoch {epoch + 1}/{cfg['train']['num_epochs']} "
            f"loss {avg_loss:.4f} test_acc {test_acc:.4f} best {best_acc:.4f}"
        )
        save_metrics_and_plots(history, args.output_dir)

    peak_memory = (
        torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
    )
    metrics = {
        "method": args.method,
        "rank": args.rank if args.method == "lora" else None,
        "alpha": args.alpha if args.method == "lora" else None,
        "best_test_accuracy": best_acc,
        "final_test_accuracy": history[-1]["test_accuracy"] if history else 0.0,
        "trainable_params": trainable_params,
        "peak_memory_bytes": peak_memory,
        "wall_clock_seconds": time.perf_counter() - start_time,
        "history": history,
    }
    with open(args.output_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    save_metrics_and_plots(history, args.output_dir)
    print(f"Saved RESISC metrics to {args.output_dir / 'metrics.json'}")
    print(f"Saved RESISC CSV to {args.output_dir / 'metrics.csv'}")
    print(f"Saved RESISC loss plot to {args.output_dir / 'train_loss_curve.png'}")
    print(f"Saved RESISC accuracy plot to {args.output_dir / 'test_accuracy_curve.png'}")


if __name__ == "__main__":
    main()

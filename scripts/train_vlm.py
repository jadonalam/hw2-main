"""§5 - VLM training on CLEVR.

Usage:
    uv run python scripts/train_vlm.py --config configs/vlm_clevr.yaml \\
        --pretrained-vit runs/clip_eurosat/best.pt \\
        --injection all_patches --mask-mode image_bidir \\
        --freeze-config A
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.nn as nn
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

from basics.lora import LoRALinear
from basics.vit import ViT
from vlm.data import build_clevr_loaders
from vlm.eval import batch_clevr_accuracy
from vlm.model import VisionLanguageModel
from vlm.projector import VisionLanguageProjector

IMAGE_TOKEN = "<image>"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    p.add_argument(
        "--pretrained-vit",
        type=Path,
        required=True,
        help="Path to CLIP-pretrained ViT checkpoint from §3",
    )
    p.add_argument(
        "--injection",
        choices=["cls", "all_patches", "interleaved"],
        default="all_patches",
    )
    p.add_argument(
        "--mask-mode",
        choices=["causal", "image_bidir"],
        default="causal",
    )
    p.add_argument(
        "--freeze-config",
        choices=["A", "B", "C", "D"],
        default="A",
        help="Per writeup §5.6: A=projector only, B=+decoder LoRA, "
        "C=+full decoder, D=all three.",
    )
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--decoder-lora-rank", type=int, default=8)
    p.add_argument("--decoder-lora-alpha", type=float, default=16.0)
    return p.parse_args()


def parse_torch_dtype(name: str | None, device: torch.device) -> torch.dtype:
    if device.type != "cuda" or name is None:
        return torch.float32
    return getattr(torch, name)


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


def load_decoder_and_tokenizer(cfg: dict, device: torch.device):
    decoder_cfg = cfg["decoder"]
    model_name = decoder_cfg["model_name"]
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_kwargs = {"torch_dtype": parse_torch_dtype(decoder_cfg.get("torch_dtype"), device)}
    attn_impl = decoder_cfg.get("attn_implementation")
    if device.type == "cuda" and attn_impl:
        model_kwargs["attn_implementation"] = attn_impl

    try:
        decoder = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)
    except (ImportError, ValueError) as exc:
        if model_kwargs.get("attn_implementation") != "flash_attention_2":
            raise
        print(f"FlashAttention-2 unavailable ({exc}); falling back to default attention.")
        model_kwargs.pop("attn_implementation", None)
        decoder = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)

    decoder.config.use_cache = False
    return decoder.to(device), tokenizer, model_kwargs["torch_dtype"]


def decoder_hidden_size(decoder: nn.Module) -> int:
    embeddings = decoder.get_input_embeddings()
    if hasattr(embeddings, "embedding_dim"):
        return int(embeddings.embedding_dim)
    return int(embeddings.weight.shape[1])


def set_trainable(module: nn.Module, trainable: bool) -> None:
    for param in module.parameters():
        param.requires_grad_(trainable)


def apply_lora_to_decoder(
    decoder: nn.Module,
    rank: int,
    alpha: float,
    target_names: tuple[str, ...] = ("q_proj", "v_proj"),
) -> nn.Module:
    set_trainable(decoder, False)
    for parent in decoder.modules():
        for child_name, child in list(parent.named_children()):
            if child_name in target_names and isinstance(child, nn.Linear):
                setattr(parent, child_name, LoRALinear(child, rank=rank, alpha=alpha))
    return decoder


def apply_freeze_config(
    freeze_config: str,
    vit: nn.Module,
    projector: nn.Module,
    decoder: nn.Module,
    decoder_lora_rank: int,
    decoder_lora_alpha: float,
) -> None:
    if freeze_config == "A":
        set_trainable(vit, False)
        set_trainable(projector, True)
        set_trainable(decoder, False)
    elif freeze_config == "B":
        set_trainable(vit, False)
        set_trainable(projector, True)
        apply_lora_to_decoder(decoder, decoder_lora_rank, decoder_lora_alpha)
    elif freeze_config == "C":
        set_trainable(vit, False)
        set_trainable(projector, True)
        set_trainable(decoder, True)
    elif freeze_config == "D":
        set_trainable(vit, True)
        set_trainable(projector, True)
        set_trainable(decoder, True)
    else:
        raise ValueError(f"Unsupported freeze config: {freeze_config}")


def format_prompt(question: str, injection: str) -> str:
    prefix = f"{IMAGE_TOKEN}\n" if injection == "interleaved" else ""
    return f"{prefix}Question: {question}\nAnswer:"


def build_tokenized_qa_batch(
    tokenizer,
    questions: list[str],
    answers: list[str],
    injection: str,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    prompts = [format_prompt(question, injection) for question in questions]
    eos = tokenizer.eos_token or ""
    texts = [f"{prompt} {answer}{eos}" for prompt, answer in zip(prompts, answers)]
    encoded = tokenizer(texts, padding=True, return_tensors="pt")
    labels = encoded["input_ids"].clone()

    for row, prompt in enumerate(prompts):
        prompt_len = len(tokenizer(prompt, add_special_tokens=True)["input_ids"])
        labels[row, :prompt_len] = -100
    labels[encoded["attention_mask"] == 0] = -100

    return (
        encoded["input_ids"].to(device),
        encoded["attention_mask"].to(device),
        labels.to(device),
    )


def grad_norm(parameters: list[nn.Parameter]) -> float:
    total = 0.0
    for param in parameters:
        if param.grad is None:
            continue
        norm = param.grad.detach().float().norm(2).item()
        total += norm * norm
    return math.sqrt(total)


def save_training_artifacts(
    history: list[dict[str, float]],
    output_dir: Path,
    best_val_acc: float,
    wall_clock_seconds: float,
) -> None:
    with open(output_dir / "metrics.json", "w") as f:
        json.dump(
            {
                "best_val_accuracy": best_val_acc,
                "wall_clock_seconds": wall_clock_seconds,
                "history": history,
            },
            f,
            indent=2,
        )

    if not history:
        return

    fieldnames = sorted({key for row in history for key in row})
    with open(output_dir / "metrics.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(history)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def plot_metric(key: str, ylabel: str, title: str, filename: str) -> None:
        rows = [row for row in history if key in row]
        if not rows:
            return
        plt.figure(figsize=(7, 4))
        plt.plot([row["step"] for row in rows], [row[key] for row in rows], marker="o")
        plt.xlabel("Step")
        plt.ylabel(ylabel)
        plt.title(title)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(output_dir / filename, dpi=200)
        plt.close()

    plot_metric("train_loss", "Training loss", "VLM Training Loss", "train_loss_curve.png")
    plot_metric("grad_norm", "Gradient norm", "VLM Gradient Norm", "grad_norm_curve.png")
    plot_metric(
        "peak_memory_bytes",
        "Peak memory bytes",
        "VLM Peak Memory",
        "peak_memory_curve.png",
    )
    plot_metric(
        "val_overall",
        "Validation accuracy",
        "CLEVR Validation Accuracy",
        "val_accuracy_curve.png",
    )


@torch.no_grad()
def evaluate_vlm(
    model: VisionLanguageModel,
    val_loader,
    device: torch.device,
    injection: str,
    max_examples: int,
    max_new_tokens: int,
    gen_kwargs: dict,
) -> dict[str, float]:
    was_training = model.training
    model.eval()
    predictions: list[str] = []
    golds: list[str] = []
    q_types: list[str] = []

    for batch in val_loader:
        remaining = max_examples - len(golds)
        if remaining <= 0:
            break

        images = batch["image"][:remaining].to(device)
        questions = batch["question"][:remaining]
        answers = batch["answer"][:remaining]
        batch_q_types = batch["q_type"][:remaining]
        prompts = [format_prompt(question, injection) for question in questions]
        preds = model.generate(
            images,
            prompts,
            injection=injection,  # type: ignore[arg-type]
            max_new_tokens=max_new_tokens,
            **gen_kwargs,
        )
        predictions.extend(preds)
        golds.extend(answers)
        q_types.extend(batch_q_types)

    model.train(was_training)
    return batch_clevr_accuracy(predictions, golds, q_types)


def main() -> None:
    args = parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    if args.output_dir is None:
        args.output_dir = (
            Path("runs") / f"vlm_{args.injection}_{args.mask_mode}_{args.freeze_config}"
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)
    vit, vit_config = load_pretrained_vit(args.pretrained_vit, device)
    train_loader, val_loader = build_clevr_loaders(
        img_size=vit_config["img_size"],
        batch_size=cfg["train"]["batch_size"],
        num_workers=cfg["train"]["num_workers"],
    )
    decoder, tokenizer, train_dtype = load_decoder_and_tokenizer(cfg, device)

    image_token_id = None
    if args.injection == "interleaved":
        tokenizer.add_special_tokens({"additional_special_tokens": [IMAGE_TOKEN]})
        image_token_id = tokenizer.convert_tokens_to_ids(IMAGE_TOKEN)
        decoder.resize_token_embeddings(len(tokenizer))

    projector = VisionLanguageProjector(
        d_image=vit_config["d_model"],
        d_decoder=decoder_hidden_size(decoder),
        expansion=cfg["projector"].get("expansion", 4),
    ).to(device)

    apply_freeze_config(
        args.freeze_config,
        vit,
        projector,
        decoder,
        decoder_lora_rank=args.decoder_lora_rank,
        decoder_lora_alpha=args.decoder_lora_alpha,
    )

    model = VisionLanguageModel(
        vit=vit,
        projector=projector,
        decoder=decoder,
        tokenizer=tokenizer,
        image_token_id=image_token_id,
    ).to(device)

    trainable_params = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=cfg["optim"]["lr"],
        weight_decay=cfg["optim"]["weight_decay"],
        betas=tuple(cfg["optim"]["betas"]),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=cfg["train"]["num_steps"],
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    generation_cfg = dict(cfg.get("generation", {}))
    max_new_tokens = generation_cfg.pop("max_new_tokens", 32)
    generation_cfg.setdefault("mask_mode", args.mask_mode)
    accum_steps = cfg["train"].get("gradient_accumulation_steps", 1)
    best_val_acc = 0.0
    history: list[dict[str, float]] = []
    optimizer.zero_grad(set_to_none=True)
    start_time = time.perf_counter()
    global_step = 0
    micro_step = 0
    running_loss = 0.0
    log_every = cfg["train"].get("log_every", 25)

    while global_step < cfg["train"]["num_steps"]:
        for batch in train_loader:
            model.train()
            input_ids, attention_mask, labels = build_tokenized_qa_batch(
                tokenizer,
                batch["question"],
                batch["answer"],
                args.injection,
                device,
            )
            images = batch["image"].to(device)

            autocast_ctx = (
                torch.autocast(device_type="cuda", dtype=train_dtype)
                if device.type == "cuda"
                else nullcontext()
            )
            with autocast_ctx:
                outputs = model(
                    images=images,
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                    injection=args.injection,
                    mask_mode=args.mask_mode,
                )
                loss = outputs["loss"]
                (loss / accum_steps).backward()

            running_loss += loss.item()
            micro_step += 1

            if micro_step % accum_steps != 0:
                continue

            current_grad_norm = grad_norm(trainable_params)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1

            if global_step % log_every == 0:
                avg_loss = running_loss / max(log_every * accum_steps, 1)
                peak_memory = (
                    torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
                )
                print(
                    f"step {global_step} loss {avg_loss:.4f} "
                    f"grad_norm {current_grad_norm:.3f} peak_mem {peak_memory}"
                )
                history.append(
                    {
                        "step": global_step,
                        "train_loss": avg_loss,
                        "grad_norm": current_grad_norm,
                        "peak_memory_bytes": float(peak_memory),
                    }
                )
                running_loss = 0.0

            if global_step % cfg["train"].get("eval_every_steps", 200) == 0:
                metrics = evaluate_vlm(
                    model,
                    val_loader,
                    device,
                    args.injection,
                    max_examples=cfg["train"].get("eval_max_examples", 500),
                    max_new_tokens=max_new_tokens,
                    gen_kwargs=generation_cfg,
                )
                val_acc = metrics["overall"]
                print(f"step {global_step} val_accuracy {val_acc:.4f} metrics {metrics}")
                if history:
                    history[-1].update({f"val_{key}": value for key, value in metrics.items()})

                if val_acc >= best_val_acc:
                    best_val_acc = val_acc
                    torch.save(
                        {
                            "model_state_dict": model.state_dict(),
                            "optimizer_state_dict": optimizer.state_dict(),
                            "config": cfg,
                            "vit_config": vit_config,
                            "injection": args.injection,
                            "mask_mode": args.mask_mode,
                            "freeze_config": args.freeze_config,
                            "decoder_lora_rank": args.decoder_lora_rank,
                            "decoder_lora_alpha": args.decoder_lora_alpha,
                            "image_token": IMAGE_TOKEN if args.injection == "interleaved" else None,
                            "image_token_id": image_token_id,
                            "step": global_step,
                            "val_metrics": metrics,
                        },
                        args.output_dir / "best.pt",
                    )

                save_training_artifacts(
                    history,
                    args.output_dir,
                    best_val_acc,
                    time.perf_counter() - start_time,
                )

            if global_step >= cfg["train"]["num_steps"]:
                break

    final_checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "config": cfg,
        "vit_config": vit_config,
        "injection": args.injection,
        "mask_mode": args.mask_mode,
        "freeze_config": args.freeze_config,
        "decoder_lora_rank": args.decoder_lora_rank,
        "decoder_lora_alpha": args.decoder_lora_alpha,
        "image_token": IMAGE_TOKEN if args.injection == "interleaved" else None,
        "image_token_id": image_token_id,
        "step": global_step,
        "val_metrics": {"overall": best_val_acc},
    }
    torch.save(final_checkpoint, args.output_dir / "last.pt")
    if not (args.output_dir / "best.pt").exists():
        torch.save(final_checkpoint, args.output_dir / "best.pt")

    save_training_artifacts(
        history,
        args.output_dir,
        best_val_acc,
        time.perf_counter() - start_time,
    )
    print(f"Saved VLM metrics to {args.output_dir / 'metrics.json'}")
    print(f"Saved VLM CSV to {args.output_dir / 'metrics.csv'}")
    print(f"Saved VLM loss plot to {args.output_dir / 'train_loss_curve.png'}")
    print(f"Saved VLM validation plot to {args.output_dir / 'val_accuracy_curve.png'}")
    print(f"Saved VLM gradient norm plot to {args.output_dir / 'grad_norm_curve.png'}")
    print(f"Saved VLM peak memory plot to {args.output_dir / 'peak_memory_curve.png'}")


if __name__ == "__main__":
    main()

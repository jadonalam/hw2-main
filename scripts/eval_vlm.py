"""§5 - Qualitative evaluation of a trained VLM.

Usage:
    uv run python scripts/eval_vlm.py \\
        --checkpoint runs/vlm_all_patches_image_bidir_A/best.pt \\
        --num-examples 10 --save-images
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from basics.vit import ViT
from scripts.train_vlm import (
    IMAGE_TOKEN,
    apply_lora_to_decoder,
    decoder_hidden_size,
    format_prompt,
    load_decoder_and_tokenizer,
)
from vlm.data import CLEVRMiniDataset
from vlm.eval import batch_clevr_accuracy, clevr_exact_match
from vlm.model import VisionLanguageModel
from vlm.projector import VisionLanguageProjector


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument(
        "--num-examples",
        type=int,
        default=10,
        help="Number of examples to dump for qualitative inspection",
    )
    p.add_argument(
        "--max-eval",
        type=int,
        default=500,
        help="Number of examples to use for accuracy computation",
    )
    p.add_argument(
        "--save-images",
        action="store_true",
        help="Save the example images alongside the JSON output",
    )
    p.add_argument("--output-dir", type=Path, default=Path("runs/vlm_qualitative"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


class CLEVRMiniEvalDataset(CLEVRMiniDataset):
    def __getitem__(self, idx: int) -> dict:
        item = super().__getitem__(idx)
        item["image_file"] = self.examples[idx]["image_file"]
        return item


def collate_eval_batch(batch: list[dict]) -> dict:
    return {
        "image": torch.stack([item["image"] for item in batch]),
        "question": [item["question"] for item in batch],
        "answer": [item["answer"] for item in batch],
        "q_type": [item["q_type"] for item in batch],
        "image_file": [item["image_file"] for item in batch],
    }


def load_vlm_from_checkpoint(
    checkpoint_path: Path,
    device: torch.device,
) -> tuple[VisionLanguageModel, dict, dict, str, str]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    cfg = checkpoint["config"]
    vit_config = checkpoint["vit_config"]
    injection = checkpoint.get("injection", "all_patches")
    mask_mode = checkpoint.get("mask_mode", "causal")

    vit = ViT(**vit_config).to(device)
    decoder, tokenizer, _ = load_decoder_and_tokenizer(cfg, device)

    image_token_id = None
    if checkpoint.get("image_token") is not None or injection == "interleaved":
        tokenizer.add_special_tokens({"additional_special_tokens": [IMAGE_TOKEN]})
        image_token_id = tokenizer.convert_tokens_to_ids(IMAGE_TOKEN)
        decoder.resize_token_embeddings(len(tokenizer))

    if checkpoint.get("freeze_config") == "B":
        apply_lora_to_decoder(
            decoder,
            rank=checkpoint.get("decoder_lora_rank", 8),
            alpha=checkpoint.get("decoder_lora_alpha", 16.0),
        )

    projector = VisionLanguageProjector(
        d_image=vit_config["d_model"],
        d_decoder=decoder_hidden_size(decoder),
        expansion=cfg["projector"].get("expansion", 4),
    ).to(device)

    model = VisionLanguageModel(
        vit=vit,
        projector=projector,
        decoder=decoder,
        tokenizer=tokenizer,
        image_token_id=image_token_id,
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, cfg, vit_config, injection, mask_mode


@torch.no_grad()
def run_eval(
    model: VisionLanguageModel,
    loader: DataLoader,
    device: torch.device,
    injection: str,
    max_eval: int,
    max_new_tokens: int,
    gen_kwargs: dict,
) -> tuple[dict[str, float], list[dict]]:
    rows: list[dict] = []
    predictions: list[str] = []
    golds: list[str] = []
    q_types: list[str] = []

    for batch in loader:
        remaining = max_eval - len(golds)
        if remaining <= 0:
            break

        batch_size = min(remaining, len(batch["answer"]))
        images = batch["image"][:batch_size].to(device)
        questions = batch["question"][:batch_size]
        answers = batch["answer"][:batch_size]
        batch_q_types = batch["q_type"][:batch_size]
        image_files = batch["image_file"][:batch_size]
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
        for image_file, question, answer, prediction, q_type in zip(
            image_files,
            questions,
            answers,
            preds,
            batch_q_types,
        ):
            rows.append(
                {
                    "image_file": image_file,
                    "question": question,
                    "gold": answer,
                    "prediction": prediction,
                    "q_type": q_type,
                }
            )

    metrics = batch_clevr_accuracy(predictions, golds, q_types)
    for row in rows:
        row["correct"] = clevr_exact_match(row["prediction"], row["gold"])
    return metrics, rows


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    model, cfg, vit_config, injection, mask_mode = load_vlm_from_checkpoint(
        args.checkpoint,
        device,
    )
    dataset = CLEVRMiniEvalDataset(args.split, img_size=vit_config["img_size"])
    loader = DataLoader(
        dataset,
        batch_size=cfg["train"].get("batch_size", 32),
        shuffle=False,
        num_workers=0,
        collate_fn=collate_eval_batch,
    )

    generation_cfg = dict(cfg.get("generation", {}))
    max_new_tokens = generation_cfg.pop("max_new_tokens", 32)
    generation_cfg.setdefault("mask_mode", mask_mode)
    metrics, rows = run_eval(
        model,
        loader,
        device,
        injection,
        max_eval=args.max_eval,
        max_new_tokens=max_new_tokens,
        gen_kwargs=generation_cfg,
    )

    with open(args.output_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    examples = rows[: args.num_examples]
    if args.save_images:
        image_dir = args.output_dir / "images"
        image_dir.mkdir(parents=True, exist_ok=True)
        for row in examples:
            src = dataset.root / "images" / row["image_file"]
            dst = image_dir / row["image_file"]
            shutil.copyfile(src, dst)
            row["saved_image"] = str(dst)

    with open(args.output_dir / "examples.jsonl", "w") as f:
        for row in examples:
            f.write(json.dumps(row) + "\n")

    print("CLEVR accuracy")
    for key, value in sorted(metrics.items()):
        print(f"{key}: {value:.4f}")


if __name__ == "__main__":
    main()

"""Vision-Language Model — §5.

You implement: VisionLanguageModel.

Three injection strategies to support:
  - "cls":          Single visual token (the ViT's CLS embedding) prepended.
  - "all_patches":  All N+1 visual tokens (CLS + patches) prepended.
  - "interleaved":  A special <image> token in the prompt is replaced by the
                    sequence of patch embeddings at runtime.

Two attention masking strategies to support (Problem `masking`):
  - "causal":         Fully causal across the whole sequence.
  - "image_bidir":    Bidirectional within the image block, causal everywhere
                      else. Use vlm.masking.build_image_bidir_mask().
"""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn

from vlm.masking import build_image_bidir_mask

InjectionMode = Literal["cls", "all_patches", "interleaved"]
MaskMode = Literal["causal", "image_bidir"]


class VisionLanguageModel(nn.Module):
    """ViT image encoder + projector + pretrained causal LM decoder.

    Args:
        vit:       Your CLIP-pretrained ViT from §3.
        projector: vlm.projector.VisionLanguageProjector instance.
        decoder:   HuggingFace causal LM (e.g., SmolLM2-360M-Instruct) loaded
                   in bf16 with FlashAttention-2.
        tokenizer: Matching HF tokenizer.
        image_token_id: Token ID corresponding to the special <image> placeholder
                        in interleaved mode (None for cls / all_patches modes).

    Forward:
        images:         (B, 3, H, W) float tensor.
        input_ids:      (B, T) tokenized text.
        attention_mask: (B, T) text attention mask from the tokenizer.
        labels:         (B, T) for loss computation, or None for inference.
                        Visual-token positions must be set to -100 in labels
                        before being passed in (so they're masked out by HF's
                        loss).
        injection:      One of "cls", "all_patches", "interleaved".
        mask_mode:      One of "causal", "image_bidir".

    Returns:
        A dict with at least:
          - "loss":   scalar (only if labels was provided).
          - "logits": (B, T_total, vocab_size).
    """

    def __init__(
        self,
        vit: nn.Module,
        projector: nn.Module,
        decoder: nn.Module,
        tokenizer,
        image_token_id: int | None = None,
    ) -> None:
        super().__init__()
        self.vit = vit
        self.projector = projector
        self.decoder = decoder
        self.tokenizer = tokenizer
        self.image_token_id = image_token_id

    def _encode_visual(self, images: torch.Tensor, injection: InjectionMode) -> torch.Tensor:
        if injection == "cls":
            image_features = self.vit(images)
        elif injection in {"all_patches", "interleaved"}:
            image_features = self.vit(images, return_all_tokens=True)
        else:
            raise ValueError(f"Unsupported injection mode: {injection}")
        return self.projector(image_features)

    def _prepare_inputs(
        self,
        images: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None,
        labels: torch.Tensor | None,
        injection: InjectionMode,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor, int]:
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)

        visual_embeds = self._encode_visual(images, injection)
        text_embeds = self.decoder.get_input_embeddings()(input_ids)
        bsz, text_len = input_ids.shape
        n_visual = visual_embeds.shape[1]

        if injection in {"cls", "all_patches"}:
            visual_mask = attention_mask.new_ones((bsz, n_visual))
            stitched = torch.cat((visual_embeds, text_embeds), dim=1)
            stitched_attention = torch.cat((visual_mask, attention_mask), dim=1)
            visual_starts = torch.zeros(bsz, device=input_ids.device, dtype=torch.long)

            if labels is None:
                stitched_labels = None
            else:
                ignore = labels.new_full((bsz, n_visual), -100)
                stitched_labels = torch.cat((ignore, labels), dim=1)
            return stitched, stitched_attention, stitched_labels, visual_starts, n_visual

        if injection != "interleaved":
            raise ValueError(f"Unsupported injection mode: {injection}")
        if self.image_token_id is None:
            raise ValueError("image_token_id must be set for interleaved injection")

        rows: list[torch.Tensor] = []
        mask_rows: list[torch.Tensor] = []
        label_rows: list[torch.Tensor] = []
        starts: list[int] = []

        for batch_idx in range(bsz):
            matches = (input_ids[batch_idx] == self.image_token_id).nonzero(as_tuple=False).flatten()
            if matches.numel() != 1:
                raise ValueError(
                    "interleaved injection expects exactly one <image> token per sample"
                )

            image_pos = int(matches.item())
            starts.append(image_pos)
            rows.append(
                torch.cat(
                    (
                        text_embeds[batch_idx, :image_pos],
                        visual_embeds[batch_idx],
                        text_embeds[batch_idx, image_pos + 1 :],
                    ),
                    dim=0,
                )
            )
            mask_rows.append(
                torch.cat(
                    (
                        attention_mask[batch_idx, :image_pos],
                        attention_mask.new_ones(n_visual),
                        attention_mask[batch_idx, image_pos + 1 :],
                    ),
                    dim=0,
                )
            )

            if labels is not None:
                label_rows.append(
                    torch.cat(
                        (
                            labels[batch_idx, :image_pos],
                            labels.new_full((n_visual,), -100),
                            labels[batch_idx, image_pos + 1 :],
                        ),
                        dim=0,
                    )
                )

        stitched = torch.stack(rows, dim=0)
        stitched_attention = torch.stack(mask_rows, dim=0)
        stitched_labels = torch.stack(label_rows, dim=0) if labels is not None else None
        visual_starts = torch.tensor(starts, device=input_ids.device, dtype=torch.long)
        return stitched, stitched_attention, stitched_labels, visual_starts, n_visual

    def _build_decoder_attention_mask(
        self,
        attention_mask: torch.Tensor,
        mask_mode: MaskMode,
        visual_starts: torch.Tensor,
        n_visual: int,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        if mask_mode == "causal":
            return attention_mask
        if mask_mode != "image_bidir":
            raise ValueError(f"Unsupported mask mode: {mask_mode}")

        bsz, seq_len = attention_mask.shape
        device = attention_mask.device
        min_value = torch.finfo(dtype).min

        if torch.all(visual_starts == 0):
            base = build_image_bidir_mask(
                n_visual=n_visual,
                n_text=seq_len - n_visual,
                device=device,
                dtype=dtype,
            )
            mask = base.expand(bsz, -1, -1, -1).clone()
        else:
            causal = torch.full((seq_len, seq_len), min_value, device=device, dtype=dtype)
            causal = torch.triu(causal, diagonal=1)
            mask = causal.unsqueeze(0).unsqueeze(0).expand(bsz, 1, seq_len, seq_len).clone()
            for batch_idx, start in enumerate(visual_starts.tolist()):
                end = start + n_visual
                mask[batch_idx, 0, start:end, start:end] = 0

        key_padding = attention_mask[:, None, None, :] == 0
        return mask.masked_fill(key_padding, min_value)

    def forward(
        self,
        images: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor | None = None,
        injection: InjectionMode = "cls",
        mask_mode: MaskMode = "causal",
    ) -> dict:
        stitched, stitched_attention, stitched_labels, visual_starts, n_visual = (
            self._prepare_inputs(images, input_ids, attention_mask, labels, injection)
        )
        decoder_attention = self._build_decoder_attention_mask(
            stitched_attention,
            mask_mode,
            visual_starts,
            n_visual,
            stitched.dtype,
        )

        outputs = self.decoder(
            inputs_embeds=stitched,
            attention_mask=decoder_attention,
            labels=stitched_labels,
        )
        out = {"logits": outputs.logits}
        if labels is not None:
            out["loss"] = outputs.loss
        return out

    @torch.no_grad()
    def generate(
        self,
        images: torch.Tensor,
        prompts: list[str],
        injection: InjectionMode = "cls",
        max_new_tokens: int = 32,
        **gen_kwargs,
    ) -> list[str]:
        """Generate text continuations conditioned on images + prompts.

        Useful for §5's qualitative evaluation problem (vlm_qualitative).
        """
        device = next(self.parameters()).device
        images = images.to(device)
        prompts = list(prompts)
        if injection == "interleaved":
            prompts = [
                prompt if "<image>" in prompt else f"<image>\n{prompt}"
                for prompt in prompts
            ]

        if self.tokenizer.pad_token is None and self.tokenizer.eos_token is not None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        old_padding_side = getattr(self.tokenizer, "padding_side", "right")
        self.tokenizer.padding_side = "left"
        encoded = self.tokenizer(prompts, padding=True, return_tensors="pt")
        self.tokenizer.padding_side = old_padding_side

        input_ids = encoded["input_ids"].to(device)
        attention_mask = encoded["attention_mask"].to(device)
        mask_mode = gen_kwargs.pop("mask_mode", "causal")

        was_training = self.training
        self.eval()
        current_embeds, current_attention, _, visual_starts, n_visual = self._prepare_inputs(
            images,
            input_ids,
            attention_mask,
            labels=None,
            injection=injection,
        )

        eos_token_id = self.tokenizer.eos_token_id
        pad_token_id = self.tokenizer.pad_token_id
        if pad_token_id is None:
            pad_token_id = eos_token_id if eos_token_id is not None else 0

        do_sample = bool(gen_kwargs.pop("do_sample", False))
        temperature = float(gen_kwargs.pop("temperature", 1.0))
        top_p = float(gen_kwargs.pop("top_p", 1.0))
        temperature = max(temperature, 1e-6)

        generated: list[torch.Tensor] = []
        finished = torch.zeros(images.shape[0], device=device, dtype=torch.bool)
        embed_tokens = self.decoder.get_input_embeddings()

        try:
            for _ in range(max_new_tokens):
                decoder_attention = self._build_decoder_attention_mask(
                    current_attention,
                    mask_mode,  # type: ignore[arg-type]
                    visual_starts,
                    n_visual,
                    current_embeds.dtype,
                )
                outputs = self.decoder(
                    inputs_embeds=current_embeds,
                    attention_mask=decoder_attention,
                    use_cache=False,
                )
                logits = outputs.logits[:, -1, :]

                if do_sample:
                    next_token = self._sample_next_token(logits, temperature, top_p)
                else:
                    next_token = logits.argmax(dim=-1)

                next_token = torch.where(
                    finished,
                    torch.full_like(next_token, pad_token_id),
                    next_token,
                )
                generated.append(next_token)

                if eos_token_id is not None:
                    finished |= next_token == eos_token_id
                    if torch.all(finished):
                        break

                current_embeds = torch.cat(
                    (current_embeds, embed_tokens(next_token).unsqueeze(1)),
                    dim=1,
                )
                current_attention = torch.cat(
                    (current_attention, current_attention.new_ones((images.shape[0], 1))),
                    dim=1,
                )
        finally:
            self.train(was_training)

        if not generated:
            return ["" for _ in prompts]

        generated_ids = torch.stack(generated, dim=1)
        return self.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)

    @staticmethod
    def _sample_next_token(
        logits: torch.Tensor,
        temperature: float,
        top_p: float,
    ) -> torch.Tensor:
        logits = logits / temperature
        if top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(logits, descending=True)
            sorted_probs = torch.softmax(sorted_logits, dim=-1)
            cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
            remove = cumulative_probs > top_p
            remove[..., 1:] = remove[..., :-1].clone()
            remove[..., 0] = False
            sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
            logits = torch.full_like(logits, float("-inf"))
            logits.scatter_(dim=-1, index=sorted_indices, src=sorted_logits)

        probs = torch.softmax(logits, dim=-1)
        return torch.multinomial(probs, num_samples=1).squeeze(1)

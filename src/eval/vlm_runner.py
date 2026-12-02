"""Unified Apple Silicon MLX VLM probe for binary counterfactual VQA scoring."""

from __future__ import annotations

import mlx.core as mx
import mlx_vlm
from mlx_vlm import prompt_utils, utils
from PIL import Image


class VLMProbe:
    """Wrapper around mlx-vlm models for single-pass binary logit scoring."""

    def __init__(self, model_id: str) -> None:
        self.model_id = model_id
        self.model, self.processor = mlx_vlm.load(model_id)
        self.config = self.model.config
        self.tokenizer = getattr(self.processor, "tokenizer", self.processor)

    def _format_prompt(self, question: str) -> str:
        return prompt_utils.apply_chat_template(
            self.processor,
            self.config,
            question,
            add_generation_prompt=True,
            num_images=1,
        )

    def _candidate_token_ids(self, token: str) -> list[int]:
        variants = [
            token,
            token.lower(),
            token.capitalize(),
            f" {token}",
            f" {token.lower()}",
            f" {token.capitalize()}",
        ]
        ids: list[int] = []
        for variant in variants:
            encoded = self.tokenizer.encode(variant, add_special_tokens=False)
            if len(encoded) == 1 and encoded[0] not in ids:
                ids.append(encoded[0])
        if not ids:
            fallback = self.tokenizer.encode(token, add_special_tokens=False)
            if fallback:
                ids.append(fallback[0])
        return ids

    def score_binary_question(
        self,
        image_pil: Image.Image,
        question: str,
        pos_token: str = "yes",
        neg_token: str = "no",
    ) -> tuple[float, float, str]:
        """Return calibrated (p_pos, p_neg) from next-token logits and short answer."""
        rgb_image = image_pil.convert("RGB")
        formatted_prompt = self._format_prompt(question)
        image_token_index = getattr(self.config, "image_token_index", None)

        inputs = utils.prepare_inputs(
            self.processor,
            images=[rgb_image],
            prompts=formatted_prompt,
            image_token_index=image_token_index,
        )
        input_ids = inputs["input_ids"]
        pixel_values = inputs["pixel_values"]
        mask = inputs.get("attention_mask")
        extra_keys = ("input_ids", "pixel_values", "attention_mask")
        extra = {k: v for k, v in inputs.items() if k not in extra_keys}

        outputs = self.model(input_ids, pixel_values, mask=mask, **extra)
        logits = outputs.logits if hasattr(outputs, "logits") else outputs[0]
        last_logits = logits[0, -1, :].astype(mx.float32)

        pos_ids = mx.array(self._candidate_token_ids(pos_token), dtype=mx.int32)
        neg_ids = mx.array(self._candidate_token_ids(neg_token), dtype=mx.int32)

        pos_logit = mx.logsumexp(last_logits[pos_ids])
        neg_logit = mx.logsumexp(last_logits[neg_ids])
        probs = mx.softmax(mx.stack([pos_logit, neg_logit]), axis=0)
        mx.eval(probs)

        p_pos = float(probs[0].item())
        p_neg = float(probs[1].item())

        gen_result = mlx_vlm.generate(
            self.model,
            self.processor,
            formatted_prompt,
            image=[rgb_image],
            max_tokens=16,
            temperature=0.0,
        )
        answer = gen_result.text.strip()
        return p_pos, p_neg, answer

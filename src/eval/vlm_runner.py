"""Cross-platform VLM probe supporting mlx-vlm (Apple Silicon) and HF transformers (CUDA/CPU)."""

from __future__ import annotations

import gc
import importlib.util
import platform

from PIL import Image

HF_FALLBACK_MAP = {
    "mlx-community/Qwen2.5-VL-3B-Instruct-4bit": "Qwen/Qwen2.5-VL-3B-Instruct",
    "mlx-community/paligemma-3b-mix-224-8bit": "google/paligemma-3b-mix-224",
}


def _use_mlx_backend() -> bool:
    is_arm_mac = platform.system() == "Darwin" and platform.machine() == "arm64"
    return is_arm_mac and importlib.util.find_spec("mlx_vlm") is not None


class VLMProbe:
    """Unified VLM wrapper for single-pass binary next-token logit scoring."""

    def __init__(self, model_id: str) -> None:
        self.requested_model_id = model_id
        self.backend = "mlx" if _use_mlx_backend() else "transformers"

        if self.backend == "mlx":
            import mlx_vlm

            self.model_id = model_id
            self.model, self.processor = mlx_vlm.load(model_id)
            self.config = self.model.config
            self.tokenizer = getattr(self.processor, "tokenizer", self.processor)
        else:
            import torch
            from transformers import AutoModelForImageTextToText, AutoProcessor

            self.model_id = HF_FALLBACK_MAP.get(model_id, model_id)
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
            self.processor = AutoProcessor.from_pretrained(self.model_id)
            self.model = AutoModelForImageTextToText.from_pretrained(
                self.model_id,
                torch_dtype=self.dtype,
            ).to(self.device)
            self.model.eval()
            self.tokenizer = getattr(self.processor, "tokenizer", self.processor)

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

    def _score_mlx(
        self,
        rgb_image: Image.Image,
        question: str,
        pos_token: str,
        neg_token: str,
    ) -> tuple[float, float, str]:
        import mlx.core as mx
        import mlx_vlm
        from mlx_vlm import prompt_utils, utils

        formatted_prompt = prompt_utils.apply_chat_template(
            self.processor,
            self.config,
            question,
            add_generation_prompt=True,
            num_images=1,
        )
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

        gen_result = mlx_vlm.generate(
            self.model,
            self.processor,
            formatted_prompt,
            image=[rgb_image],
            max_tokens=16,
            temperature=0.0,
        )
        return float(probs[0].item()), float(probs[1].item()), gen_result.text.strip()

    def _score_transformers(
        self,
        rgb_image: Image.Image,
        question: str,
        pos_token: str,
        neg_token: str,
    ) -> tuple[float, float, str]:
        import torch

        if hasattr(self.processor, "apply_chat_template") and getattr(self.processor, "chat_template", None):
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": question},
                    ],
                }
            ]
            prompt = self.processor.apply_chat_template(messages, add_generation_prompt=True)
        else:
            prompt = f"<image>{question}"

        inputs = self.processor(text=prompt, images=rgb_image, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.model(**inputs)
            last_logits = outputs.logits[0, -1, :].float()

            pos_ids = torch.tensor(self._candidate_token_ids(pos_token), device=self.device)
            neg_ids = torch.tensor(self._candidate_token_ids(neg_token), device=self.device)
            pos_logit = torch.logsumexp(last_logits[pos_ids], dim=0)
            neg_logit = torch.logsumexp(last_logits[neg_ids], dim=0)
            probs = torch.softmax(torch.stack([pos_logit, neg_logit]), dim=0)

            gen_ids = self.model.generate(**inputs, max_new_tokens=16, do_sample=False)
            prompt_len = inputs["input_ids"].shape[1]
            answer = self.tokenizer.decode(gen_ids[0, prompt_len:], skip_special_tokens=True).strip()

        return float(probs[0].item()), float(probs[1].item()), answer

    def score_binary_question(
        self,
        image_pil: Image.Image,
        question: str,
        pos_token: str = "yes",
        neg_token: str = "no",
    ) -> tuple[float, float, str]:
        """Return calibrated (p_pos, p_neg, short_answer) from next-token logits."""
        rgb_image = image_pil.convert("RGB")
        if self.backend == "mlx":
            return self._score_mlx(rgb_image, question, pos_token, neg_token)
        return self._score_transformers(rgb_image, question, pos_token, neg_token)

    def release(self) -> None:
        del self.model
        del self.processor
        gc.collect()
        if self.backend == "mlx":
            import mlx.core as mx

            mx.clear_cache()
        else:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

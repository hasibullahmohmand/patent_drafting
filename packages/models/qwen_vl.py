"""Hugging Face Transformers adapter for Qwen2.5-VL instruction models (local/Colab GPU).

Why this module exists
----------------------
The extraction agent is model-agnostic; this adapter implements its ``generate`` interface for
``Qwen/Qwen2.5-VL-3B-Instruct`` without any commercial API. Hardware-aware defaults:

* bf16 on GPUs that support it (A100, L4), fp16 otherwise (T4); optional 4-bit NF4 quantization
  via bitsandbytes for small GPUs;
* image resolution bounded with ``min_pixels``/``max_pixels`` (Qwen2.5-VL dynamic resolution) to
  control visual-token count and memory;
* greedy decoding (``do_sample=False``) with a fixed seed so runs are repeatable.

Heavy imports happen in ``__init__`` so importing this module is cheap.
"""

from __future__ import annotations

import time
from pathlib import Path

DEFAULT_MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"


class QwenVLGenerator:
    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        *,
        dtype: str = "auto",
        quantization: str | None = None,
        min_pixels: int = 256 * 28 * 28,
        max_pixels: int = 768 * 28 * 28,
        seed: int = 42,
        attn_implementation: str | None = None,
    ):
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        if not torch.cuda.is_available():
            raise RuntimeError("Qwen2.5-VL experiments require a CUDA GPU (e.g. Colab T4/L4/A100).")
        if dtype == "auto":
            dtype = "bfloat16" if torch.cuda.is_bf16_supported() else "float16"
        torch_dtype = getattr(torch, dtype)
        kwargs = {"torch_dtype": torch_dtype, "device_map": "auto"}
        if attn_implementation:
            kwargs["attn_implementation"] = attn_implementation
        if quantization == "4bit":
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch_dtype
            )
        self.torch = torch
        self.seed = seed
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_id, **kwargs).eval()
        self.processor = AutoProcessor.from_pretrained(model_id, min_pixels=min_pixels, max_pixels=max_pixels)
        import transformers

        self.config = {
            "model_id": model_id,
            "dtype": dtype,
            "quantization": quantization,
            "min_pixels": min_pixels,
            "max_pixels": max_pixels,
            "decoding": "greedy",
            "seed": seed,
            "transformers_version": transformers.__version__,
            "torch_version": torch.__version__,
            "gpu": torch.cuda.get_device_name(0),
        }

    def generate(self, system: str, user: str, images: list[Path], max_new_tokens: int) -> tuple[str, dict]:
        from PIL import Image

        torch = self.torch
        torch.manual_seed(self.seed)
        pil_images = [Image.open(p).convert("RGB") for p in images]
        content = [{"type": "image", "image": img} for img in pil_images] + [{"type": "text", "text": user}]
        messages = [
            {"role": "system", "content": [{"type": "text", "text": system}]},
            {"role": "user", "content": content},
        ]
        prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(
            text=[prompt], images=pil_images or None, return_tensors="pt", padding=True
        ).to(self.model.device)
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        with torch.inference_mode():
            output = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        elapsed = time.perf_counter() - start
        new_tokens = output[:, inputs["input_ids"].shape[1] :]
        text = self.processor.batch_decode(new_tokens, skip_special_tokens=True)[0]
        return text, {
            "input_tokens": int(inputs["input_ids"].shape[1]),
            "output_tokens": int(new_tokens.shape[1]),
            "generate_seconds": round(elapsed, 3),
            "peak_gpu_memory_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
            "images": len(pil_images),
            # resized model input (width, height) of the first image: Qwen2.5-VL grounding boxes are in these pixels
            # (grid of 14-px patches); used to rescale boxes to the original drawing
            "input_size": ([int(inputs["image_grid_thw"][0][2]) * 14, int(inputs["image_grid_thw"][0][1]) * 14]
                           if pil_images and "image_grid_thw" in inputs else None),
        }

"""Local AI image generator using SDXL-Turbo (optimized for 6 GB VRAM)."""

from __future__ import annotations

import gc
from pathlib import Path
import torch
from diffusers import AutoPipelineForText2Image

from .config import Settings
from .models import Scene


def generate_scene_images(
    scenes: list[Scene],
    work_dir: Path,
    settings: Settings,
    seed: int = 42,
) -> list[Path]:
    """Generate vertical 9:16 scene images locally using SDXL-Turbo."""
    images_dir = work_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    has_cuda = torch.cuda.is_available()
    dtype = torch.float16 if has_cuda else torch.float32

    pipe = AutoPipelineForText2Image.from_pretrained(
        settings.sd_model_id,
        torch_dtype=dtype,
        variant="fp16" if has_cuda else None,
    )
    pipe.set_progress_bar_config(disable=False)

    if has_cuda:
        # Keeps peak VRAM comfortably under 6 GB on RTX 4050 Laptop GPU
        pipe.enable_model_cpu_offload()
        pipe.enable_attention_slicing()
        pipe.vae.enable_slicing()
    else:
        pipe.to("cpu")

    image_paths: list[Path] = []
    for scene in scenes:
        generator = torch.Generator(device="cuda" if has_cuda else "cpu").manual_seed(seed + scene.index)
        result = pipe(
            prompt=scene.image_prompt,
            num_inference_steps=settings.sd_steps,
            guidance_scale=0.0,
            width=settings.sd_width,
            height=settings.sd_height,
            generator=generator,
        )
        out_path = images_dir / f"scene_{scene.index:02d}.png"
        result.images[0].save(out_path)
        image_paths.append(out_path)

    del pipe
    gc.collect()
    if has_cuda:
        torch.cuda.empty_cache()

    return image_paths

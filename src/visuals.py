"""Local AI visuals: Wan 2.1 (1.3B) Text-to-Video + SDXL-Turbo fallback."""

from __future__ import annotations

import gc
from pathlib import Path
import torch
from diffusers import AutoPipelineForText2Image, AutoencoderKLWan, WanPipeline
from diffusers.utils import export_to_video

from .config import Settings
from .models import Scene

_MOTION_HINTS = {
    "zoom_in": "smooth slow cinematic camera push-in, fluid atmospheric motion",
    "zoom_out": "smooth slow cinematic camera pull-back, fluid atmospheric motion",
    "pan_left": "smooth slow camera pan left, fluid environmental movement",
    "pan_right": "smooth slow camera pan right, fluid environmental movement",
    "shake": "tense handheld camera shake, dramatic eerie movement",
}


def generate_scene_images(
    scenes: list[Scene],
    work_dir: Path,
    settings: Settings,
    seed: int = 42,
) -> list[Path]:
    """Generate vertical 9:16 still images locally using SDXL-Turbo (fallback backend)."""
    images_dir = work_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    image_paths: list[Path] = [images_dir / f"scene_{s.index:02d}.png" for s in scenes]
    missing = [(s, p) for s, p in zip(scenes, image_paths) if not (p.exists() and p.stat().st_size > 0)]
    if not missing:
        return image_paths

    has_cuda = torch.cuda.is_available()
    dtype = torch.float16 if has_cuda else torch.float32

    pipe = AutoPipelineForText2Image.from_pretrained(
        settings.sd_model_id,
        torch_dtype=dtype,
        variant="fp16" if has_cuda else None,
    )
    pipe.set_progress_bar_config(disable=False)

    if has_cuda:
        pipe.enable_model_cpu_offload()
        pipe.enable_attention_slicing()
        pipe.vae.enable_slicing()
    else:
        pipe.to("cpu")

    for scene, out_path in missing:
        generator = torch.Generator(device="cuda" if has_cuda else "cpu").manual_seed(seed + scene.index)
        result = pipe(
            prompt=scene.image_prompt,
            num_inference_steps=settings.sd_steps,
            guidance_scale=0.0,
            width=settings.sd_width,
            height=settings.sd_height,
            generator=generator,
        )
        result.images[0].save(out_path)

    del pipe
    gc.collect()
    if has_cuda:
        torch.cuda.empty_cache()

    return image_paths


def generate_scenes_wan(
    scenes: list[Scene],
    work_dir: Path,
    settings: Settings,
    seed: int = 42,
) -> list[Path]:
    """Generate vertical 9:16 motioned video clips directly from text using Wan 2.1 (1.3B)."""
    clips_dir = work_dir / "wan_clips"
    clips_dir.mkdir(parents=True, exist_ok=True)

    video_paths: list[Path] = [clips_dir / f"scene_{s.index:02d}_wan.mp4" for s in scenes]
    missing = [(s, p) for s, p in zip(scenes, video_paths) if not (p.exists() and p.stat().st_size > 0)]
    if not missing:
        return video_paths

    has_cuda = torch.cuda.is_available()
    dtype = torch.bfloat16 if has_cuda else torch.float32

    vae = AutoencoderKLWan.from_pretrained(
        settings.wan_model_id,
        subfolder="vae",
        torch_dtype=torch.float32,
    )
    pipe = WanPipeline.from_pretrained(
        settings.wan_model_id,
        vae=vae,
        torch_dtype=dtype,
    )
    pipe.set_progress_bar_config(disable=False)

    if has_cuda:
        # Keeps peak VRAM within 6 GB on RTX 4050 Laptop GPU
        pipe.enable_sequential_cpu_offload()
        if hasattr(pipe, "enable_attention_slicing"):
            pipe.enable_attention_slicing()
        if hasattr(pipe.vae, "enable_tiling"):
            pipe.vae.enable_tiling()
    else:
        pipe.to("cpu")

    negative_prompt = (
        "Bright tones, overexposed, static, blurred details, subtitles, style, works, "
        "paintings, images, static, overall gray, worst quality, low quality, JPEG compression residue, "
        "ugly, incomplete, extra fingers, poorly drawn hands, poorly drawn faces, deformed, disfigured, "
        "fused fingers, motionless frame, text, watermark"
    )

    for scene, out_mp4 in missing:
        motion_hint = _MOTION_HINTS.get(scene.motion, _MOTION_HINTS["zoom_in"])
        video_prompt = f"{scene.image_prompt}, {motion_hint}"

        generator = torch.Generator(device="cuda" if has_cuda else "cpu").manual_seed(seed + scene.index)
        frames = pipe(
            prompt=video_prompt,
            negative_prompt=negative_prompt,
            height=settings.wan_height,
            width=settings.wan_width,
            num_frames=settings.wan_frames,
            num_inference_steps=settings.wan_steps,
            guidance_scale=settings.wan_guidance,
            generator=generator,
        ).frames[0]

        export_to_video(frames, str(out_mp4), fps=16)
        del frames
        gc.collect()
        if has_cuda:
            torch.cuda.empty_cache()

    del pipe, vae
    gc.collect()
    if has_cuda:
        torch.cuda.empty_cache()

    return video_paths

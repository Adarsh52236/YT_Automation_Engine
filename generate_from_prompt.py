"""Single-prompt CLI: generate a complete 2-3 min animated Hindi business story video."""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime
from pathlib import Path

from src.business_director import generate_directed_story
from src.captions import generate_captions
from src.config import get_settings
from src.renderer import render_short
from src.tts import generate_voiceover
from src.visuals import generate_scene_images, generate_scenes_wan


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", text.lower()).strip("_")
    return slug[:36] or "business_story"


def _pick_bgm(music_dir: Path) -> Path | None:
    if not music_dir.exists():
        return None
    for ext in ("*.mp3", "*.wav", "*.m4a"):
        matches = sorted(music_dir.glob(ext))
        if matches:
            return matches[0]
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a 2-3 min Hindi business story video from a single prompt.")
    parser.add_argument(
        "--prompt",
        default="An original Indian small-business story about an electronics shopkeeper who falls for a fake wholesale supplier scam, loses ₹5,00,000, and learns a crucial supplier-verification lesson.",
        help="Topic or direction for the story",
    )
    parser.add_argument(
        "--backend",
        choices=["sdxl", "wan"],
        default="sdxl",
        help="Visual backend: 'sdxl' (crisp 2D vector cartoon + smooth motion, ~4 min) or 'wan' (Wan 2.1 T2V, slow)",
    )
    parser.add_argument("--voice", default="hi-IN-MadhurNeural", help="Male Hindi narrator voice")
    parser.add_argument("--rate", default="+0%", help="TTS speaking rate (default: +0%%)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    settings = get_settings()
    settings.music_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    job_dir = settings.output_dir / "prompt_videos" / f"{timestamp}_{_slugify(args.prompt)}"
    job_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/5] Directing 2-3 min Hindi business story via Groq ({settings.groq_model})...", flush=True)
    directed = generate_directed_story(args.prompt, settings)

    director_doc = {
        "title": directed.title,
        "hook": directed.hook,
        "business_lesson": directed.business_lesson,
        "youtube_description": directed.youtube_description,
        "tags": directed.tags,
        "character_sheet": directed.character_sheet,
        "scenes": directed.raw_scenes,
    }
    doc_path = job_dir / "director_script.json"
    doc_path.write_text(json.dumps(director_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"      Title: {directed.title} ({len(directed.scenes)} scenes)", flush=True)

    print(f"[2/5] Synthesizing male Hindi voiceover ({args.voice})...", flush=True)
    narration_audio, durations = generate_voiceover(
        scenes=directed.scenes,
        work_dir=job_dir,
        voice=args.voice,
        ffmpeg_bin=settings.ffmpeg_bin,
        rate=args.rate,
    )
    print(f"      Total duration: {sum(durations):.1f}s across {len(durations)} scenes", flush=True)

    print(f"[3/5] Generating synced word-level captions (faster-whisper: {settings.whisper_model})...", flush=True)
    captions_ass = generate_captions(
        audio_path=narration_audio,
        output_ass=job_dir / "captions.ass",
        lang="hi",
        model_size=settings.whisper_model,
        device_pref=settings.whisper_device,
    )

    if args.backend == "wan":
        print("[4/5] Generating Wan 2.1 T2V scene clips...", flush=True)
        visual_paths = generate_scenes_wan(directed.scenes, job_dir, settings, seed=args.seed)
    else:
        print(f"[4/5] Generating 2D vector cartoon keyframes ({settings.sd_model_id})...", flush=True)
        visual_paths = generate_scene_images(directed.scenes, job_dir, settings, seed=args.seed)

    bgm_path = _pick_bgm(settings.music_dir)
    final_video = job_dir / "final_video.mp4"
    print("[5/5] Rendering 1080x1920 video with FFmpeg...", flush=True)
    render_short(
        scenes=directed.scenes,
        image_paths=visual_paths,
        durations=durations,
        narration_audio=narration_audio,
        captions_ass=captions_ass,
        output_video=final_video,
        ffmpeg_bin=settings.ffmpeg_bin,
        bgm_path=bgm_path,
    )

    print("\nDone!", flush=True)
    print(f"Video:  {final_video}", flush=True)
    print(f"Script: {doc_path}", flush=True)


if __name__ == "__main__":
    main()

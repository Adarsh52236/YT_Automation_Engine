"""4-channel parallel video generation pipeline."""

from __future__ import annotations

import argparse
import json
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from src.captions import generate_captions
from src.config import ChannelConfig, Settings, get_channels, get_settings
from src.dataset import get_part_status, init_state_db, load_stories, set_part_status
from src.models import Story, StoryPart
from src.renderer import render_short
from src.tts import generate_voiceover
from src.uploader import upload_part_to_youtube
from src.visuals import generate_scene_images, generate_scenes_wan

# Serialize local GPU stages (Whisper + SDXL-Turbo) to prevent 6 GB VRAM OOM across 4 workers
_GPU_LOCK = threading.Lock()
_PRINT_LOCK = threading.Lock()


def _log(channel_id: int, msg: str) -> None:
    with _PRINT_LOCK:
        print(f"[Channel {channel_id}] {msg}", flush=True)


def _pick_bgm(music_dir: Path, channel_id: int) -> Path | None:
    if not music_dir.exists():
        return None
    tracks = sorted(
        p for ext in ("*.mp3", "*.wav", "*.m4a") for p in music_dir.glob(ext)
    )
    if not tracks:
        return None
    return tracks[(channel_id - 1) % len(tracks)]


def _render_part(
    channel: ChannelConfig,
    story: Story,
    part: StoryPart,
    settings: Settings,
    lang: str,
    rate: str,
    seed: int,
) -> Path:
    part_dir = (
        settings.output_dir
        / "stories"
        / f"story_{story.story_id}"
        / f"part_{part.part_number}"
    )
    part_dir.mkdir(parents=True, exist_ok=True)

    metadata_path = part_dir / "metadata.json"
    metadata_path.write_text(
        json.dumps(
            {
                "channel_id": channel.channel_id,
                "story_id": story.story_id,
                "part_number": part.part_number,
                "total_parts": story.total_parts,
                "title": part.title,
                "description": part.description,
                "tags": part.tags,
                "scenes": [s.__dict__ for s in part.scenes],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    if story.narrator_voice == "female":
        voice = "hi-IN-SwaraNeural" if lang == "hi" else "en-US-JennyNeural"
    elif story.narrator_voice == "male":
        voice = "hi-IN-MadhurNeural" if lang == "hi" else "en-US-ChristopherNeural"
    else:
        voice = settings.tts_voice_hi if lang == "hi" else settings.tts_voice_en
    _log(channel.channel_id, f"Story {story.story_id} Part {part.part_number}/{story.total_parts}: TTS ({voice})")
    narration_audio, durations = generate_voiceover(
        scenes=part.scenes,
        work_dir=part_dir,
        voice=voice,
        ffmpeg_bin=settings.ffmpeg_bin,
        rate=rate,
    )

    with _GPU_LOCK:
        _log(channel.channel_id, f"Story {story.story_id} Part {part.part_number}: Whisper captions")
        captions_ass = generate_captions(
            audio_path=narration_audio,
            output_ass=part_dir / "captions.ass",
            lang=lang,
            model_size=settings.whisper_model,
            device_pref=settings.whisper_device,
        )

        if settings.visual_backend == "local_wan":
            _log(channel.channel_id, f"Story {story.story_id} Part {part.part_number}: Wan 2.1 (1.3B) T2V")
            visual_paths = generate_scenes_wan(
                scenes=part.scenes,
                work_dir=part_dir,
                settings=settings,
                seed=seed + story.story_id * 100 + part.part_number * 10,
            )
        else:
            _log(channel.channel_id, f"Story {story.story_id} Part {part.part_number}: SDXL-Turbo visuals")
            visual_paths = generate_scene_images(
                scenes=part.scenes,
                work_dir=part_dir,
                settings=settings,
                seed=seed + story.story_id * 100 + part.part_number * 10,
            )

    bgm_path = _pick_bgm(settings.music_dir, channel.channel_id)
    final_video = part_dir / "final_short.mp4"
    _log(channel.channel_id, f"Story {story.story_id} Part {part.part_number}: FFmpeg render")
    render_short(
        scenes=part.scenes,
        image_paths=visual_paths,
        durations=durations,
        narration_audio=narration_audio,
        captions_ass=captions_ass,
        output_video=final_video,
        ffmpeg_bin=settings.ffmpeg_bin,
        bgm_path=bgm_path,
    )
    return final_video


def _run_channel_worker(
    worker_idx: int,
    num_channels: int,
    channel: ChannelConfig,
    stories: list[Story],
    settings: Settings,
    lang: str,
    rate: str,
    seed: int,
    parts_per_channel: int,
    dry_run: bool,
) -> dict[str, int]:
    """Process stories assigned to this channel: worker_idx, worker_idx + num_channels, ..."""
    assigned = [stories[i] for i in range(worker_idx, len(stories), num_channels)]
    key_preview = f"{channel.api_key[:8]}..." if channel.api_key else "MISSING"
    _log(channel.channel_id, f"Started (API key: {key_preview}) | Assigned {len(assigned)} stories")

    completed_parts = 0
    rendered_today: list[tuple[Story, StoryPart, Path]] = []
    for story in assigned:
        if parts_per_channel > 0 and completed_parts >= parts_per_channel:
            break

        for part in story.parts:
            if parts_per_channel > 0 and completed_parts >= parts_per_channel:
                break

            existing = get_part_status(settings.state_db_path, story.story_id, part.part_number)
            expected_video = (
                settings.output_dir
                / "stories"
                / f"story_{story.story_id}"
                / f"part_{part.part_number}"
                / "final_short.mp4"
            )
            if existing in {"rendered", "ready_for_upload", "uploaded"} and expected_video.exists():
                continue

            if dry_run:
                _log(
                    channel.channel_id,
                    f"[DRY-RUN] Would render Story {story.story_id} Part {part.part_number}/{story.total_parts}: {part.title}",
                )
                completed_parts += 1
                continue

            try:
                set_part_status(settings.state_db_path, story.story_id, part.part_number, channel.channel_id, "rendering")
                video_path = _render_part(channel, story, part, settings, lang, rate, seed)
                set_part_status(
                    settings.state_db_path,
                    story.story_id,
                    part.part_number,
                    channel.channel_id,
                    "rendered",
                    video_path=str(video_path),
                )
                rendered_today.append((story, part, video_path))
                completed_parts += 1
            except Exception as exc:
                set_part_status(
                    settings.state_db_path,
                    story.story_id,
                    part.part_number,
                    channel.channel_id,
                    "failed",
                    error=str(exc),
                )
                _log(channel.channel_id, f"ERROR on Story {story.story_id} Part {part.part_number}: {exc}")
                return {
                    "channel_id": channel.channel_id,
                    "channel": channel,
                    "stories": len(assigned),
                    "rendered_parts": completed_parts,
                    "rendered_today": rendered_today,
                }

    return {
        "channel_id": channel.channel_id,
        "channel": channel,
        "stories": len(assigned),
        "rendered_parts": completed_parts,
        "rendered_today": rendered_today,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run single-channel (or multi-channel) AI Shorts generation pipeline.")
    parser.add_argument("--dataset", default=None, help="Path to stories JSON/JSONL (default: data/stories.json)")
    parser.add_argument("--channels", type=int, default=1, help="Number of parallel channels (default: 1)")
    parser.add_argument("--lang", choices=["hi", "en"], default="hi", help="Narration & caption language (default: hi)")
    parser.add_argument("--rate", default="+5%", help="TTS speaking rate (default: +5%%)")
    parser.add_argument("--seed", type=int, default=42, help="Base random seed for SDXL-Turbo")
    parser.add_argument(
        "--parts-per-channel",
        type=int,
        default=1,
        help="Max parts to render per channel in this run (default: 1 for daily runs; 0 = unlimited)",
    )
    parser.add_argument("--limit-stories", type=int, default=None, help="Only process the first N stories from dataset")
    parser.add_argument("--privacy", choices=["public", "unlisted", "private"], default=None, help="Override YouTube upload privacy")
    parser.add_argument("--skip-upload", action="store_true", help="Render videos without uploading to YouTube")
    parser.add_argument("--dry-run", action="store_true", help="Print channel-to-story assignments without rendering")
    args = parser.parse_args()

    settings = get_settings()
    settings.music_dir.mkdir(parents=True, exist_ok=True)
    settings.credentials_dir.mkdir(parents=True, exist_ok=True)

    dataset_path = Path(args.dataset) if args.dataset else settings.dataset_path
    stories = load_stories(dataset_path)
    if args.limit_stories is not None:
        stories = stories[: args.limit_stories]

    if not stories:
        print(f"No stories found in {dataset_path}.")
        return

    init_state_db(settings.state_db_path)
    channels = get_channels(settings, num_channels=args.channels)

    print(f"Loaded {len(stories)} stories from {dataset_path}. Launching {args.channels} parallel channels...")
    batch_uploads: list[tuple[ChannelConfig, Story, StoryPart, Path]] = []
    with ThreadPoolExecutor(max_workers=args.channels) as pool:
        futures = [
            pool.submit(
                _run_channel_worker,
                idx,
                args.channels,
                channels[idx],
                stories,
                settings,
                args.lang,
                args.rate,
                args.seed,
                args.parts_per_channel,
                args.dry_run,
            )
            for idx in range(args.channels)
        ]
        for fut in as_completed(futures):
            summary = fut.result()
            print(
                f"[Summary] Channel {summary['channel_id']}: "
                f"{summary['stories']} stories assigned, {summary['rendered_parts']} parts rendered."
            )
            for story, part, video_path in summary["rendered_today"]:
                batch_uploads.append((summary["channel"], story, part, video_path))

    if not args.dry_run and not args.skip_upload and batch_uploads:
        privacy = args.privacy or settings.yt_privacy_status
        print(f"\nUploading {len(batch_uploads)} completed videos to YouTube (privacy={privacy})...")
        for channel, story, part, video_path in batch_uploads:
            try:
                status, video_id = upload_part_to_youtube(channel, story.story_id, part, video_path, privacy_status=privacy)
                set_part_status(
                    settings.state_db_path,
                    story.story_id,
                    part.part_number,
                    channel.channel_id,
                    status,
                    video_path=str(video_path),
                    youtube_video_id=video_id,
                )
                url_note = f" -> https://youtube.com/shorts/{video_id}" if video_id else " (missing OAuth token, saved manifest)"
                _log(channel.channel_id, f"Story {story.story_id} Part {part.part_number}: {status}{url_note}")
            except Exception as exc:
                _log(channel.channel_id, f"Upload ERROR Story {story.story_id} Part {part.part_number}: {exc}")


if __name__ == "__main__":
    main()

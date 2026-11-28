"""Voiceover generator using free edge-tts (no API key required)."""

from __future__ import annotations

import asyncio
import re
import subprocess
from pathlib import Path
import edge_tts

from .models import Scene


def _probe_duration(audio_path: Path, ffmpeg_bin: str) -> float:
    """Measure audio duration in seconds using ffmpeg stderr output."""
    proc = subprocess.run(
        [ffmpeg_bin, "-i", str(audio_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    match = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", proc.stderr)
    if not match:
        raise RuntimeError(f"Could not determine duration for {audio_path}")
    hours, minutes, seconds = match.groups()
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


async def _synthesize_scene(text: str, voice: str, out_path: Path, rate: str) -> None:
    communicate = edge_tts.Communicate(text=text, voice=voice, rate=rate)
    await communicate.save(str(out_path))


async def _synthesize_all(
    scenes: list[Scene],
    voice: str,
    audio_dir: Path,
    rate: str,
) -> list[Path]:
    tasks = []
    paths: list[Path] = []
    for scene in scenes:
        out_path = audio_dir / f"scene_{scene.index:02d}.mp3"
        paths.append(out_path)
        tasks.append(_synthesize_scene(scene.narration, voice, out_path, rate))
    await asyncio.gather(*tasks)
    return paths


def generate_voiceover(
    scenes: list[Scene],
    work_dir: Path,
    voice: str,
    ffmpeg_bin: str,
    rate: str = "+5%",
) -> tuple[Path, list[float]]:
    """Synthesize per-scene voiceovers, measure exact durations, and concatenate them."""
    audio_dir = work_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    scene_paths = asyncio.run(_synthesize_all(scenes, voice, audio_dir, rate))
    durations = [_probe_duration(p, ffmpeg_bin) for p in scene_paths]

    concat_list = audio_dir / "concat.txt"
    concat_lines = [f"file '{p.resolve().as_posix()}'" for p in scene_paths]
    concat_list.write_text("\n".join(concat_lines), encoding="utf-8")

    combined_audio = work_dir / "narration.mp3"
    subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_list),
            "-c",
            "copy",
            str(combined_audio),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )

    return combined_audio, durations

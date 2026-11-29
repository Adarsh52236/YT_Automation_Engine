"""FFmpeg video renderer: Ken Burns motion, scene concat, BGM mix, and ASS captions."""

from __future__ import annotations

import subprocess
from pathlib import Path

from .models import Scene

FPS = 30
OUT_W = 1080
OUT_H = 1920


def _motion_filter(motion: str, frames: int) -> str:
    """Build an FFmpeg zoompan filter string for 1080x1920 @ 30fps."""
    d = max(frames, 1)
    if motion == "zoom_out":
        return (
            f"scale=2160:3840:flags=lanczos,"
            f"zoompan=z='max(1.0,1.22-0.22*on/{d})':"
            f"x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':"
            f"d={d}:s={OUT_W}x{OUT_H}:fps={FPS}"
        )
    if motion == "pan_left":
        return (
            f"scale=2160:3840:flags=lanczos,"
            f"zoompan=z='1.18':"
            f"x='(iw-iw/zoom)*(1-on/{d})':y='ih/2-(ih/zoom/2)':"
            f"d={d}:s={OUT_W}x{OUT_H}:fps={FPS}"
        )
    if motion == "pan_right":
        return (
            f"scale=2160:3840:flags=lanczos,"
            f"zoompan=z='1.18':"
            f"x='(iw-iw/zoom)*(on/{d})':y='ih/2-(ih/zoom/2)':"
            f"d={d}:s={OUT_W}x{OUT_H}:fps={FPS}"
        )
    if motion == "shake":
        return (
            f"scale=2160:3840:flags=lanczos,"
            f"zoompan=z='1.16+0.02*sin(on*0.9)':"
            f"x='iw/2-(iw/zoom/2)+18*sin(on*1.7)':y='ih/2-(ih/zoom/2)+14*cos(on*2.1)':"
            f"d={d}:s={OUT_W}x{OUT_H}:fps={FPS}"
        )
    # Default: smooth zoom_in
    return (
        f"scale=2160:3840:flags=lanczos,"
        f"zoompan=z='min(1.22,1.0+0.22*on/{d})':"
        f"x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':"
        f"d={d}:s={OUT_W}x{OUT_H}:fps={FPS}"
    )


def _escape_ffmpeg_path(path: Path) -> str:
    """Escape a Windows or POSIX path for FFmpeg's filtergraph parser."""
    posix = path.resolve().as_posix()
    return posix.replace(":", r"\:").replace("'", r"\'")


def render_short(
    scenes: list[Scene],
    image_paths: list[Path],
    durations: list[float],
    narration_audio: Path,
    captions_ass: Path,
    output_video: Path,
    ffmpeg_bin: str,
    bgm_path: Path | None = None,
) -> Path:
    """Render all animated scenes, mix audio, and burn in captions into a 9:16 Short."""
    clips_dir = output_video.parent / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)

    clip_paths: list[Path] = []
    for scene, src_path, dur in zip(scenes, image_paths, durations):
        frames = max(1, int(round(dur * FPS)))
        clip_path = clips_dir / f"clip_{scene.index:02d}.mp4"

        if src_path.suffix.lower() in {".mp4", ".mov", ".webm"}:
            # LTX-Video motion clip: upscale to 1080x1920 and loop/fit cleanly to exact voiceover duration
            vf = f"scale={OUT_W}:{OUT_H}:flags=lanczos,fps={FPS},format=yuv420p"
            cmd_clip = [
                ffmpeg_bin,
                "-y",
                "-stream_loop",
                "-1",
                "-i",
                str(src_path),
                "-vf",
                vf,
                "-t",
                f"{dur:.3f}",
                "-r",
                str(FPS),
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "20",
                str(clip_path),
            ]
        else:
            vf = _motion_filter(scene.motion, frames) + ",format=yuv420p"
            cmd_clip = [
                ffmpeg_bin,
                "-y",
                "-loop",
                "1",
                "-i",
                str(src_path),
                "-vf",
                vf,
                "-t",
                f"{dur:.3f}",
                "-r",
                str(FPS),
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "20",
                str(clip_path),
            ]

        subprocess.run(
            cmd_clip,
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        clip_paths.append(clip_path)

    concat_list = clips_dir / "concat.txt"
    concat_list.write_text(
        "\n".join(f"file '{p.resolve().as_posix()}'" for p in clip_paths),
        encoding="utf-8",
    )

    silent_video = output_video.parent / "silent_concat.mp4"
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
            str(silent_video),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )

    escaped_ass = _escape_ffmpeg_path(captions_ass)
    cmd = [ffmpeg_bin, "-y", "-i", str(silent_video), "-i", str(narration_audio)]

    if bgm_path and bgm_path.exists():
        cmd.extend(["-stream_loop", "-1", "-i", str(bgm_path)])
        filter_complex = (
            f"[0:v]ass='{escaped_ass}'[v];"
            "[1:a]volume=1.0[voice];"
            "[2:a]volume=0.14[bgm];"
            "[voice][bgm]amix=inputs=2:duration=first:dropout_transition=2[a]"
        )
        cmd.extend(["-filter_complex", filter_complex, "-map", "[v]", "-map", "[a]"])
    else:
        cmd.extend(["-vf", f"ass='{escaped_ass}'", "-map", "0:v", "-map", "1:a"])

    cmd.extend(
        [
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "19",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-shortest",
            "-movflags",
            "+faststart",
            str(output_video),
        ]
    )

    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    return output_video

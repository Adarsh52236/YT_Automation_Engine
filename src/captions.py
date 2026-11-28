"""Word-level animated ASS caption generator using faster-whisper."""

from __future__ import annotations

import gc
from dataclasses import dataclass
from pathlib import Path
import torch
from faster_whisper import WhisperModel


@dataclass
class WordTiming:
    text: str
    start: float
    end: float


def _format_ass_time(seconds: float) -> str:
    cs_total = max(0, int(round(seconds * 100)))
    hours = cs_total // 360000
    minutes = (cs_total % 360000) // 6000
    secs = (cs_total % 6000) // 100
    cs = cs_total % 100
    return f"{hours}:{minutes:02d}:{secs:02d}.{cs:02d}"


ASS_HEADER = """[Script Info]
Title: YT Short Captions
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Arial,74,&H00FFFFFF,&H0000FFFF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,6,3,2,60,60,420,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""


def _build_ass_events(words: list[WordTiming], words_per_group: int = 3) -> list[str]:
    events: list[str] = []
    for i in range(0, len(words), words_per_group):
        chunk = words[i : i + words_per_group]
        if not chunk:
            continue
        # Highlight each word sequentially while showing the full 2-3 word phrase
        for active_idx, active_word in enumerate(chunk):
            start = _format_ass_time(active_word.start)
            end_time = chunk[active_idx + 1].start if active_idx + 1 < len(chunk) else active_word.end
            end = _format_ass_time(max(end_time, active_word.start + 0.05))

            parts = []
            for j, w in enumerate(chunk):
                clean = w.text.replace("{", "").replace("}", "")
                if j == active_idx:
                    parts.append(r"{\c&H00FFFF&\fscx110\fscy110}" + clean + r"{\c&HFFFFFF&\fscx100\fscy100}")
                else:
                    parts.append(clean)
            line = " ".join(parts)
            events.append(f"Dialogue: 0,{start},{end},Default,,0,0,0,,{line}")
    return events


def generate_captions(
    audio_path: Path,
    output_ass: Path,
    lang: str = "hi",
    model_size: str = "small",
    device_pref: str = "auto",
) -> Path:
    """Transcribe narration with word timestamps and write an animated ASS subtitle file."""
    device = "cuda" if (device_pref == "auto" and torch.cuda.is_available()) else (
        "cpu" if device_pref == "auto" else device_pref
    )
    compute_type = "float16" if device == "cuda" else "int8"

    model = WhisperModel(model_size, device=device, compute_type=compute_type)
    segments, _ = model.transcribe(
        str(audio_path),
        language=lang,
        word_timestamps=True,
        vad_filter=True,
    )

    words: list[WordTiming] = []
    for segment in segments:
        if not segment.words:
            continue
        for w in segment.words:
            token = w.word.strip()
            if token:
                words.append(WordTiming(text=token, start=float(w.start), end=float(w.end)))

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    events = _build_ass_events(words, words_per_group=3)
    output_ass.write_text(ASS_HEADER + "\n".join(events) + "\n", encoding="utf-8")
    return output_ass

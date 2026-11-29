"""Configuration management for YT_Automation_Engine (4-channel pipeline)."""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")


def find_ffmpeg() -> str:
    """Locate ffmpeg executable on PATH, WinGet packages, or imageio-ffmpeg."""
    if path := shutil.which("ffmpeg"):
        return path

    local_app_data = os.environ.get("LOCALAPPDATA", "")
    if local_app_data:
        winget_dir = Path(local_app_data) / "Microsoft" / "WinGet" / "Packages"
        if winget_dir.exists():
            for match in winget_dir.glob("Gyan.FFmpeg*/*/bin/ffmpeg.exe"):
                return str(match)

    try:
        import imageio_ffmpeg  # type: ignore

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"


@dataclass(frozen=True)
class ChannelConfig:
    channel_id: int  # 1..4
    api_key: str
    credentials_path: Path


@dataclass(frozen=True)
class Settings:
    visual_backend: str = os.getenv("VISUAL_BACKEND", "local_wan")

    tts_voice_hi: str = os.getenv("TTS_VOICE_HI", "hi-IN-MadhurNeural")
    tts_voice_en: str = os.getenv("TTS_VOICE_EN", "en-US-ChristopherNeural")

    sd_model_id: str = os.getenv("SD_MODEL_ID", "stabilityai/sdxl-turbo")
    sd_steps: int = int(os.getenv("SD_STEPS", "4"))
    sd_width: int = int(os.getenv("SD_WIDTH", "576"))
    sd_height: int = int(os.getenv("SD_HEIGHT", "1024"))

    wan_model_id: str = os.getenv("WAN_MODEL_ID", "Wan-AI/Wan2.1-T2V-1.3B-Diffusers")
    wan_steps: int = int(os.getenv("WAN_STEPS", "30"))
    wan_frames: int = int(os.getenv("WAN_FRAMES", "81"))
    wan_width: int = int(os.getenv("WAN_WIDTH", "480"))
    wan_height: int = int(os.getenv("WAN_HEIGHT", "832"))
    wan_guidance: float = float(os.getenv("WAN_GUIDANCE", "5.0"))

    whisper_model: str = os.getenv("WHISPER_MODEL", "small")
    whisper_device: str = os.getenv("WHISPER_DEVICE", "auto")

    dataset_path: Path = ROOT_DIR / "data" / "stories.json"
    state_db_path: Path = ROOT_DIR / "data" / "pipeline_state.db"
    output_dir: Path = ROOT_DIR / "output"
    music_dir: Path = ROOT_DIR / "assets" / "music"
    credentials_dir: Path = ROOT_DIR / "credentials"
    client_secrets_path: Path = ROOT_DIR / "credentials" / "client_secrets.json"
    yt_privacy_status: str = os.getenv("YT_PRIVACY_STATUS", "public")
    groq_api_key: str = os.getenv("GROQ_API_KEY", "")
    groq_model: str = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
    ffmpeg_bin: str = find_ffmpeg()


def get_channels(settings: Settings, num_channels: int = 4) -> list[ChannelConfig]:
    """Load configured channel API keys and YouTube credential paths."""
    channels: list[ChannelConfig] = []
    for idx in range(1, num_channels + 1):
        key = os.getenv(f"CHANNEL_{idx}_API_KEY", "").strip()
        cred_path = settings.credentials_dir / f"channel_{idx}_token.json"
        channels.append(ChannelConfig(channel_id=idx, api_key=key, credentials_path=cred_path))
    return channels


def get_settings() -> Settings:
    return Settings()

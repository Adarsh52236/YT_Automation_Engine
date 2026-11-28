"""YouTube Data API v3 upload module for per-channel automated Shorts publishing."""

from __future__ import annotations

import json
from pathlib import Path
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload

from .config import ChannelConfig
from .models import StoryPart

SCOPES = [
    "https://www.googleapis.com/auth/youtube.upload",
    "https://www.googleapis.com/auth/youtube.readonly",
]


def _load_credentials(token_path: Path) -> Credentials | None:
    if not token_path.exists():
        return None
    creds = Credentials.from_authorized_user_file(str(token_path), SCOPES)
    if creds.expired and creds.refresh_token:
        creds.refresh(Request())
        token_path.write_text(creds.to_json(), encoding="utf-8")
    return creds if creds.valid else None


def upload_part_to_youtube(
    channel: ChannelConfig,
    story_id: int,
    part: StoryPart,
    video_path: Path,
    privacy_status: str = "public",
) -> tuple[str, str | None]:
    """
    Upload a single rendered Short to the channel's YouTube account.

    Returns (status, youtube_video_id). If OAuth token is missing, writes
    upload_manifest.json and returns ('ready_for_upload', None).
    """
    manifest_path = video_path.parent / "upload_manifest.json"
    manifest = {
        "channel_id": channel.channel_id,
        "story_id": story_id,
        "part_number": part.part_number,
        "video_path": str(video_path),
        "title": part.title,
        "description": part.description,
        "tags": part.tags,
        "privacy_status": privacy_status,
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    creds = _load_credentials(channel.credentials_path)
    if creds is None:
        return "ready_for_upload", None

    youtube = build("youtube", "v3", credentials=creds)
    body = {
        "snippet": {
            "title": part.title[:100],
            "description": part.description,
            "tags": part.tags[:15],
            "categoryId": "24",  # Entertainment
        },
        "status": {
            "privacyStatus": privacy_status,
            "selfDeclaredMadeForKids": False,
        },
    }

    media = MediaFileUpload(str(video_path), mimetype="video/mp4", chunksize=4 * 1024 * 1024, resumable=True)
    request = youtube.videos().insert(part="snippet,status", body=body, media_body=media)

    response = None
    while response is None:
        _, response = request.next_chunk()

    video_id = response.get("id")
    return "uploaded", video_id

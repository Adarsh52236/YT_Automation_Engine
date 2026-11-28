"""One-time OAuth 2.0 sign-in helper for YouTube Channels 1-4."""

from __future__ import annotations

import argparse
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build

from src.config import get_channels, get_settings

SCOPES = [
    "https://www.googleapis.com/auth/youtube.upload",
    "https://www.googleapis.com/auth/youtube.readonly",
]


def authenticate_channel(channel_id: int) -> None:
    settings = get_settings()
    settings.credentials_dir.mkdir(parents=True, exist_ok=True)
    if not settings.client_secrets_path.exists():
        raise SystemExit(
            f"Missing {settings.client_secrets_path}.\n"
            "Download your OAuth 2.0 Desktop App credentials from Google Cloud Console "
            "and save them as credentials/client_secrets.json."
        )

    channels = get_channels(settings, num_channels=max(4, channel_id))
    channel = channels[channel_id - 1]

    creds = None
    if channel.credentials_path.exists():
        creds = Credentials.from_authorized_user_file(str(channel.credentials_path), SCOPES)

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            print(f"\nOpening browser to sign in for Channel {channel_id}...")
            flow = InstalledAppFlow.from_client_secrets_file(str(settings.client_secrets_path), SCOPES)
            creds = flow.run_local_server(port=0)

        channel.credentials_path.write_text(creds.to_json(), encoding="utf-8")

    yt = build("youtube", "v3", credentials=creds)
    resp = yt.channels().list(part="snippet", mine=True).execute()
    items = resp.get("items", [])
    title = items[0]["snippet"]["title"] if items else "Unknown"
    print(f"[Channel {channel_id}] Authenticated as '{title}' -> saved {channel.credentials_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Authenticate YouTube channels for automated uploads.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--channel", type=int, help="Channel ID to authenticate (1-4)")
    group.add_argument("--all", action="store_true", help="Authenticate channels 1-4 sequentially")
    args = parser.parse_args()

    if args.all:
        for cid in range(1, 5):
            authenticate_channel(cid)
    else:
        authenticate_channel(args.channel)


if __name__ == "__main__":
    main()

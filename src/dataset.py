"""Story dataset loader and thread-safe SQLite state tracker."""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path

from .models import Scene, Story, StoryPart, VALID_MOTIONS

_DB_LOCK = threading.Lock()


def load_stories(dataset_path: Path) -> list[Story]:
    """Load stories from a JSON array file (or JSONL) into Story objects."""
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {dataset_path}")

    raw_text = dataset_path.read_text(encoding="utf-8").strip()
    if not raw_text:
        return []

    if dataset_path.suffix.lower() == ".jsonl":
        items = [json.loads(line) for line in raw_text.splitlines() if line.strip()]
    else:
        data = json.loads(raw_text)
        items = data if isinstance(data, list) else [data]

    stories: list[Story] = []
    for item in items:
        parts: list[StoryPart] = []
        for p in item["parts"]:
            scenes: list[Scene] = []
            for idx, s in enumerate(p["scenes"], start=1):
                motion = s.get("motion", "zoom_in")
                if motion not in VALID_MOTIONS:
                    motion = "zoom_in"
                prompt = s.get("visual_prompt") or s.get("image_prompt") or ""
                scenes.append(
                    Scene(
                        index=int(s.get("scene_index", idx)),
                        narration=s["narration"].strip(),
                        image_prompt=prompt.strip(),
                        motion=motion,
                    )
                )
            parts.append(
                StoryPart(
                    part_number=int(p["part_number"]),
                    title=p["title"].strip(),
                    description=p["description"].strip(),
                    tags=[str(t).strip() for t in p.get("tags", [])],
                    scenes=scenes,
                )
            )
        stories.append(
            Story(
                story_id=int(item["story_id"]),
                genre=item.get("genre", "hindi_horror_cartoon"),
                total_parts=int(item.get("total_parts", len(parts))),
                parts=parts,
                narrator_voice=str(item.get("narrator_voice", "")).strip().lower(),
            )
        )
    return stories


def init_state_db(db_path: Path) -> None:
    """Initialize SQLite table for tracking part render/upload status."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with _DB_LOCK, sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS part_jobs (
                story_id INTEGER NOT NULL,
                part_number INTEGER NOT NULL,
                channel_id INTEGER NOT NULL,
                status TEXT NOT NULL,
                video_path TEXT,
                youtube_video_id TEXT,
                error TEXT,
                updated_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (story_id, part_number)
            )
            """
        )
        cols = {row[1] for row in conn.execute("PRAGMA table_info(part_jobs)").fetchall()}
        if "youtube_video_id" not in cols:
            conn.execute("ALTER TABLE part_jobs ADD COLUMN youtube_video_id TEXT")
        conn.commit()


def get_part_status(db_path: Path, story_id: int, part_number: int) -> str | None:
    with _DB_LOCK, sqlite3.connect(db_path) as conn:
        row = conn.execute(
            "SELECT status FROM part_jobs WHERE story_id = ? AND part_number = ?",
            (story_id, part_number),
        ).fetchone()
    return row[0] if row else None


def set_part_status(
    db_path: Path,
    story_id: int,
    part_number: int,
    channel_id: int,
    status: str,
    video_path: str | None = None,
    youtube_video_id: str | None = None,
    error: str | None = None,
) -> None:
    with _DB_LOCK, sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO part_jobs (story_id, part_number, channel_id, status, video_path, youtube_video_id, error, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
            ON CONFLICT(story_id, part_number) DO UPDATE SET
                channel_id = excluded.channel_id,
                status = excluded.status,
                video_path = COALESCE(excluded.video_path, part_jobs.video_path),
                youtube_video_id = COALESCE(excluded.youtube_video_id, part_jobs.youtube_video_id),
                error = excluded.error,
                updated_at = CURRENT_TIMESTAMP
            """,
            (story_id, part_number, channel_id, status, video_path, youtube_video_id, error),
        )
        conn.commit()

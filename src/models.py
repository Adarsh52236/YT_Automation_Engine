"""Shared data models for stories, parts, and scenes."""

from __future__ import annotations

from dataclasses import dataclass

VALID_MOTIONS = {"zoom_in", "zoom_out", "pan_left", "pan_right", "shake"}


@dataclass
class Scene:
    index: int
    narration: str
    image_prompt: str
    motion: str = "zoom_in"


@dataclass
class StoryPart:
    part_number: int
    title: str
    description: str
    tags: list[str]
    scenes: list[Scene]


@dataclass
class Story:
    story_id: int
    genre: str
    total_parts: int
    parts: list[StoryPart]
    narrator_voice: str = ""

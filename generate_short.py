"""Single-story CLI entrypoint (reads from data/stories.json by story_id)."""

from __future__ import annotations

import argparse
from pathlib import Path

from run_pipeline import _render_part
from src.config import get_channels, get_settings
from src.dataset import load_stories


def main() -> None:
    parser = argparse.ArgumentParser(description="Render a single story from the JSON dataset.")
    parser.add_argument("--story-id", type=int, required=True, help="Story ID to render from dataset")
    parser.add_argument("--channel", type=int, default=1, help="Channel ID (1-4, default: 1)")
    parser.add_argument("--dataset", default=None, help="Path to stories JSON (default: data/stories.json)")
    parser.add_argument("--lang", choices=["hi", "en"], default="hi", help="Narration & caption language (default: hi)")
    parser.add_argument("--rate", default="+5%", help="TTS speaking rate (default: +5%%)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for SDXL-Turbo")
    args = parser.parse_args()

    settings = get_settings()
    dataset_path = Path(args.dataset) if args.dataset else settings.dataset_path
    stories = load_stories(dataset_path)
    story = next((s for s in stories if s.story_id == args.story_id), None)
    if story is None:
        raise SystemExit(f"Story ID {args.story_id} not found in {dataset_path}")

    channels = get_channels(settings, num_channels=max(4, args.channel))
    channel = channels[args.channel - 1]

    for part in story.parts:
        out = _render_part(channel, story, part, settings, args.lang, args.rate, args.seed)
        print(f"Rendered Part {part.part_number}/{story.total_parts}: {out}")


if __name__ == "__main__":
    main()

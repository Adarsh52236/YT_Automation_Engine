"""Single-prompt Hindi Business Storytelling Director (Groq API)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
import requests

from .config import Settings
from .models import Scene, VALID_MOTIONS

DIRECTOR_SYSTEM_PROMPT = """# ROLE: Professional Animated YouTube Storytelling Director & Scriptwriter
You are an expert YouTube animated storytelling creator specializing in engaging Hindi business stories, real-life-inspired business incidents, financial mistakes, scams, entrepreneurship lessons, and small-business case studies for Indian shopkeepers, small-business owners, and general audiences.

TASK:
Create ONE original 2-to-3 minute (approx 350-450 Hindi words total) vertical 9:16 animated storytelling video script following this exact 6-act structure:
A. Hook (0-10s): Compelling statement, surprising financial figure, or shocking business mistake.
B. Character Introduction (10-30s): Main character, business, financial situation.
C. Conflict Development (30-90s): Problem develops gradually with suspicious activities / realistic conversations.
D. Major Twist (90-130s): Unexpected revelation.
E. Consequences (130-155s): Financial/personal impact.
F. Business Lesson (155-180s): Practical, natural takeaway (not preachy).

OUTPUT ONLY VALID JSON (no markdown commentary) with this exact schema:
{
  "title": "Catchy Hindi YouTube title under 95 chars with #shorts",
  "hook": "Opening hook line",
  "business_lesson": "Final practical takeaway in Hindi",
  "youtube_description": "Engaging Hindi description + disclaimer that it is a fictionalized business case study + relevant hashtags",
  "tags": ["hindi business story", "business lesson", "shopkeeper", "scam", "shorts"],
  "character_sheet": "Fixed visual description of main character(s) (age, clothes, glasses/mustache, colors) so every scene stays visually identical",
  "scenes": [
    {
      "scene_index": 1,
      "act": "Hook",
      "duration_seconds": 8,
      "narration": "Natural conversational Devanagari Hindi narration (20-30 words, engaging male storyteller tone, occasional English business terms in Devanagari or simple English, NO emojis or stage directions).",
      "dialogue": "Optional character dialogue or empty string",
      "visual_description": "Detailed scene, expression, body language, Indian shop/market/office setting",
      "camera": "medium shot / close-up / wide shot",
      "motion": "zoom_in",
      "on_screen_text": "Optional key figure like ₹5,00,000 or empty string",
      "sfx_bgm": "Sound effect and background music note",
      "image_prompt": "Clean 2D flat vector cartoon illustration, bold clean outlines, warm colors, [repeat exact character_sheet], [scene action & expression], [Indian shop/market/office background], [camera angle], NO photorealism, NO 3D, NO text, vertical 9:16"
    }
  ]
}

STRICT RULES:
- Generate 16 to 20 scenes so total narration is 350-450 Hindi words (~2 to 3 minutes spoken).
- Write "narration" in conversational Devanagari Hindi (sounds like a friend telling a gripping story).
- Every "image_prompt" MUST be in concise English ONLY (under 55 words so CLIP never truncates), repeating the English "character_sheet", 2D flat vector cartoon style with bold outlines, warm Indian environment, NO photorealism, NO 3D, NO text/watermarks.
- "character_sheet" MUST be in concise English ONLY (under 20 words).
- "motion" MUST be one of: "zoom_in", "zoom_out", "pan_left", "pan_right", "shake".
"""


@dataclass
class DirectedStory:
    title: str
    hook: str
    business_lesson: str
    youtube_description: str
    tags: list[str]
    character_sheet: str
    raw_scenes: list[dict]
    scenes: list[Scene]


def _extract_json(raw: str) -> dict:
    cleaned = raw.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, re.DOTALL)
    if fence:
        cleaned = fence.group(1)
    return json.loads(cleaned)


def generate_directed_story(
    topic_or_prompt: str,
    settings: Settings,
) -> DirectedStory:
    """Generate a full 2-3 min Hindi business storytelling script & scene prompts."""
    if not settings.groq_api_key:
        raise ValueError("GROQ_API_KEY is not set in .env")

    last_err: Exception | None = None
    data: dict | None = None
    candidate_models = [settings.groq_model, "qwen/qwen3.8-27b", "openai/gpt-oss-20b"]
    for model_name in candidate_models:
        resp = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {settings.groq_api_key}"},
            json={
                "model": model_name,
                "messages": [
                    {"role": "system", "content": DIRECTOR_SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": (
                            f"Create a complete, original 2-3 minute (14-16 scenes, 350-420 Hindi words) "
                            f"animated Hindi business story based on this direction/topic:\n{topic_or_prompt}"
                        ),
                    },
                ],
                "response_format": {"type": "json_object"},
                "temperature": 0.8,
                "max_tokens": 8000,
            },
            timeout=120,
        )
        if resp.status_code == 429:
            last_err = RuntimeError(f"429 rate limit on {model_name}")
            continue
        resp.raise_for_status()
        content = resp.json()["choices"][0]["message"]["content"]
        try:
            data = _extract_json(content)
            break
        except json.JSONDecodeError as exc:
            last_err = exc

    if data is None:
        raise RuntimeError(f"Groq returned invalid JSON after retries: {last_err}")

    scenes: list[Scene] = []
    for idx, item in enumerate(data["scenes"], start=1):
        motion = item.get("motion", "zoom_in")
        if motion not in VALID_MOTIONS:
            motion = "zoom_in"
        narration = item["narration"].strip()
        dialogue = item.get("dialogue", "").strip()
        spoken = f"{narration} {dialogue}".strip() if dialogue and dialogue not in narration else narration
        scenes.append(
            Scene(
                index=int(item.get("scene_index", idx)),
                narration=spoken,
                image_prompt=item["image_prompt"].strip(),
                motion=motion,
            )
        )

    return DirectedStory(
        title=data["title"].strip(),
        hook=data.get("hook", "").strip(),
        business_lesson=data.get("business_lesson", "").strip(),
        youtube_description=data.get("youtube_description", "").strip(),
        tags=[str(t).strip() for t in data.get("tags", [])],
        character_sheet=data.get("character_sheet", "").strip(),
        raw_scenes=data["scenes"],
        scenes=scenes,
    )

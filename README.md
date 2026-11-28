# YT Automation Engine — 4-Channel AI Shorts Pipeline

Generates 9:16 vertical YouTube Shorts (`1080x1920`) in parallel across **4 channels** from a structured JSON story dataset:
- **Story Dataset:** Pre-generated multi-part stories in `data/stories.json` (no runtime LLM script API required)
- **Voiceover:** `edge-tts` (free, no API key, Hindi & English neural voices)
- **Captions:** `faster-whisper` word-level animated `.ass` subtitles
- **Visuals:** Local `stabilityai/sdxl-turbo` (serialized safely across workers for 6 GB VRAM)
- **Rendering:** FFmpeg Ken Burns zoom/pan/shake + optional background music + burned-in captions
- **State Tracking:** SQLite (`data/pipeline_state.db`) tracks every `(story_id, part_number)` so interrupted runs resume cleanly
- **Upload Hook:** `src/uploader.py` writes `upload_manifest.json` per story when all parts finish (ready for YouTube Data API v3 OAuth tokens)

## Usage

Preview 4-channel story assignments (dry run):
```powershell
.\.venv\Scripts\python.exe run_pipeline.py --dry-run
```

Run today's daily batch (default: 1 story part per channel, then resumes next part/story tomorrow):
```powershell
.\.venv\Scripts\python.exe run_pipeline.py --channels 4 --lang hi
```

Run unlimited parts in one go (`--parts-per-channel 0`):
```powershell
.\.venv\Scripts\python.exe run_pipeline.py --channels 4 --parts-per-channel 0 --lang hi
```

Render a single story from `data/stories.json`:
```powershell
.\.venv\Scripts\python.exe generate_short.py --story-id 1 --channel 1
```

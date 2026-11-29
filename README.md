# YT Automation Engine — AI Shorts Pipeline

Generates 9:16 vertical YouTube Shorts (`1080x1920`) sequentially **one channel at a time** from `data/stories.json`:
- **Story Dataset:** Pre-generated multi-part stories in `data/stories.json`
- **Voiceover:** `edge-tts` (free, no API key, Hindi & English neural voices)
- **Captions:** `faster-whisper` word-level animated `.ass` subtitles
- **Visuals:** Local `Wan-AI/Wan2.1-T2V-1.3B-Diffusers` Text-to-Video (`480x832`, 81 frames ~5s per scene; set `VISUAL_BACKEND=local_sdxl` in `.env` for faster image-only Ken Burns)
- **Rendering:** FFmpeg upscale (`1080x1920`) + optional background music + burned-in captions
- **State Tracking:** SQLite (`data/pipeline_state.db`) tracks every `(story_id, part_number)` so each daily run picks up the next part or story (`1 -> 2 -> 3 ...`)
- **YouTube Upload:** `src/uploader.py` uploads completed videos via YouTube Data API v3 once `credentials/channel_1_token.json` is authenticated (`auth_channels.py --channel 1`)

## Usage

Preview today's next story/part (dry run):
```powershell
.\.venv\Scripts\python.exe run_pipeline.py --dry-run
```

Run today's batch (default: 1 channel, 1 story part per run, then uploads):
```powershell
.\.venv\Scripts\python.exe run_pipeline.py --lang hi
```

Render without uploading (`--skip-upload`):
```powershell
.\.venv\Scripts\python.exe run_pipeline.py --lang hi --skip-upload
```

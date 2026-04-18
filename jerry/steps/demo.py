"""Demo mode — fake step runners that simulate progress without API calls."""
import time
from jerry.pipeline import Pipeline

DEMO_DATA = {
    "download": {
        "duration": 3,
        "messages": ["Fetching playlist...", "Downloading segments 1/50", "Downloading segments 25/50", "Downloading segments 50/50", "Concatenating..."],
        "summary": "movie.mp4 (1151 MB, 2:32:15)",
    },
    "split": {
        "duration": 2,
        "messages": ["Detecting duration...", "Cutting chunk 1/6", "Cutting chunk 3/6", "Cutting chunk 6/6"],
        "summary": "6 chunks × ~25min (~192 MB each)",
    },
    "analyze": {
        "duration": 5,
        "messages": ["Uploading chunk 1/6...", "Analyzing chunk 1/6...", "Chunk 1: 298 scenes", "Uploading chunk 2/6...", "Analyzing chunk 2/6...", "Chunk 2: 372 scenes", "Chunk 3: 1028 scenes", "Chunk 4: 333 scenes", "Chunk 5: 889 scenes", "Chunk 6: 429 scenes"],
        "summary": "3349 scenes across 6 chunks",
    },
    "merge_scenes": {
        "duration": 1,
        "messages": ["Merging 6 chunk files...", "Sorting by timestamp..."],
        "summary": "3349 scenes, 00:00:02 → 02:36:50",
    },
    "bible": {
        "duration": 2,
        "messages": ["Compacting scenes (high+medium)...", "Calling LLM..."],
        "summary": "5 characters, 4 story arcs, 13 emotional beats\n一句话: 一名宇航员被遗弃在火星，凭借智慧和毅力奇迹般生还。",
    },
    "guide": {
        "duration": 2,
        "messages": ["Loading Story Bible...", "Generating narration plan..."],
        "summary": "4 acts, 30 min target\nAct 1: 火星遗孤 (7min)\nAct 2: 地球回应 (8min)\nAct 3: 救援受挫 (8min)\nAct 4: 太空对接 (7min)",
    },
    "narrate": {
        "duration": 3,
        "messages": ["Act 1: generating narration...", "Act 1: 56 sentences", "Act 2: generating narration...", "Act 2: 171 sentences", "Act 3: 50 sentences", "Act 4: 159 sentences"],
        "summary": "4 acts, 436 total sentences\nAct 1: 1319 chars | Act 2: 4290 chars\nAct 3: 1087 chars | Act 4: 3395 chars",
    },
    "advise": {
        "duration": 4,
        "messages": ["Act 1: matching 56 sentences to scenes...", "Act 1: EDL complete", "Act 2: matching 171 sentences...", "Act 2: EDL complete", "Act 3: EDL complete", "Act 4: EDL complete"],
        "summary": "436 total EDL entries across 4 acts",
    },
    "edit": {
        "duration": 6,
        "messages": ["Act 1: TTS 56 segments...", "Act 1: cutting clips 20/56...", "Act 1: cutting clips 56/56", "Act 1: merging + captions...", "Act 1: 41MB, 3:51", "Act 2: TTS 171 segments...", "Act 2: cutting clips...", "Act 2: 119MB, 12:13", "Act 3: 31MB, 3:34", "Act 4: 113MB, 10:14"],
        "summary": "Act 1: 41MB, 3:51\nAct 2: 119MB, 12:13\nAct 3: 31MB, 3:34\nAct 4: 113MB, 10:14",
    },
    "final_merge": {
        "duration": 2,
        "messages": ["Concatenating 4 acts...", "Writing final.mp4..."],
        "summary": "final.mp4 (304 MB, 29:53)",
    },
}


STEP_REQUIREMENTS = {
    "download": {"settings_any": ["url", "local_path"], "msg": "Set a video URL or local file path in Settings before running."},
    "split": {"prev": "download", "msg": "Download a video first."},
    "analyze": {"prev": "split", "msg": "Split the video into chunks first."},
    "merge_scenes": {"prev": "analyze", "msg": "Run Gemini analysis first."},
    "bible": {"prev": "merge_scenes", "msg": "Merge scenes first."},
    "guide": {"prev": "bible", "msg": "Build the Story Bible first."},
    "narrate": {"prev": "guide", "msg": "Build the Narration Guide first."},
    "advise": {"prev": "narrate", "msg": "Generate narration scripts first."},
    "edit": {"prev": "advise", "msg": "Run the Editor Advisor first."},
    "final_merge": {"prev": "edit", "msg": "Edit all acts first."},
}


def validate_step(pipeline: Pipeline, step_name: str) -> str | None:
    """Check if a step's prerequisites are met. Returns error message or None."""
    req = STEP_REQUIREMENTS.get(step_name, {})

    # Check required settings (all must be set)
    for key in req.get("settings", []):
        val = pipeline.settings.get(key, "")
        if not val or not str(val).strip():
            return f"Missing required setting: {key}. {req.get('msg', '')}"

    # Check settings_any (at least one must be set)
    any_keys = req.get("settings_any", [])
    if any_keys and not any(str(pipeline.settings.get(k, "")).strip() for k in any_keys):
        return req.get("msg", f"Set one of: {', '.join(any_keys)}")

    # Check previous step is approved
    prev = req.get("prev")
    if prev:
        prev_status = pipeline.steps[prev].status.value
        if prev_status not in ("approved",):
            return req.get("msg", f"Complete the '{prev}' step first.")

    return None


def run_demo_step(pipeline: Pipeline, step_name: str):
    """Simulate a pipeline step with fake progress."""
    # Validate prerequisites
    error = validate_step(pipeline, step_name)
    if error:
        pipeline.start_step(step_name)
        pipeline.fail_step(step_name, error)
        return

    data = DEMO_DATA.get(step_name, {"duration": 1, "messages": ["Running..."], "summary": "Done"})
    messages = data["messages"]
    duration = data["duration"]
    interval = duration / max(len(messages), 1)

    pipeline.start_step(step_name)
    for i, msg in enumerate(messages):
        pct = ((i + 1) / len(messages)) * 100
        pipeline.progress_step(step_name, pct, msg)
        time.sleep(interval)

    pipeline.complete_step(step_name, summary=data["summary"])

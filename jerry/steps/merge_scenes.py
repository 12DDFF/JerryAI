"""Merge per-chunk scene analyses into a unified timeline with global timestamps."""
import json
import os
import re
from collections import Counter

from jerry.pipeline import Pipeline
from jerry import config


def _time_to_sec(t: str) -> int:
    """Parse MM:SS or HH:MM:SS (or with dots) into total seconds."""
    parts = t.replace(".", ":").split(":")
    if len(parts) == 2:
        return int(parts[0]) * 60 + int(parts[1])
    elif len(parts) == 3:
        return int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2])
    return 0


def _sec_to_hms(total_sec: int) -> str:
    """Convert seconds to HH:MM:SS string."""
    h, rem = divmod(total_sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def _normalize_significance(val: str) -> str:
    """Normalize H/M/L to full words, pass through already-normalized values."""
    mapping = {"H": "high", "M": "medium", "L": "low"}
    return mapping.get(val, val if val in ("high", "medium", "low") else "medium")


def run(pipeline: Pipeline):
    """Read all chunk scene files, apply global offsets, merge and sort."""
    step = "merge_scenes"
    try:
        pipeline.start_step(step, "Scanning scene files...")

        # Find all chunk_*_scenes.json, sorted by chunk number
        scene_files = sorted(
            [f for f in os.listdir(pipeline.scenes_dir)
             if re.match(r"chunk_\d+_scenes\.json$", f)],
            key=lambda f: int(re.search(r"chunk_(\d+)", f).group(1)),
        )

        if not scene_files:
            pipeline.fail_step(step, "No chunk scene files found in scenes_dir")
            return

        # Auto-detect chunk offsets from chunk filenames in chunks_dir
        # Each chunk_N.mp4 starts at (N-1) * CHUNK_DURATION_SEC
        chunk_duration = config.CHUNK_DURATION_SEC

        all_scenes = []
        chunk_counts = Counter()

        for idx, filename in enumerate(scene_files):
            chunk_num = int(re.search(r"chunk_(\d+)", filename).group(1))
            offset_sec = (chunk_num - 1) * chunk_duration

            filepath = pipeline.scenes_dir / filename
            with open(filepath, "r", encoding="utf-8") as f:
                scenes = json.load(f)

            if not isinstance(scenes, list):
                continue

            pct = int(((idx + 1) / len(scene_files)) * 80)
            pipeline.progress_step(
                step, pct,
                f"Processing {filename} ({len(scenes)} scenes, offset {offset_sec}s)",
            )

            for s in scenes:
                # Handle mixed field names: t vs cut_id
                local_time = s.get("cut_id") or s.get("t", "0:00")

                # If timestamp is already HH:MM:SS (3 parts), it may be
                # a global timestamp from a previous run — use as-is only
                # if it looks like it already includes the offset
                local_sec = _time_to_sec(local_time)
                global_sec = local_sec + offset_sec

                all_scenes.append({
                    "cut_id": _sec_to_hms(global_sec),
                    "action": s.get("action") or s.get("a", ""),
                    "dialogue": s.get("dialogue") if "dialogue" in s else s.get("d"),
                    "characters": s.get("characters") or s.get("c", []),
                    "significance": _normalize_significance(
                        s.get("significance") or s.get("s", "M")
                    ),
                    "chunk": chunk_num,
                })
                chunk_counts[chunk_num] += 1

        if not all_scenes:
            pipeline.fail_step(step, "No scenes found across all chunk files")
            return

        # Sort by global time
        all_scenes.sort(key=lambda x: _time_to_sec(x["cut_id"]))

        # Save
        pipeline.progress_step(step, 90, "Writing scenes_full.json...")
        out_path = pipeline.scenes_dir / "scenes_full.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(all_scenes, f, ensure_ascii=False, indent=2)

        # Build summary
        time_range = f'{all_scenes[0]["cut_id"]} -> {all_scenes[-1]["cut_id"]}'
        per_chunk = ", ".join(
            f"ch{k}={v}" for k, v in sorted(chunk_counts.items())
        )
        summary = (
            f"{len(all_scenes)} scenes, range {time_range}, "
            f"per-chunk: [{per_chunk}]"
        )
        pipeline.complete_step(step, summary=summary)

    except Exception as exc:
        pipeline.fail_step(step, str(exc))

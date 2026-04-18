"""Cut video clips, generate TTS, burn captions — ffmpeg pipeline.

Phase 2 architecture (continuous-spine editing):
- Each act = ONE continuous video segment of the original movie from act_start
  to act_end. No mid-act cuts. Original audio preserved throughout.
- TTS overlaid at each sentence's match_ts. Original audio is ducked ONLY
  during TTS windows via sidechaincompress — full volume between sentences
  ("breathe moments" with original film audio).
- Subtitles burn-in only during TTS windows.

Result: act duration = actual film duration of that act (not sum-of-TTS).
Between sentences, the movie plays naturally with its own audio.
"""
import json
import os
import re
import subprocess
import asyncio
import time
import shutil
from pathlib import Path

import edge_tts

from jerry.pipeline import Pipeline
from jerry import config


# --- Audio mixing tuning ---
# Hard-duck original audio to this level during TTS windows (0.0 = full mute,
# 1.0 = no duck). 0.12 leaves a subtle sense of the scene without competing
# with narration.
DUCK_LEVEL = 0.12
DUCK_FADE_MS = 200           # how smoothly duck enters/exits (applied via extended window)
TTS_FADE_MS = 120            # fade in/out on each TTS clip (no click)
TTS_GAIN_DB = 3              # slight boost so TTS cuts cleanly through
CAPTION_LEAD_MS = 100        # caption appears 100ms before TTS starts

# Minimum gap between consecutive narration windows. Only exists to prevent
# literal audio overlap when two sentences share the same match_ts; the TTS
# voice already has its own sentence-ending pause so no extra breath needed.
MIN_GAP_BETWEEN_TTS = 0.1

# Per-clip padding around each narration beat (before TTS starts / after it ends)
CLIP_PRE_PAD = 2.5                # seconds of footage before narration kicks in
CLIP_POST_PAD_MIN = 3.0           # minimum breathe-room after narration ends
CLIP_POST_PAD_MAX = 45.0          # cap so a single sparse act can't dominate
# Merge tolerance: if two adjacent clips end within this many seconds of each
# other, fuse them into one continuous clip. Larger values = fewer cuts and
# more preserved scene context; smaller values = tighter editing.
CLIP_MERGE_TOLERANCE = 15.0
# Hard cap on gap-filling: even if slack budget allows, don't merge clips
# across gaps larger than this. Prevents a single clip from containing long
# silent stretches of unrelated footage between narration beats.
MAX_GAP_TO_FILL = 20.0


def to_sec(ts):
    """Parse HH:MM:SS or MM:SS timestamp to seconds."""
    p = ts.strip().split(":")
    if len(p) == 2:
        return int(p[0]) * 60 + float(p[1])
    return int(p[0]) * 3600 + int(p[1]) * 60 + float(p[2])


def ffprobe_duration(path):
    """Get media duration in seconds.

    Fast path for MP3 (used for TTS files) reads headers directly via mutagen,
    avoiding a ~100ms ffprobe subprocess launch per call. With ~60-80 TTS
    files per act that's 6-8s saved per act. Other formats fall back to
    ffprobe.
    """
    path_str = str(path)
    if path_str.lower().endswith(".mp3"):
        try:
            from mutagen.mp3 import MP3
            return float(MP3(path_str).info.length)
        except Exception:
            pass  # fall through to ffprobe

    r = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", path_str],
        capture_output=True, text=True,
    )
    try:
        return float(r.stdout.strip())
    except (ValueError, AttributeError):
        return 0.0


def _fmt_srt_time(t):
    h, rem = divmod(t, 3600)
    m, s = divmod(rem, 60)
    return f"{int(h):02d}:{int(m):02d}:{s:06.3f}".replace(".", ",")


def build_srt_from_windows(windows, max_sub_chars=15):
    """Build SRT from TTS windows: [(start_sec, end_sec, text), ...].

    Each window's text is split into chunks of max_sub_chars; chunk times are
    apportioned within the window. Caption appears slightly before TTS starts.
    """
    entries = []
    idx = 1
    for start, end, text in windows:
        if not text:
            continue
        dur = max(end - start, 0.5)
        start = max(0, start - CAPTION_LEAD_MS / 1000.0)
        chunks = [text[i:i + max_sub_chars]
                  for i in range(0, len(text), max_sub_chars)]
        chunk_dur = dur / max(len(chunks), 1)
        t = start
        for chunk in chunks:
            entries.append(
                f"{idx}\n{_fmt_srt_time(t)} --> {_fmt_srt_time(t + chunk_dur)}\n{chunk}"
            )
            idx += 1
            t += chunk_dur
    return "\n\n".join(entries)


async def generate_tts_for_edl(edl, act_dir, voice=None, rate=None):
    """Generate TTS audio for each EDL entry. Populates tts_file and tts_dur.

    TTS requests fire concurrently with a semaphore cap (8). edge_tts is
    network-bound (~400-800ms round-trip per call), so a sequential loop wastes
    most of its time waiting. Concurrency 8 cuts a 60-sentence act from ~40s
    to ~6s of TTS wait.

    `voice` and `rate` override config defaults so each pipeline can tune
    pacing from its settings.json without a server restart.
    """
    if voice is None:
        voice = config.TTS_VOICE
    if rate is None:
        rate = config.TTS_RATE
    sem = asyncio.Semaphore(8)

    # Sanitize rate into a filename fragment so cached mp3s from a different
    # rate setting don't get reused. "+5%" → "p5", "-10%" → "m10", "0%" → "0".
    rate_slug = rate.replace("+", "p").replace("-", "m").replace("%", "") or "0"

    async def _gen_one(i, item):
        if item.get("type") == "silent_pocket":
            item["tts_file"] = None
            item["tts_dur"] = float(item.get("duration_sec", 10))
            return

        if item.get("original_audio"):
            item["tts_file"] = None
            item["tts_dur"] = float(item.get("max_original_seconds", 6))
            return

        out = str(act_dir / f"tts_{i:04d}_r{rate_slug}.mp3")
        if not (os.path.exists(out) and os.path.getsize(out) > 500):
          async with sem:
            for attempt in range(3):
                try:
                    await edge_tts.Communicate(
                        item["text"], voice, rate=rate
                    ).save(out)
                    break
                except Exception:
                    clean = re.sub(
                        r"[^\u4e00-\u9fff\w，。！？、：""'' ]", "", item["text"]
                    )
                    if clean.strip():
                        try:
                            await edge_tts.Communicate(
                                clean, voice, rate=rate
                            ).save(out)
                            break
                        except Exception:
                            pass
                    await asyncio.sleep(2)

            # Silence fallback if TTS failed entirely
            if not os.path.exists(out) or os.path.getsize(out) < 100:
                subprocess.run(
                    ["ffmpeg", "-y", "-f", "lavfi", "-i",
                     "anullsrc=r=24000:cl=mono", "-t", "1",
                     "-c:a", "libmp3lame", out],
                    capture_output=True,
                )

        item["tts_file"] = out
        item["tts_dur"] = ffprobe_duration(out) or 2.0

    await asyncio.gather(*[_gen_one(i, it) for i, it in enumerate(edl)])


def compute_tts_windows(edl, act_start_sec, act_dur_sec):
    """Compute absolute-within-act windows for each EDL entry.

    Returns a list of dicts: {idx, rel_start, rel_end, tts_file, text, type,
    is_silent}. Bridges are placed immediately after their preceding TTS.
    silent_pockets reserve their duration at match_ts with no TTS (is_silent
    True) — downstream skips them in ducking and captioning but still extracts
    the underlying film clip with full original audio.
    Windows are clamped to act_dur and prevented from overlapping.
    """
    windows = []
    last_end = 0.0  # cursor: next earliest free time

    for i, item in enumerate(edl):
        item_type = item.get("type", "scene")
        is_silent = item_type == "silent_pocket"
        tts_file = item.get("tts_file")
        tts_dur = float(item.get("tts_dur") or 0)

        # Silent pockets have no tts_file but still need a window — use
        # duration_sec as their timespan.
        if is_silent:
            if tts_dur <= 0:
                continue
            text = ""
        else:
            if not tts_file or tts_dur <= 0:
                continue
            text = item.get("text", "")

        is_bridge = item_type == "bridge"

        if is_bridge:
            # Bridges continue right after previous narration ends — no jump
            rel_start = last_end + MIN_GAP_BETWEEN_TTS
        else:
            # Scene or silent_pocket: jump to its target timestamp
            target_rel = max(0, to_sec(item["match_ts"]) - act_start_sec)
            rel_start = max(target_rel, last_end + MIN_GAP_BETWEEN_TTS)

        rel_end = rel_start + tts_dur

        # Clamp to act duration
        if rel_start >= act_dur_sec - 0.5:
            break
        if rel_end > act_dur_sec - 0.1:
            rel_end = act_dur_sec - 0.1

        windows.append({
            "idx": i,
            "rel_start": rel_start,
            "rel_end": rel_end,
            "tts_file": tts_file,
            "text": text,
            "type": item_type,
            "is_silent": is_silent,
        })
        last_end = rel_end

    return windows


def plan_clips_for_act(windows, edl, act_start_sec, act_end_sec, target_act_sec):
    """Group narration windows into film-time clips with breathe-padding.

    Input:
      windows        - output of compute_tts_windows() (rel_start/rel_end relative to act start)
      edl            - original EDL (to map window.idx → match_ts absolute film time)
      act_start_sec  - act time_range start in the source movie
      act_end_sec    - act time_range end
      target_act_sec - desired output duration for this act

    Output list of clips: [{
        "film_start": absolute seconds in movie,
        "film_end":   absolute seconds in movie,
        "windows": [ {rel_start, rel_end, tts_file, text, type}, ... ]
                   — rel_start/rel_end RECALCULATED relative to film_start
    }, ...]
    Skipped movie time between clips is dropped.
    """
    if not windows:
        return []

    # Total TTS time across this act
    total_tts = sum(w["rel_end"] - w["rel_start"] for w in windows)
    n = len(windows)

    # Available breathe budget = target_act - total_tts - (pre_pad per window)
    pre_total = CLIP_PRE_PAD * n
    breathe_budget = max(0.0, target_act_sec - total_tts - pre_total)
    post_pad = max(CLIP_POST_PAD_MIN, min(CLIP_POST_PAD_MAX, breathe_budget / n))

    # Build raw per-window clips in ABSOLUTE movie time.
    # film_match comes from compute_tts_windows' rel_start — which already
    # handles: (1) scene sentences jumping to their match_ts, (2) bridges
    # riding right after previous, (3) staggering when the advisor assigned
    # two different sentences to the same match_ts (prevents simultaneous TTS).
    raw_clips = []
    for w in windows:
        film_match = act_start_sec + w["rel_start"]
        tts_dur = w["rel_end"] - w["rel_start"]
        film_start = max(act_start_sec, film_match - CLIP_PRE_PAD)
        film_end = min(act_end_sec, film_match + tts_dur + post_pad)

        raw_clips.append({
            "film_start": film_start,
            "film_end": film_end,
            "film_match": film_match,
            "tts_dur": tts_dur,
            "window": w,
        })

    # Merge overlapping / near-touching clips
    merged = []
    for rc in raw_clips:
        if merged and rc["film_start"] <= merged[-1]["film_end"] + CLIP_MERGE_TOLERANCE:
            # Fuse into previous clip
            prev = merged[-1]
            prev["film_end"] = max(prev["film_end"], rc["film_end"])
            prev["raw"].append(rc)
        else:
            merged.append({
                "film_start": rc["film_start"],
                "film_end": rc["film_end"],
                "raw": [rc],
            })

    # Redistribute slack budget using gap-first allocation:
    # 1. Greedily close small gaps first (merge clips) — cheapest to fix.
    # 2. For remaining gaps, split slack evenly between neighbors: clip on
    #    left extends forward, clip on right extends backward, meeting mid-gap.
    #    This preserves buildup before a scene AND aftermath after the
    #    previous one, instead of dumping all slack into the last clip.
    # 3. Any leftover after gaps are saturated extends the last clip.
    current_total = sum(m["film_end"] - m["film_start"] for m in merged)
    slack = target_act_sec - current_total

    # --- Phase 1: greedy small-gap filling (merge neighbors) ---
    # Hard cap: never merge across gaps > MAX_GAP_TO_FILL, even if slack
    # allows. Keeps clips from engulfing long stretches of footage that
    # don't match any narration.
    while slack > 1.0 and len(merged) > 1:
        # Find the smallest inter-clip gap within the merge cap
        gaps = []
        for i in range(len(merged) - 1):
            g = merged[i + 1]["film_start"] - merged[i]["film_end"]
            if 0 < g <= MAX_GAP_TO_FILL:
                gaps.append((g, i))
        if not gaps:
            break
        gaps.sort()
        smallest, idx = gaps[0]
        if slack >= smallest:
            # Absorb gap: fuse clip idx and idx+1
            merged[idx]["film_end"] = merged[idx + 1]["film_end"]
            merged[idx]["raw"].extend(merged[idx + 1]["raw"])
            del merged[idx + 1]
            slack -= smallest
        else:
            break  # smallest remaining gap exceeds slack

    # --- Phase 2: split remaining slack across unfilled gaps ---
    # Each remaining gap gets up to (gap_size - small_buffer) of extension,
    # distributed 50/50 between the clip before (extend film_end forward)
    # and the clip after (extend film_start backward).
    if slack > 1.0 and len(merged) > 1:
        gaps = []
        for i in range(len(merged) - 1):
            g = merged[i + 1]["film_start"] - merged[i]["film_end"]
            if g > 1.0:
                gaps.append((g, i))
        if gaps:
            # Fair share per gap
            per_gap = slack / len(gaps)
            for g, i in gaps:
                usable = min(per_gap, g - 0.5)  # leave 0.5s actual cut
                if usable <= 0:
                    continue
                extend_back = usable / 2
                extend_forward = usable / 2
                merged[i]["film_end"] += extend_forward
                merged[i + 1]["film_start"] = max(
                    act_start_sec,
                    merged[i + 1]["film_start"] - extend_back,
                )
                slack -= usable

    # --- Phase 3: any leftover extends last clip toward act_end ---
    if slack > 1.0 and merged:
        last = merged[-1]
        max_ext = max(0.0, act_end_sec - last["film_end"] - 0.2)
        last["film_end"] += min(slack, max_ext)

    # For each merged clip, recompute each window's rel_start/rel_end
    # relative to that clip's film_start. Preserves is_silent so the renderer
    # can skip TTS overlay and ducking on silent_pocket windows.
    clips = []
    for m in merged:
        clip_windows = []
        for rc in m["raw"]:
            tts_rel_start = rc["film_match"] - m["film_start"]
            tts_rel_end = tts_rel_start + rc["tts_dur"]
            clip_windows.append({
                "rel_start": max(0.0, tts_rel_start),
                "rel_end": tts_rel_end,
                "tts_file": rc["window"]["tts_file"],
                "text": rc["window"]["text"],
                "type": rc["window"]["type"],
                "is_silent": rc["window"].get("is_silent", False),
            })
        clips.append({
            "film_start": m["film_start"],
            "film_end": m["film_end"],
            "windows": clip_windows,
        })

    return clips


def _render_clip(movie_path, film_start, film_end, windows, srt_path, out_path):
    """Render one final clip in a single ffmpeg call.

    Seeks directly into the source movie (`-ss` before `-i` for fast keyframe
    seek, then trim with `-t`), applies the black-bar drawbox + subtitle
    overlay inline, mixes in TTS with sidechain-style ducking, and encodes
    once. This replaces the old two-pass flow (extract spine → render with
    TTS), which double-encoded every clip.

    silent_pocket windows (is_silent=True) are skipped for TTS overlay AND
    ducking — they play with the source's original audio at full volume.
    """
    film_dur = max(0.1, film_end - film_start)

    tts_windows = [
        w for w in (windows or [])
        if not w.get("is_silent") and w.get("tts_file")
    ]

    # Video filter chain (runs inside filter_complex) — always applies drawbox
    # and optionally burns subtitles. Output label is [vout].
    drawbox = (
        f"drawbox=y=ih-{config.BLACK_BAR_HEIGHT}"
        f":w=iw:h={config.BLACK_BAR_HEIGHT}:color=black:t=fill"
    )
    if srt_path and os.path.exists(srt_path) and tts_windows:
        srt_esc = str(srt_path).replace("\\", "/").replace(":", "\\:")
        style = (
            f"FontName={config.CAPTION_FONT},"
            f"FontSize={config.CAPTION_FONT_SIZE},"
            f"PrimaryColour=&H00FFFFFF,"
            f"OutlineColour=&H80000000,"
            f"BorderStyle=1,Outline=2,Shadow=0,"
            f"MarginV={config.CAPTION_MARGIN_V},"
            f"Alignment=2"
        )
        video_chain = f"[0:v]{drawbox},subtitles='{srt_esc}':force_style='{style}'[vout]"
    else:
        video_chain = f"[0:v]{drawbox}[vout]"

    filter_parts = [video_chain]

    # Audio chain: if no TTS, just pass-through the source audio.
    if not tts_windows:
        filter_parts.append(
            "[0:a]aformat=sample_rates=48000:channel_layouts=stereo[aout]"
        )
        audio_inputs = []
    else:
        duck_fade = DUCK_FADE_MS / 1000.0
        tts_labels = []
        for j, w in enumerate(tts_windows):
            stream_idx = j + 1  # movie is [0], TTS starts at [1]
            dur = w["rel_end"] - w["rel_start"]
            delay_ms = int(w["rel_start"] * 1000)
            fade_dur = min(TTS_FADE_MS / 1000.0, dur / 4)
            filter_parts.append(
                f"[{stream_idx}:a]"
                f"aformat=sample_rates=48000:channel_layouts=stereo,"
                f"atrim=0:{dur:.3f},asetpts=PTS-STARTPTS,"
                f"afade=t=in:st=0:d={fade_dur:.3f},"
                f"afade=t=out:st={max(0, dur - fade_dur):.3f}:d={fade_dur:.3f},"
                f"volume={TTS_GAIN_DB}dB,"
                f"adelay={delay_ms}|{delay_ms}"
                f"[tts{j}]"
            )
            tts_labels.append(f"[tts{j}]")

        if len(tts_labels) == 1:
            filter_parts.append(f"{tts_labels[0]}anull[tts_all]")
        else:
            filter_parts.append(
                "".join(tts_labels)
                + f"amix=inputs={len(tts_labels)}:duration=longest:"
                f"dropout_transition=0:normalize=0[tts_all]"
            )

        enable_terms = []
        for w in tts_windows:
            s = max(0, w["rel_start"] - duck_fade)
            e = w["rel_end"] + duck_fade
            enable_terms.append(f"between(t,{s:.3f},{e:.3f})")
        enable_expr = "+".join(enable_terms) if enable_terms else "0"

        filter_parts.append(
            f"[0:a]aformat=sample_rates=48000:channel_layouts=stereo,"
            f"volume={DUCK_LEVEL}:enable='{enable_expr}'[ducked]"
        )
        filter_parts.append(
            "[ducked][tts_all]amix=inputs=2:duration=first:"
            "dropout_transition=0:normalize=0[aout]"
        )
        audio_inputs = [inp for w in tts_windows for inp in ["-i", str(w["tts_file"])]]

    filter_complex = ";".join(filter_parts)

    # Fast seek: -ss BEFORE -i uses the demuxer index to jump to the nearest
    # keyframe. -t after the input limits the read window. Much faster than
    # decoding from 0 with post-seek.
    cmd = [
        "ffmpeg", "-y",
        "-ss", f"{film_start:.3f}",
        "-t", f"{film_dur:.3f}",
        "-i", str(movie_path),
        *audio_inputs,
        "-filter_complex", filter_complex,
        "-map", "[vout]",
        "-map", "[aout]",
        *config.VIDEO_ENC_ARGS,
        "-r", str(config.FPS),
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
        "-shortest",
        "-avoid_negative_ts", "make_zero",
        str(out_path),
    ]
    result = subprocess.run(cmd, capture_output=True)
    if not (os.path.exists(out_path) and os.path.getsize(out_path) > 100000):
        err = result.stderr.decode("utf-8", errors="ignore")[-1500:]
        tail_path = Path(out_path).parent / "render_err.log"
        tail_path.write_text(err, encoding="utf-8")
        return False
    return True


def run(pipeline: Pipeline):
    """Render each act as a continuous spine with TTS overlay + ducking."""
    step = "edit"
    try:
        pipeline.start_step(step)

        movie_path = pipeline.video_dir / "movie.mp4"
        guide_path = pipeline.narration_dir / "narration_guide.json"

        if not movie_path.exists():
            pipeline.fail_step(step, "movie.mp4 not found in video_dir")
            return
        if not guide_path.exists():
            pipeline.fail_step(step, "narration_guide.json not found")
            return

        movie_dur = ffprobe_duration(movie_path)
        if movie_dur <= 0:
            pipeline.fail_step(step, "Could not determine movie duration")
            return

        with open(guide_path, "r", encoding="utf-8") as f:
            guide = json.load(f)

        acts = guide.get("acts", [])
        num_acts = len(acts)
        act_results = []

        intro_skip = float(pipeline.settings.get("intro_skip_sec", 0) or 0)

        pipeline.progress_step(
            step, 2,
            f"Editing {num_acts} acts (continuous-spine mode, intro_skip={intro_skip}s)",
        )

        for act_idx, act in enumerate(acts):
            act_num = act_idx + 1

            edl_path = pipeline.narration_dir / f"act{act_num}_edl.json"
            if not edl_path.exists():
                pipeline.fail_step(step, f"act{act_num}_edl.json not found")
                return
            with open(edl_path, "r", encoding="utf-8") as f:
                edl = json.load(f)

            # Parse act time range
            time_range = act.get("time_range", "")
            try:
                s_str, e_str = [s.strip() for s in time_range.split("-")]
                act_start = to_sec(s_str)
                act_end = min(to_sec(e_str), movie_dur)
            except Exception:
                pipeline.fail_step(
                    step, f"Act {act_num}: could not parse time_range {time_range!r}"
                )
                return

            # Skip opening credits / production logos on Act 1 only.
            # intro_skip_sec is a project-level setting; if Act 1 would start
            # before that time, bump it forward.
            if act_idx == 0 and intro_skip > 0 and act_start < intro_skip:
                act_start = min(intro_skip, act_end - 1)

            if act_end <= act_start:
                pipeline.fail_step(
                    step, f"Act {act_num}: end <= start ({time_range})"
                )
                return

            act_dur = act_end - act_start
            act_dir = pipeline.output_dir / f"act{act_num}"
            act_dir.mkdir(exist_ok=True)
            act_output = str(act_dir / f"act{act_num}.mp4")

            # Skip if already done
            if os.path.exists(act_output) and os.path.getsize(act_output) > 500000:
                dur = ffprobe_duration(act_output)
                size_mb = os.path.getsize(act_output) / 1024 / 1024
                act_results.append((act_num, dur, size_mb))
                pct = int(((act_idx + 1) / num_acts) * 95) + 2
                pipeline.progress_step(
                    step, pct,
                    f"Act {act_num} already done ({size_mb:.0f}MB), skipping",
                )
                continue

            # --- Step A: TTS ---
            pipeline.progress_step(
                step,
                int((act_idx / num_acts) * 95) + 2,
                f"Act {act_num}/{num_acts}: TTS ({len(edl)} entries)...",
            )
            # Per-project TTS override (settings.json tts_rate / tts_voice)
            tts_rate_override = pipeline.settings.get("tts_rate") or None
            tts_voice_override = pipeline.settings.get("tts_voice") or None
            asyncio.run(generate_tts_for_edl(
                edl, act_dir,
                voice=tts_voice_override,
                rate=tts_rate_override,
            ))

            # --- Step B: Compute TTS windows and plan film-time clips ---
            windows = compute_tts_windows(edl, act_start, act_dur)
            target_act_sec = float(act.get("target_minutes", 5)) * 60.0
            clips = plan_clips_for_act(
                windows, edl, act_start, act_end, target_act_sec
            )

            if not clips:
                pipeline.fail_step(
                    step,
                    f"Act {act_num}: no clips planned (no usable narration windows)",
                )
                return

            planned_sec = sum(c["film_end"] - c["film_start"] for c in clips)
            pipeline.progress_step(
                step,
                int((act_idx / num_acts) * 95) + 2 + int(95 / num_acts * 0.15),
                f"Act {act_num}: {len(clips)} clips, ~{planned_sec:.0f}s "
                f"(target {target_act_sec:.0f}s)",
            )

            # --- Step C: Render each clip directly from the source movie.
            # Single ffmpeg call per clip (no spine-intermediate double encode).
            # Clips are independent — render in parallel up to RENDER_WORKERS.
            clip_jobs = []
            for ci, clip in enumerate(clips):
                clip_dur = clip["film_end"] - clip["film_start"]
                if clip_dur < 0.5:
                    continue
                rendered_path = act_dir / f"clip_{ci:03d}.mp4"
                srt_wins = [(w["rel_start"], w["rel_end"], w["text"]) for w in clip["windows"]]
                srt_content = build_srt_from_windows(srt_wins)
                srt_file = act_dir / f"clip_{ci:03d}.srt"
                srt_file.write_text(srt_content, encoding="utf-8")
                clip_jobs.append((ci, clip, srt_file, rendered_path))

            clip_files = [None] * len(clip_jobs)
            done_count = [0]
            act_base_pct = int((act_idx / num_acts) * 95) + 2
            act_slice_pct = int(95 / num_acts * 0.8)  # 80% of act budget for rendering

            def _do_clip(job):
                ci, clip, srt_file, rendered_path = job
                ok = _render_clip(
                    movie_path,
                    clip["film_start"], clip["film_end"],
                    clip["windows"], srt_file, rendered_path,
                )
                return (ci, rendered_path, ok, job)

            from concurrent.futures import ThreadPoolExecutor, as_completed
            workers = max(1, min(config.RENDER_WORKERS, len(clip_jobs)))
            with ThreadPoolExecutor(max_workers=workers) as ex:
                futures = [ex.submit(_do_clip, j) for j in clip_jobs]
                for fut in as_completed(futures):
                    ci, rendered_path, ok, job = fut.result()
                    done_count[0] += 1
                    if rendered_path.exists() and rendered_path.stat().st_size > 100000:
                        # Find the job's index in clip_jobs for stable ordering
                        for i, (cci, *_rest) in enumerate(clip_jobs):
                            if cci == ci:
                                clip_files[i] = rendered_path
                                break
                    pct = act_base_pct + int(act_slice_pct * done_count[0] / len(clip_jobs))
                    pipeline.progress_step(
                        step, pct,
                        f"Act {act_num}: clip {done_count[0]}/{len(clip_jobs)} rendered",
                    )

            clip_files = [cf for cf in clip_files if cf is not None]
            if not clip_files:
                pipeline.fail_step(step, f"Act {act_num}: no clips rendered")
                return
            ok = True

            # --- Step D: Concat all clips into one act file (seamless, -c copy) ---
            concat_path = act_dir / "concat.txt"
            with open(concat_path, "w", encoding="utf-8") as f:
                for cf in clip_files:
                    f.write(f"file '{cf.name}'\n")

            subprocess.run(
                ["ffmpeg", "-y", "-f", "concat", "-safe", "0",
                 "-i", str(concat_path), "-c", "copy", str(act_output)],
                capture_output=True, cwd=str(act_dir),
            )

            if not (os.path.exists(act_output) and os.path.getsize(act_output) > 100000):
                # Last-resort fallback: copy first clip
                shutil.copy(clip_files[0], act_output)

            dur = ffprobe_duration(act_output)
            size_mb = os.path.getsize(act_output) / 1024 / 1024 if os.path.exists(act_output) else 0
            act_results.append((act_num, dur, size_mb))

            pct = int(((act_idx + 1) / num_acts) * 95) + 2
            m, s = divmod(int(dur), 60)
            pipeline.progress_step(
                step, pct,
                f"Act {act_num} done -- {m}:{s:02d}, {size_mb:.0f}MB "
                f"({len(clip_files)}/{len(clip_jobs)} clips)",
            )

        parts = []
        total_sec = 0
        for act_num, dur, size_mb in act_results:
            m, s = divmod(int(dur), 60)
            parts.append(f"Act{act_num}={m}:{s:02d}/{size_mb:.0f}MB")
            total_sec += dur
        tm, ts = divmod(int(total_sec), 60)
        pipeline.complete_step(
            step,
            summary=f"Total {tm}:{ts:02d} — " + ", ".join(parts),
        )

    except Exception as exc:
        pipeline.fail_step(step, str(exc))

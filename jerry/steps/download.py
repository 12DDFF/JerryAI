"""Download video from m3u8 URL — fetches segments and concatenates to mp4."""
import os
import time
import subprocess
import threading
import concurrent.futures
import requests

from jerry.pipeline import Pipeline


HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Referer": "https://www.yfsp.tv/",
    "Origin": "https://www.yfsp.tv",
    "Accept": "*/*",
    "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
}

WORKERS = 16
MAX_RETRIES = 5


def run(pipeline: Pipeline):
    """Download video from m3u8 URL or link a local file."""
    import shutil
    from pathlib import Path

    step = "download"
    url = pipeline.settings.get("url", "").strip()
    local_path = pipeline.settings.get("local_path", "").strip()
    video_dir = pipeline.video_dir
    final_mp4 = video_dir / "movie.mp4"

    # Local file mode — copy or symlink
    if not url and local_path:
        pipeline.start_step(step, "Using local file...")
        src = Path(local_path)
        if not src.exists():
            pipeline.fail_step(step, f"Local file not found: {local_path}")
            return
        pipeline.progress_step(step, 30, f"Copying {src.name}...")
        if final_mp4.exists():
            final_mp4.unlink()
        shutil.copy2(str(src), str(final_mp4))
        size_mb = final_mp4.stat().st_size / 1024 / 1024
        # Get duration
        dur_str = ""
        try:
            r = subprocess.run(
                ["ffprobe", "-v", "error", "-show_entries", "format=duration",
                 "-of", "default=noprint_wrappers=1:nokey=1", str(final_mp4)],
                capture_output=True, text=True,
            )
            dur = float(r.stdout.strip())
            m, s = divmod(int(dur), 60)
            h, m = divmod(m, 60)
            dur_str = f", {h}:{m:02d}:{s:02d}"
        except Exception:
            pass
        pipeline.complete_step(step, summary=f"movie.mp4 ({size_mb:.0f} MB{dur_str})")
        return

    if not url:
        pipeline.fail_step(step, "No video URL or local file path set. Configure in Settings.")
        return

    segments_dir = video_dir / "segments"
    segments_dir.mkdir(parents=True, exist_ok=True)

    try:
        pipeline.start_step(step, "Fetching chunklist...")

        # ── Step 1: Fetch the m3u8 chunklist ──────────────────────────
        pipeline.progress_step(step, 5, "Fetching chunklist m3u8...")
        r = requests.get(url, headers=HEADERS, timeout=30)
        r.raise_for_status()
        playlist = r.text

        # Save raw playlist for debugging
        (video_dir / "chunklist.m3u8").write_text(playlist, encoding="utf-8")

        # Parse segment URLs
        base_url = url.rsplit("/", 1)[0] + "/"
        segments = []
        for line in playlist.splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("http"):
                segments.append(line)
            else:
                segments.append(base_url + line)

        if not segments:
            pipeline.fail_step(step, "No segments found in m3u8 playlist")
            return

        pipeline.progress_step(
            step, 10, f"Found {len(segments)} segments, downloading..."
        )

        # ── Step 2: Download segments concurrently ────────────────────
        done_count = [0]
        fail_count = [0]
        lock = threading.Lock()
        total = len(segments)

        def download_one(i_url):
            i, seg_url = i_url
            out = segments_dir / f"seg_{i:05d}.ts"
            # Skip already-downloaded segments
            if out.exists() and out.stat().st_size > 1000:
                with lock:
                    done_count[0] += 1
                return True
            for attempt in range(MAX_RETRIES):
                try:
                    resp = requests.get(seg_url, headers=HEADERS, timeout=30)
                    if resp.status_code == 200 and len(resp.content) > 1000:
                        out.write_bytes(resp.content)
                        with lock:
                            done_count[0] += 1
                            pct = 10 + int(done_count[0] / total * 70)
                            if done_count[0] % 20 == 0:
                                pipeline.progress_step(
                                    step,
                                    pct,
                                    f"Downloaded {done_count[0]}/{total} segments",
                                )
                        return True
                    time.sleep(1 + attempt)
                except Exception:
                    time.sleep(1 + attempt)
            with lock:
                fail_count[0] += 1
            return False

        with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as ex:
            list(ex.map(download_one, enumerate(segments)))

        if fail_count[0] > 0:
            pipeline.progress_step(
                step,
                80,
                f"Downloaded {done_count[0]}/{total} ({fail_count[0]} failed), concatenating...",
            )
        else:
            pipeline.progress_step(step, 80, "All segments downloaded, concatenating...")

        # ── Step 3: Concatenate with ffmpeg ───────────────────────────
        concat_file = video_dir / "concat.txt"
        with open(concat_file, "w", encoding="utf-8") as f:
            for i in range(total):
                seg_path = segments_dir / f"seg_{i:05d}.ts"
                if seg_path.exists() and seg_path.stat().st_size > 1000:
                    # Use relative path from video_dir for ffmpeg
                    f.write(f"file 'segments/seg_{i:05d}.ts'\n")

        pipeline.progress_step(step, 85, "Running ffmpeg concat...")
        cmd = [
            "ffmpeg", "-y",
            "-f", "concat", "-safe", "0",
            "-i", str(concat_file),
            "-c", "copy",
            "-bsf:a", "aac_adtstoasc",
            str(final_mp4),
        ]
        result = subprocess.run(
            cmd, cwd=str(video_dir), capture_output=True, text=True
        )

        if not final_mp4.exists():
            stderr_tail = result.stderr[-2000:] if result.stderr else "no stderr"
            pipeline.fail_step(step, f"ffmpeg concat failed: {stderr_tail}")
            return

        # ── Gather summary info ───────────────────────────────────────
        pipeline.progress_step(step, 95, "Checking output...")
        size_mb = final_mp4.stat().st_size / 1024 / 1024

        duration_str = "unknown"
        try:
            probe = subprocess.run(
                [
                    "ffprobe", "-v", "error",
                    "-show_entries", "format=duration",
                    "-of", "default=noprint_wrappers=1:nokey=1",
                    str(final_mp4),
                ],
                capture_output=True, text=True,
            )
            dur = float(probe.stdout.strip())
            h, rem = divmod(int(dur), 3600)
            m, s = divmod(rem, 60)
            duration_str = f"{h}:{m:02d}:{s:02d}"
        except Exception:
            pass

        summary = f"movie.mp4 — {size_mb:.0f} MB, duration {duration_str}"
        if fail_count[0] > 0:
            summary += f" ({fail_count[0]} segments failed)"
        pipeline.complete_step(step, summary=summary)

    except Exception as exc:
        pipeline.fail_step(step, str(exc))

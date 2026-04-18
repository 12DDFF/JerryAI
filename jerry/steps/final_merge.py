"""Concatenate all act videos into a single final output."""
import os
import subprocess
from pathlib import Path

from jerry.pipeline import Pipeline


def ffprobe_duration(path):
    """Get media duration in seconds via ffprobe."""
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
        capture_output=True, text=True,
    )
    try:
        return float(r.stdout.strip())
    except (ValueError, AttributeError):
        return 0.0


def run(pipeline: Pipeline):
    """Find all act*.mp4 files and concatenate into final.mp4."""
    step = "final_merge"
    try:
        pipeline.start_step(step)

        # Discover act videos in output subdirectories
        act_files = []
        for entry in sorted(pipeline.output_dir.iterdir()):
            if entry.is_dir() and entry.name.startswith("act"):
                mp4 = entry / f"{entry.name}.mp4"
                if mp4.exists() and mp4.stat().st_size > 100000:
                    act_files.append(mp4)

        if not act_files:
            pipeline.fail_step(step, "No act*.mp4 files found in output_dir")
            return

        pipeline.progress_step(
            step, 10, f"Found {len(act_files)} act videos to merge"
        )

        # Verify all exist and report sizes
        for af in act_files:
            sz = af.stat().st_size / 1024 / 1024
            pipeline.progress_step(
                step, 10, f"  {af.name}: {sz:.0f} MB"
            )

        # Write concat.txt with UTF-8 encoding
        concat_path = pipeline.output_dir / "concat.txt"
        with open(concat_path, "w", encoding="utf-8") as f:
            for af in act_files:
                # Use forward slashes for ffmpeg compatibility
                abs_path = str(af).replace(os.sep, "/")
                f.write(f"file '{abs_path}'\n")

        final_output = pipeline.output_dir / "final.mp4"

        pipeline.progress_step(step, 30, "Running ffmpeg concat...")

        result = subprocess.run(
            ["ffmpeg", "-y", "-f", "concat", "-safe", "0",
             "-i", str(concat_path), "-c", "copy", str(final_output)],
            capture_output=True,
        )

        if not final_output.exists():
            stderr = result.stderr.decode("utf-8", errors="ignore")[-500:]
            pipeline.fail_step(step, f"ffmpeg concat failed: {stderr}")
            return

        pipeline.progress_step(step, 80, "Getting duration...")

        total_dur = ffprobe_duration(final_output)
        total_size_mb = final_output.stat().st_size / 1024 / 1024

        h, rem = divmod(int(total_dur), 3600)
        m, s = divmod(rem, 60)
        duration_str = f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"

        pipeline.complete_step(
            step,
            summary=f"final.mp4: {total_size_mb:.0f}MB, {duration_str}",
        )

    except Exception as exc:
        pipeline.fail_step(step, str(exc))

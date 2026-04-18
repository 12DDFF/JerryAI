"""Split movie.mp4 into ~25-min chunks for Gemini analysis."""
import os
import subprocess

from jerry.pipeline import Pipeline
from jerry import config


def _get_duration(video_path: str) -> float:
    """Get video duration in seconds via ffprobe."""
    result = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(video_path),
        ],
        capture_output=True, text=True,
    )
    return float(result.stdout.strip())


def run(pipeline: Pipeline):
    """Split movie.mp4 into time-based chunks."""
    step = "split"
    source = pipeline.video_dir / "movie.mp4"
    chunks_dir = pipeline.chunks_dir
    chunk_len = config.CHUNK_DURATION_SEC

    try:
        pipeline.start_step(step, "Detecting movie duration...")

        if not source.exists():
            pipeline.fail_step(step, f"Source not found: {source}")
            return

        # ── Detect duration ───────────────────────────────────────────
        total_duration = _get_duration(source)
        if total_duration <= 0:
            pipeline.fail_step(step, f"Invalid duration: {total_duration}")
            return

        num_chunks = max(1, -(-int(total_duration) // chunk_len))  # ceil division
        pipeline.progress_step(
            step,
            5,
            f"Movie is {int(total_duration)}s, splitting into {num_chunks} chunks "
            f"(~{chunk_len}s each)",
        )

        # ── Clean old chunks ──────────────────────────────────────────
        for f in os.listdir(chunks_dir):
            if f.startswith("chunk_") and f.endswith(".mp4"):
                os.remove(chunks_dir / f)

        # ── Build chunk plan ──────────────────────────────────────────
        chunks = []
        for i in range(num_chunks):
            start = i * chunk_len
            dur = chunk_len if i < num_chunks - 1 else (int(total_duration) - start)
            out = chunks_dir / f"chunk_{i + 1}.mp4"
            chunks.append((i + 1, start, dur, out))

        # ── Cut each chunk ────────────────────────────────────────────
        sizes = []
        for idx, (num, start, dur, out) in enumerate(chunks):
            pct = 5 + int((idx / num_chunks) * 90)
            pipeline.progress_step(
                step, pct, f"Cutting chunk {num}/{num_chunks} @ {start}s..."
            )
            cmd = [
                "ffmpeg", "-y",
                "-ss", str(start),
                "-i", str(source),
                "-t", str(dur),
                "-c", "copy",
                "-avoid_negative_ts", "make_zero",
                str(out),
            ]
            subprocess.run(cmd, capture_output=True)

            if not out.exists():
                pipeline.fail_step(step, f"Failed to create {out.name}")
                return

            size_mb = out.stat().st_size / 1024 / 1024
            sizes.append(size_mb)

        # ── Summary ───────────────────────────────────────────────────
        total_size = sum(sizes)
        size_details = ", ".join(f"{s:.0f}MB" for s in sizes)
        summary = (
            f"{num_chunks} chunks ({chunk_len}s each), "
            f"total {total_size:.0f} MB [{size_details}]"
        )
        pipeline.complete_step(step, summary=summary)

    except Exception as exc:
        pipeline.fail_step(step, str(exc))

"""Burn character-name labels onto a video using face_timeline data.

Only named faces get an overlay:
  - thin 2px colored bbox around the face
  - small rounded-corner name badge below the chin (semi-transparent black
    background, white Chinese text)

Unnamed faces are left unmarked. This gives downstream Gemini a readable
label for main cast while keeping the scene visually intact.

Since face_timeline samples at ~1 Hz, labels are carried forward for
LABEL_PERSIST_SEC to cover the frames between samples.
"""
import json
from pathlib import Path

import cv2
import numpy as np


# Visual tuning
BBOX_THICKNESS = 2
BBOX_COLOR = (0, 200, 0)          # BGR — soft green
LABEL_BG = (0, 0, 0)              # black
LABEL_FG = (255, 255, 255)        # white
LABEL_ALPHA = 0.65                # bg transparency
LABEL_FONT = cv2.FONT_HERSHEY_SIMPLEX  # fallback for non-Chinese
LABEL_PADDING_X = 6
LABEL_PADDING_Y = 4
LABEL_PERSIST_SEC = 1.5           # how long a label lingers after its sample
FONT_SIZE_FRAC = 0.06             # font height as fraction of face-box height
MIN_FONT_PX = 14
MAX_FONT_PX = 28


def _draw_label_chinese(img, text, bbox, pil_font):
    """Draw a Chinese-compatible label below the bbox using PIL."""
    from PIL import Image, ImageDraw
    x1, y1, x2, y2 = bbox
    h = y2 - y1
    font_size = int(np.clip(h * FONT_SIZE_FRAC, MIN_FONT_PX, MAX_FONT_PX))
    font = pil_font.font_variant(size=font_size) if pil_font else None

    # Measure text
    pil_img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_img)
    if font:
        tbox = draw.textbbox((0, 0), text, font=font)
        tw = tbox[2] - tbox[0]
        th = tbox[3] - tbox[1]
    else:
        tw, th = len(text) * font_size, font_size

    # Badge position: just below chin, horizontally centered on bbox
    cx = (x1 + x2) // 2
    bx1 = cx - tw // 2 - LABEL_PADDING_X
    by1 = y2 + 4
    bx2 = cx + tw // 2 + LABEL_PADDING_X
    by2 = by1 + th + 2 * LABEL_PADDING_Y

    # Clamp to image
    H, W = img.shape[:2]
    if by2 > H:
        # Place ABOVE instead
        by2 = y1 - 4
        by1 = by2 - th - 2 * LABEL_PADDING_Y
    bx1 = max(0, bx1)
    bx2 = min(W, bx2)
    by1 = max(0, by1)
    by2 = min(H, by2)

    # Semi-transparent black rectangle (via blending)
    overlay = img.copy()
    cv2.rectangle(overlay, (bx1, by1), (bx2, by2), LABEL_BG, thickness=-1)
    cv2.addWeighted(overlay, LABEL_ALPHA, img, 1 - LABEL_ALPHA, 0, img)

    # Draw text via PIL for Chinese support
    pil_img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_img)
    tx = bx1 + LABEL_PADDING_X
    ty = by1 + LABEL_PADDING_Y - 2
    if font:
        draw.text((tx, ty), text, fill=(255, 255, 255), font=font)
    else:
        draw.text((tx, ty), text, fill=(255, 255, 255))
    img[:] = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)


def _load_chinese_font():
    """Try to load a Chinese-capable TTF font. Fall back to None."""
    from PIL import ImageFont
    candidates = [
        r"C:\Windows\Fonts\msyh.ttc",    # Microsoft YaHei
        r"C:\Windows\Fonts\simhei.ttf",  # SimHei
        r"C:\Windows\Fonts\simsun.ttc",  # SimSun
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    ]
    for p in candidates:
        if Path(p).exists():
            return ImageFont.truetype(p, 24)
    return None


def burn_labels(
    source_video,
    timeline_path,
    output_video,
    progress_fn=None,
    start_sec=0.0,
):
    """Render `source_video` to `output_video` with burned-in face labels.

    `start_sec` is the source video's starting offset in the full movie (in
    seconds). For chunk N (1-indexed), pass `(N-1) * CHUNK_DURATION_SEC`.
    Without this, labels from earlier chunks get stamped onto later chunks
    because the timeline uses whole-movie timestamps but cap.read() on each
    chunk file starts at local frame 0.

    Progress reported at 1% intervals.
    """
    source_video = Path(source_video)
    timeline = json.loads(Path(timeline_path).read_text(encoding="utf-8"))

    cap = cv2.VideoCapture(str(source_video))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {source_video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Use ts_sec (seconds in whole movie) for lookup — robust against any fps
    # mismatches between extractor and chunk files.
    sample_secs = [float(e.get("ts_sec", e.get("frame_idx", 0) / fps)) for e in timeline]
    sample_data = {
        float(e.get("ts_sec", e.get("frame_idx", 0) / fps)): e["faces"]
        for e in timeline
    }

    font = _load_chinese_font()

    # Single-pass encode: pipe raw BGR frames to ffmpeg via stdin, feed the
    # source video in as the audio input, and let ffmpeg do ONE NVENC-accelerated
    # encode. The old path wrote mp4v via OpenCV then re-encoded with libx264 —
    # twice the work, both on CPU.
    import subprocess
    from jerry import config as _cfg

    if progress_fn:
        progress_fn(0, f"Burning labels: {total} frames, {fps:.1f} fps")

    ffmpeg_cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{W}x{H}", "-r", f"{fps}",
        "-i", "-",                         # raw frames from Python
        "-i", str(source_video),           # audio source
        "-map", "0:v:0", "-map", "1:a:0?", # audio optional
        *_cfg.VIDEO_ENC_ARGS,              # NVENC (or libx264 fallback)
        "-r", f"{fps}",
        "-c:a", "aac", "-b:a", "192k",
        "-shortest",
        str(output_video),
    ]
    # Pipe stderr to a FILE, not subprocess.PIPE — ffmpeg emits a continuous
    # stream of encode-progress lines on stderr, and if we don't drain that
    # pipe (which we don't, since Python is busy writing frames to stdin),
    # the pipe buffer fills, ffmpeg blocks on stderr write, and stdin slows
    # to a crawl / freezes. Writing to a log file lets ffmpeg drain freely.
    stderr_log_path = Path(output_video).with_suffix(".ffmpeg.log")
    stderr_log = open(stderr_log_path, "wb")
    proc = subprocess.Popen(
        ffmpeg_cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=stderr_log,
    )

    import bisect
    frame_idx = 0
    last_pct = -1
    pipe_broken = False
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Convert chunk-local frame index to whole-movie seconds
            movie_sec = start_sec + frame_idx / fps
            pos = bisect.bisect_right(sample_secs, movie_sec) - 1
            faces = []
            if pos >= 0:
                sample_ts = sample_secs[pos]
                # Persist the label for LABEL_PERSIST_SEC after its sample
                if movie_sec - sample_ts <= LABEL_PERSIST_SEC:
                    faces = sample_data[sample_ts]

            for face in faces:
                x1, y1, x2, y2 = face["bbox"]
                cv2.rectangle(frame, (x1, y1), (x2, y2), BBOX_COLOR, BBOX_THICKNESS)
                _draw_label_chinese(frame, face["name"], face["bbox"], font)

            try:
                proc.stdin.write(frame.tobytes())
            except (BrokenPipeError, OSError):
                pipe_broken = True
                break

            if progress_fn and total > 0:
                pct = int((frame_idx / total) * 100)
                if pct != last_pct and pct % 2 == 0:
                    progress_fn(pct, f"Burned {frame_idx}/{total} frames")
                    last_pct = pct
            frame_idx += 1
    finally:
        cap.release()
        try:
            proc.stdin.close()
        except Exception:
            pass
        rc = proc.wait()
        try:
            stderr_log.close()
        except Exception:
            pass
        err_tail = ""
        if rc != 0 or pipe_broken:
            try:
                with open(stderr_log_path, "rb") as _f:
                    err_tail = _f.read().decode("utf-8", errors="ignore")[-800:]
            except Exception:
                pass

    # Success if file exists and is plausible size — remove the stderr log
    # on success to keep the chunks/ folder tidy.
    if Path(output_video).exists() and Path(output_video).stat().st_size > 10000 and not pipe_broken:
        try:
            stderr_log_path.unlink(missing_ok=True)
        except Exception:
            pass
        if progress_fn:
            progress_fn(100, f"Done: {frame_idx} frames + audio → {output_video}")
        return output_video

    # Fallback: encode failed (likely NVENC driver issue) — retry with libx264
    # via the old two-pass path so we still produce a usable chunk.
    if progress_fn:
        progress_fn(95, f"NVENC/ffmpeg pipe failed (rc={proc.returncode}), falling back to libx264 two-pass")
    return _label_two_pass_fallback(
        source_video, timeline, output_video, fps, W, H,
        sample_secs, sample_data, font, progress_fn, err_tail, start_sec,
    )


def _label_two_pass_fallback(source_video, timeline, output_video, fps, W, H,
                             sample_secs, sample_data, font,
                             progress_fn, prior_err, start_sec=0.0):
    """Legacy two-pass labeler: OpenCV mp4v writer + ffmpeg remux. Used only
    when the single-pass NVENC pipe fails. Also timestamp-based lookup.
    """
    import subprocess, shutil, bisect

    cap = cv2.VideoCapture(str(source_video))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    tmp_video = Path(output_video).with_suffix(".silent.mp4")
    writer = cv2.VideoWriter(str(tmp_video), fourcc, fps, (W, H))
    if not writer.isOpened():
        raise RuntimeError(f"Cannot open fallback writer for {tmp_video}")

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        movie_sec = start_sec + frame_idx / fps
        pos = bisect.bisect_right(sample_secs, movie_sec) - 1
        faces = []
        if pos >= 0:
            sample_ts = sample_secs[pos]
            if movie_sec - sample_ts <= LABEL_PERSIST_SEC:
                faces = sample_data[sample_ts]
        for face in faces:
            x1, y1, x2, y2 = face["bbox"]
            cv2.rectangle(frame, (x1, y1), (x2, y2), BBOX_COLOR, BBOX_THICKNESS)
            _draw_label_chinese(frame, face["name"], face["bbox"], font)
        writer.write(frame)
        frame_idx += 1
    cap.release()
    writer.release()

    cmd = [
        "ffmpeg", "-y",
        "-i", str(tmp_video), "-i", str(source_video),
        "-map", "0:v:0", "-map", "1:a:0?",
        "-c:v", "libx264", "-preset", "fast", "-crf", "23",
        "-c:a", "aac", "-b:a", "192k", "-shortest",
        str(output_video),
    ]
    result = subprocess.run(cmd, capture_output=True)
    if result.returncode == 0 and Path(output_video).exists():
        tmp_video.unlink(missing_ok=True)
    else:
        shutil.move(str(tmp_video), str(output_video))
        if progress_fn:
            tail = result.stderr.decode("utf-8", errors="ignore")[-500:]
            progress_fn(100, f"WARNING: audio mux failed, silent output kept. {tail}")
    if progress_fn:
        progress_fn(100, f"Fallback done: {frame_idx} frames → {output_video}")
    return output_video

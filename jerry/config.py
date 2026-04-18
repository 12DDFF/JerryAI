"""Central config — loads from settings.json, falls back to .env."""
import os
import json
from pathlib import Path
from dotenv import load_dotenv

_root = Path(__file__).resolve().parent.parent
load_dotenv(_root / ".env")

# Load settings.json (written by the UI)
_settings_file = _root / "settings.json"
_saved = {}
if _settings_file.exists():
    try:
        _saved = json.loads(_settings_file.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        pass

GEMINI_API_KEY = _saved.get("gemini_key") or os.getenv("GEMINI_API_KEY", "")
OPENROUTER_API_KEY = _saved.get("openrouter_key") or os.getenv("OPENROUTER_API_KEY", "")
PROJECTS_DIR = Path(os.getenv("PROJECTS_DIR", str(_root / "projects")))
TTS_VOICE = _saved.get("tts_voice") or os.getenv("TTS_VOICE", "zh-CN-YunxiNeural")
# TTS rate (edge-tts format: "+X%" / "-X%" / "0%" / "+Xx"). Natural Chinese
# narration reads at 0% or slight positive; +25% (the old default) sounded
# rushed for multi-sentence beats. 心中之城-style narration breathes slowly,
# so default to +5%. Per-project override via settings.json tts_rate.
TTS_RATE = _saved.get("tts_rate") or os.getenv("TTS_RATE", "+5%")

# Video editing defaults
BLACK_BAR_HEIGHT = 90
CAPTION_MARGIN_V = 25
CAPTION_FONT = "Microsoft YaHei"
CAPTION_FONT_SIZE = 16
FPS = 25
CRF = 23

# GPU-accelerated encoding: detect h264_nvenc availability once at import.
# On the user's RTX 3070, NVENC is ~3-5x faster than libx264 at equivalent
# quality. The fallback keeps the pipeline portable to non-NVIDIA machines.
def _detect_nvenc():
    import subprocess
    try:
        r = subprocess.run(
            ["ffmpeg", "-hide_banner", "-encoders"],
            capture_output=True, text=True, timeout=8,
        )
        return "h264_nvenc" in (r.stdout or "")
    except Exception:
        return False

USE_NVENC = _detect_nvenc()

# Video encoder params as a reusable fragment. Code should splat VIDEO_ENC_ARGS
# into its ffmpeg cmd list wherever it would have written libx264 args.
if USE_NVENC:
    VIDEO_ENC_ARGS = [
        "-c:v", "h264_nvenc",
        "-preset", "p5",          # balanced quality/speed (p1=fast, p7=slow)
        "-tune", "hq",
        "-rc", "vbr",
        "-cq", str(CRF),          # NVENC uses -cq as perceptual quality (≈CRF)
        "-b:v", "0",
        "-pix_fmt", "yuv420p",
    ]
else:
    VIDEO_ENC_ARGS = [
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", str(CRF),
        "-pix_fmt", "yuv420p",
    ]

# Concurrency: how many clips to render in parallel. NVENC on consumer GPUs
# caps at 3 simultaneous sessions (recent drivers); libx264 is CPU-bound so
# 2 is a safer default there.
RENDER_WORKERS = 3 if USE_NVENC else 2

# Model config (overridden by settings.json from UI)
GEMINI_MODEL = "gemini-2.5-flash"  # fallback / legacy
# Dedicated model for video scene analysis. Gemini 3.1 Pro respects burned-in
# face labels, refuses to hallucinate unknown characters, and is much more
# conservative about character identification than Flash.
GEMINI_VIDEO_MODEL = _saved.get("gemini_video_model") or os.getenv(
    "GEMINI_VIDEO_MODEL", "gemini-3.1-pro-preview"
)
GEMINI_RESEARCH_MODEL = "gemini-2.5-pro"  # used for grounded web research (master analysis)

# Narration uses its own model picker — narrative writing with long constraint
# lists (banned phrases, tone rules, scope boundaries) needs a Pro-tier model.
# 3.1 Pro Preview is Google's current flagship (Feb 2026 release); 2.5 Pro is
# the GA fallback. Flash is too weak at instruction-following for this step.
GEMINI_NARRATE_MODEL = _saved.get("gemini_narrate_model") or os.getenv(
    "GEMINI_NARRATE_MODEL", "gemini-3.1-pro-preview"
)

# Qwen (Alibaba DashScope) — alternative video-analysis model. Stronger
# for Chinese content and character recognition per benchmark results.
QWEN_API_KEY = _saved.get("qwen_api_key") or os.getenv("QWEN_API_KEY", "")
QWEN_MODEL = "qwen-vl-max"  # or qwen2.5-vl-72b-instruct
# DashScope international endpoint (non-China accounts). Default is the
# China endpoint; switch if your key is provisioned globally.
QWEN_BASE_URL = _saved.get("qwen_base_url") or os.getenv(
    "QWEN_BASE_URL", "https://dashscope-intl.aliyuncs.com/api/v1"
)
PRIMARY_MODEL = _saved.get("primary_model") or os.getenv("PRIMARY_MODEL", "deepseek/deepseek-chat")
FALLBACK_MODEL = _saved.get("fallback_model") or os.getenv("FALLBACK_MODEL", "google/gemini-2.5-flash")

# Chunk config
CHUNK_DURATION_SEC = 1500  # ~25 min per chunk

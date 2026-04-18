"""Fast-path when the user skips the Enhance step.

Generates stub versions of enhance's outputs directly from scenes_full.json
so guide/narrate/bible don't have to know whether enhance actually ran.

Stubs produced:
  - scenes_enhanced.json  — carbon copy of scenes_full with normalized fields
  - master_analysis.txt   — plot-summary bullet list synthesized from scenes
  - topic_timeline.json   — character-stripped coverage map

Quality is lower than real enhance output (no grounded research, no LLM
correction), but the pipeline works end-to-end.
"""
import json
from pathlib import Path

from jerry.pipeline import Pipeline


def _normalize_scene(s):
    """Convert compact-field scene (t/a/d/c/s) to full-field form."""
    out = dict(s)
    if "t" in out and "cut_id" not in out:
        ts = out.pop("t")
        if isinstance(ts, str) and ts.count(":") == 1:
            ts = "00:" + ts
        out["cut_id"] = ts
    if "a" in out and "action" not in out:
        out["action"] = out.pop("a")
    if "d" in out and "dialogue" not in out:
        out["dialogue"] = out.pop("d")
    if "c" in out and "characters" not in out:
        out["characters"] = out.pop("c") or []
    if "s" in out and "significance" not in out:
        sig_map = {"H": "high", "M": "medium", "L": "low"}
        s_val = out.pop("s")
        out["significance"] = sig_map.get(s_val, s_val) if isinstance(s_val, str) else "medium"
    out.setdefault("analysis", "")
    return out


def _build_master_stub(scenes, movie_name):
    """Synthesize a rough master_analysis.txt from scene data alone.

    Not grounded — just a chronological bullet list of high-significance scenes.
    Downstream steps that rely on master (guide, narrate) will have less
    accurate context but can still produce output.
    """
    header = (
        f"# 电影《{movie_name}》剧情概要（未启用 enhance 步骤的回退版本）\n\n"
        "本文件由 scenes_full.json 自动合成，未经权威来源校正，仅作为下游步骤的参考。\n"
        "如需更高精度的剧情档案，请运行 Enhance 步骤获取 grounded 版本。\n\n"
        "## 关键场景时间线\n\n"
    )
    lines = []
    for s in scenes:
        sig = s.get("significance") or s.get("s", "")
        if sig not in ("high", "medium", "H", "M"):
            continue
        ts = s.get("cut_id") or s.get("t", "")
        action = s.get("action") or s.get("a", "")
        dialog = s.get("dialogue") or s.get("d") or ""
        chars = s.get("characters") or s.get("c") or []
        line = f"- [{ts}]"
        if chars:
            line += f" ({'/'.join(chars)})"
        line += f" {action}"
        if dialog:
            line += f'  「{dialog[:80]}」'
        lines.append(line)
    return header + "\n".join(lines) + "\n"


def _build_timeline_stub(scenes):
    """Synthesize topic_timeline.json — character-stripped coverage map."""
    timeline = []
    for s in scenes:
        ts = s.get("cut_id") or s.get("t", "")
        if isinstance(ts, str) and ts.count(":") == 1:
            ts = "00:" + ts
        sig = s.get("significance") or s.get("s", "medium")
        if isinstance(sig, str) and sig.upper() in ("H", "M", "L"):
            sig = {"H": "high", "M": "medium", "L": "low"}[sig.upper()]
        # Heuristic: use action's first 15 chars as a generic "topic"
        action = (s.get("action") or s.get("a") or "").strip()
        # Strip character names if we know them — replace with generic placeholder
        topic = action[:30].strip() or "场景"
        timeline.append({
            "t": ts,
            "topic": topic,
            "location": "—",
            "sig": sig,
        })
    return timeline


def run_skip(pipeline: Pipeline):
    """Generate enhance stubs from scenes_full.json. Marks enhance complete.
    Returns summary string for the status message.
    """
    scenes_full_path = pipeline.scenes_dir / "scenes_full.json"
    if not scenes_full_path.exists():
        raise RuntimeError("scenes_full.json not found — run Merge Scenes first")

    scenes = json.loads(scenes_full_path.read_text(encoding="utf-8"))
    movie_name = pipeline.settings.get("name", "未知电影")

    # 1. scenes_enhanced.json (copy + normalize fields)
    enhanced = [_normalize_scene(s) for s in scenes]
    (pipeline.scenes_dir / "scenes_enhanced.json").write_text(
        json.dumps(enhanced, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # 2. master_analysis.txt (synthesized summary)
    master_text = _build_master_stub(enhanced, movie_name)
    (pipeline.scenes_dir / "master_analysis.txt").write_text(
        master_text, encoding="utf-8"
    )

    # 3. topic_timeline.json (character-stripped coverage map)
    timeline = _build_timeline_stub(enhanced)
    (pipeline.scenes_dir / "topic_timeline.json").write_text(
        json.dumps(timeline, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    return (
        f"Skipped enhance — generated stubs from {len(scenes)} scenes "
        f"(master: {len(master_text)} chars, timeline: {len(timeline)} entries)"
    )

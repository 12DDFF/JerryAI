"""Build Story Bible incrementally — processes scenes chunk by chunk, updating with each."""
import json
from jerry.pipeline import Pipeline
from jerry import llm


def _merge_preserve(old, new):
    """Merge `new` bible into `old`, preserving any entries (characters,
    story_arcs, emotional_beats, mysteries) that `new` silently dropped.

    The LLM is asked to output the full merged bible each time, but sometimes
    forgets earlier-introduced characters when a later chunk's prompt is
    heavy. Without this guard, characters from earlier acts vanish from the
    final output. Matching is by `name` for characters, `title`/`name` for
    other lists; unnamed items are always kept in the new version.
    """
    if not isinstance(old, dict) or not isinstance(new, dict):
        return new or old

    def _key(item, *fields):
        for f in fields:
            v = item.get(f) if isinstance(item, dict) else None
            if v:
                return str(v).strip()
        return None

    merged = dict(new)
    for list_field, key_fields in [
        ("characters", ("name",)),
        ("story_arcs", ("title", "name")),
        ("emotional_beats", ("title", "name")),
        ("mysteries", ("name", "title")),
    ]:
        old_list = old.get(list_field) or []
        new_list = new.get(list_field) or []
        if not old_list:
            continue
        seen_keys = set()
        for item in new_list:
            k = _key(item, *key_fields)
            if k:
                seen_keys.add(k)
        # Append old items whose key isn't in new
        preserved = list(new_list)
        for item in old_list:
            k = _key(item, *key_fields)
            if k and k not in seen_keys:
                preserved.append(item)
                seen_keys.add(k)
        merged[list_field] = preserved
    return merged


def compact_chunk_scenes(scenes):
    """Convert a batch of scenes into compact text."""
    lines = []
    for s in scenes:
        sig = s.get("significance", "medium")
        if sig == "low":
            continue
        t = s.get("cut_id") or s.get("t", "?")
        a = (s.get("action") or s.get("a", ""))[:100]
        d = (s.get("dialogue") or s.get("d") or "")[:120]
        chars = ",".join((s.get("characters") or s.get("c") or [])[:3])
        analysis = s.get("analysis", "")
        line = f"[{t}] ({chars}) {a}"
        if d:
            line += f' | "{d}"'
        if analysis:
            line += f" [{analysis}]"
        lines.append(line)
    return "\n".join(lines)


INIT_PROMPT = '''你是影视分析师，正在逐步分析电影《{movie_name}》。

这是影片第一部分的场景（{chunk_label}）：

{scenes}

建立初始 Story Bible。输出 JSON：
{{
  "title": "{movie_name}",
  "story_overview": {{
    "one_line": "基于目前内容的一句话概括",
    "full_summary": "目前剧情概括（100字以上）",
    "core_theme": "初步主题判断",
    "target_audience_hook": "吸引观众的角度"
  }},
  "characters": [
    {{"name":"角色名","role":"protagonist/antagonist/ally/supporting","introduction":"一句话介绍","backstory":"已知背景","motivation":"驱动力","arc":"目前轨迹","key_moments":["HH:MM:SS 描述"],"signature_quotes":["台词"]}}
  ],
  "story_arcs": [
    {{"arc_name":"篇章名","time_range":"HH:MM:SS-HH:MM:SS","summary":"50字以上","emotional_tone":"基调","key_conflict":"冲突","resolution":"解决或'待续'"}}
  ],
  "emotional_beats": [
    {{"time":"HH:MM:SS","emotion":"情感","intensity":8,"key_moment":"描述"}}
  ],
  "mysteries_and_payoffs": [
    {{"mystery":"悬念","planted_at":"HH:MM:SS","resolved_at":"'未揭晓'","explanation":"'待揭晓'"}}
  ]
}}

列出所有已出现的有名字的角色，不要只写主角。只输出JSON。'''


UPDATE_PROMPT = '''你是影视分析师，正在逐步分析电影《{movie_name}》。

当前 Story Bible：
{current_bible}

新看到的场景（{chunk_label}）：
{new_scenes}

更新 Story Bible：
- 添加新角色（不删除已有角色）
- 更新已有角色的 arc、key_moments、quotes
- 如果有新篇章，添加到 story_arcs
- 添加新的 emotional_beats
- 更新 mysteries（悬念揭晓就更新 resolved_at 和 explanation）
- 更新 story_overview

输出完整的更新后 JSON（旧+新合并）。不要缩短已有内容。只输出JSON。'''


FINALIZE_PROMPT = '''你是影视分析师，刚逐步看完电影《{movie_name}》全片。

最终 Story Bible：
{current_bible}

做最终完善：
1. full_summary 完整概括全片（至少200字）
2. 所有角色 arc 写到结局
3. 所有 mysteries 标记揭晓状态
4. 添加 narration_strategy：{{"opening_hook":"...","act_structure":"...","pacing_notes":"...","ending_strategy":"..."}}
5. emotional_beats 至少 10 个
6. story_arcs 至少 4 个
7. target_audience_hook 要具体

输出完整最终版 JSON。只输出JSON。'''


def run(pipeline: Pipeline):
    step = "bible"
    try:
        pipeline.start_step(step)

        # Use enhanced scenes if available, fall back to raw merged scenes
        scenes_path = pipeline.scenes_dir / "scenes_enhanced.json"
        if not scenes_path.exists():
            scenes_path = pipeline.scenes_dir / "scenes_full.json"
        if not scenes_path.exists():
            pipeline.fail_step(step, "No scenes file found (scenes_enhanced.json or scenes_full.json)")
            return

        with open(scenes_path, "r", encoding="utf-8") as f:
            all_scenes = json.load(f)

        out_path = pipeline.narration_dir / "story_bible.json"

        if out_path.exists() and out_path.stat().st_size > 2000:
            with open(out_path, "r", encoding="utf-8") as f:
                bible = json.load(f)
            n_chars = len(bible.get("characters", []))
            n_arcs = len(bible.get("story_arcs", []))
            one_line = bible.get("story_overview", {}).get("one_line", "?")
            pipeline.complete_step(step, summary=f"{n_chars} characters, {n_arcs} arcs — {one_line}")
            return

        movie_name = pipeline.settings.get("name", "未知电影")

        # Group scenes by chunk
        chunks = {}
        for s in all_scenes:
            c = s.get("chunk", 1)
            chunks.setdefault(c, []).append(s)
        chunk_ids = sorted(chunks.keys())
        total_chunks = len(chunk_ids)

        bible = None

        for i, cid in enumerate(chunk_ids):
            chunk_scenes = chunks[cid]
            scenes_text = compact_chunk_scenes(chunk_scenes)
            chunk_label = f"第{i+1}/{total_chunks}段，{len(chunk_scenes)}个场景"

            if bible is None:
                # First chunk: initialize
                pipeline.progress_step(
                    step, int((i / (total_chunks + 1)) * 90) + 5,
                    f"Chunk {cid}: initializing Bible ({len(chunk_scenes)} scenes)..."
                )
                prompt = INIT_PROMPT.format(
                    movie_name=movie_name, chunk_label=chunk_label, scenes=scenes_text
                )
            else:
                # Subsequent chunks: update
                pipeline.progress_step(
                    step, int((i / (total_chunks + 1)) * 90) + 5,
                    f"Chunk {cid}: updating Bible with {len(chunk_scenes)} new scenes..."
                )
                prompt = UPDATE_PROMPT.format(
                    movie_name=movie_name,
                    chunk_label=chunk_label,
                    current_bible=json.dumps(bible, ensure_ascii=False),
                    new_scenes=scenes_text,
                )

            raw = llm.call_gemini_text(prompt, temperature=0.3)
            result, err = llm.parse_json(raw)

            if result is None:
                if bible is None:
                    pipeline.fail_step(step, f"Chunk {cid} init failed: {err}")
                    return
                pipeline.progress_step(
                    step, int((i / (total_chunks + 1)) * 90) + 5,
                    f"Chunk {cid} update parse failed, keeping previous version"
                )
            else:
                # Shrink guard: LLM sometimes silently drops characters / arcs
                # when asked to rewrite the whole bible. If the new version has
                # fewer of either, merge the missing entries back by name
                # rather than accepting the reduction.
                bible = _merge_preserve(bible, result)
                n = len(bible.get("characters", []))
                pipeline.progress_step(
                    step, int(((i + 1) / (total_chunks + 1)) * 90) + 5,
                    f"After chunk {cid}: {n} characters"
                )

        # Finalize
        pipeline.progress_step(step, 92, "Finalizing Bible...")
        prompt = FINALIZE_PROMPT.format(
            movie_name=movie_name,
            current_bible=json.dumps(bible, ensure_ascii=False),
        )
        raw = llm.call_gemini_text(prompt, temperature=0.3)
        result, err = llm.parse_json(raw)
        if result is not None:
            bible = result

        # Save
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(bible, f, ensure_ascii=False, indent=2)

        n_chars = len(bible.get("characters", []))
        n_arcs = len(bible.get("story_arcs", []))
        n_beats = len(bible.get("emotional_beats", []))
        one_line = bible.get("story_overview", {}).get("one_line", "?")

        pipeline.complete_step(
            step,
            summary=f"{n_chars} characters, {n_arcs} arcs, {n_beats} beats — {one_line}",
        )

    except Exception as exc:
        pipeline.fail_step(step, str(exc))

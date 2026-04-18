"""Build Narration Guide — the planning layer between master_analysis and narrate.

Philosophy (Phase 1):
- Source of truth: master_analysis.txt (grounded web-search plot).
- Guide plans WHERE narration should speak, not WHAT to say exhaustively.
- Output fields are all consumed by narrate.py: act structure + key_beats +
  silent_moments + reveals_to_protect.
- target_minutes per act = how long the VIDEO plays in this act, NOT how much
  narration to write. Narration is sparse (~2 sentences per video minute).

Time-range grounding:
- master_analysis.txt is prose without timestamps, so the LLM would hallucinate
  act time_ranges (e.g. believe a 2h14m film ends at 01:30:00).
- We inject the actual movie start/end timestamps + a compact outline of
  high-significance scenes (with real timestamps) so time_range outputs match
  the real footage. Without this, the final act's narration gets positioned
  before the actual ending plays, and the last 40 minutes of the movie ends up
  with no narration at all.
"""
import json

from jerry.pipeline import Pipeline
from jerry import llm


def _to_sec(ts):
    """Parse HH:MM:SS or MM:SS to seconds. Returns None on failure."""
    if not isinstance(ts, str):
        return None
    parts = ts.strip().split(":")
    try:
        if len(parts) == 2:
            return int(parts[0]) * 60 + float(parts[1])
        if len(parts) == 3:
            return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
    except ValueError:
        return None
    return None


def _fmt_hms(sec):
    """Format seconds as HH:MM:SS."""
    sec = int(sec)
    return f"{sec // 3600:02d}:{(sec % 3600) // 60:02d}:{sec % 60:02d}"


def _build_time_anchor_block(scenes_dir):
    """Build a real-timestamp outline + duration string for the guide prompt.

    Reads scenes_enhanced.json (preferred, has richer fields) or falls back to
    topic_timeline.json. Returns a tuple (duration_str, outline_str) where:
      - duration_str: "HH:MM:SS" of the last grounded scene, or "" if unknown
      - outline_str: ~30-50 line markdown listing key high-significance
        scenes with real timestamps, so the LLM anchors its acts in reality.
    """
    enhanced_path = scenes_dir / "scenes_enhanced.json"
    timeline_path = scenes_dir / "topic_timeline.json"

    scenes = None
    if enhanced_path.exists():
        try:
            scenes = json.loads(enhanced_path.read_text(encoding="utf-8"))
        except Exception:
            scenes = None
    if not scenes and timeline_path.exists():
        try:
            scenes = json.loads(timeline_path.read_text(encoding="utf-8"))
        except Exception:
            scenes = None
    if not scenes:
        return "", ""

    # Normalize: extract (sec, ts_str, topic, sig) tuples.
    rows = []
    for s in scenes:
        ts = s.get("cut_id") or s.get("t") or ""
        sec = _to_sec(ts)
        if sec is None:
            continue
        sig = s.get("significance") or s.get("sig") or "medium"
        # Prefer action (enhanced) then topic (timeline stub).
        topic = (
            s.get("action")
            or s.get("a")
            or s.get("topic")
            or ""
        )
        # Trim & sanitize: strip very long actions, keep first clause.
        topic = str(topic).strip().split("。")[0][:60]
        rows.append((sec, ts, topic, sig))

    if not rows:
        return "", ""

    rows.sort(key=lambda r: r[0])
    first_ts = rows[0][1]
    last_ts = rows[-1][1]
    total_duration = _fmt_hms(rows[-1][0])

    # Sample up to ~40 high/medium-significance anchors, evenly spaced so the
    # LLM sees coverage from start to finish (critical — forces it to notice
    # the real ending timestamp instead of guessing).
    sig_rank = {"high": 3, "H": 3, "medium": 2, "M": 2, "low": 1, "L": 1}
    priority = sorted(
        rows, key=lambda r: (sig_rank.get(r[3], 1), r[0]), reverse=True
    )
    # Always include first and last scene so the duration is obvious.
    chosen = {rows[0][0], rows[-1][0]}
    picks = [rows[0], rows[-1]]
    for r in priority:
        if r[0] in chosen:
            continue
        picks.append(r)
        chosen.add(r[0])
        if len(picks) >= 40:
            break
    picks.sort(key=lambda r: r[0])

    lines = [
        f"电影实际时长：**{first_ts} → {last_ts}**（约 {total_duration}）",
        "",
        "以下是原片关键时间锚点（真实时间戳，来自已校对的场景分析）：",
    ]
    for _, ts, topic, _ in picks:
        lines.append(f"- [{ts}] {topic}")
    return total_duration, "\n".join(lines)


GUIDE_PROMPT = '''你是《{movie_name}》"一口气看完"解说视频的剪辑顾问。

你的任务不是写解说稿，而是**规划解说该在哪些时间点开口、哪些时间点闭嘴**。

==========================================================
=== 【唯一事实来源】电影权威剧情档案 ===
==========================================================
{master_analysis}

==========================================================
=== 【原片真实时间轴】（时间戳必须以此为准，不要凭记忆估算）===
==========================================================
{time_anchor_block}

**硬性要求**：
- 所有 acts 的 time_range 必须覆盖**整部电影**，从第一个锚点到最后一个锚点，不得遗漏。
- 最后一幕的 time_range 结束时刻必须等于或接近 **电影实际时长的最后时间戳**。
- 不允许最后一幕在电影实际结尾之前就结束——如果最后一幕结束时刻 < 实际最后时间戳，电影结尾的画面就没有解说覆盖。
- 不允许凭"一般电影多长"的训练记忆来估算时间轴。以上面列出的真实时间戳为唯一依据。

==========================================================
=== 【关键概念区分】time_range vs target_minutes（最容易搞错）===
==========================================================

这两个字段度量的是**完全不同的轴**，千万不要混淆：

1. **time_range = 原片时间窗口**（以上面【原片真实时间轴】的锚点为唯一依据）
   - 这是本幕在**原片全长**里对应的哪一段（原片可能是 1 小时、2 小时、3 小时，严格按锚点为准）
   - time_range 的起点和终点必须是上方锚点里列出的时间戳格式
   - 第一幕 time_range 的起点 = 锚点里最早的时间戳
   - 最后一幕 time_range 的终点 = 锚点里最晚的时间戳

2. **target_minutes = 最终视频里这一幕播放多少分钟**（所有 act 之和 = {target_minutes}）
   - 这是最终剪辑出来的"一口气看完"视频里这一幕占几分钟
   - 最终视频一共 {target_minutes} 分钟，因为原片被大量剪掉空镜、对话、无关镜头
   - 原片的一段较长原始素材，在最终视频里可能被压缩成几分钟的 target_minutes

**自查**（两个轴分别验证）：
- 所有 time_range 的**跨度总和**应该接近**原片实际总长度**（参见上方锚点首末时间差）
- 所有 target_minutes **数值之和**必须等于 {target_minutes}
- 如果这两个总和**恰好相等**或者都等于 {target_minutes} ——**错了**，你把两个轴搞混了

❌ 典型错误：time_range 总跨度被压缩到等于 {target_minutes} 分钟
  → 原因：无意识地按 target_minutes 的节奏去分配原片时间
  → 后果：原片后半部分落在所有 time_range 之外，结尾无解说覆盖

✅ 正确做法：
  - time_range 严格按上方【原片真实时间轴】的首末锚点来界定总跨度
  - target_minutes 独立分配，按每幕在最终视频里的戏剧比重，总和 = {target_minutes}
  - 这两个字段之间**没有等量关系**，不要互相牵制

==========================================================
=== 核心理念 ===
==========================================================
这是一个"让画面自己说话"的解说视频。原片一段镜头可以连续播放几分钟没有任何解说。解说只在观众**真的需要**理解时开口。

本视频是**有架构的散文**，不是流水账。你要先确定整部视频的**主题支柱**，再规划每一幕的开口闭嘴节奏：

1. **thesis（主题）**：用一句**普世人生命题**（不是剧情梗概）把整部电影的内核讲透。≤20 字，不许出现人名、片名、地名。这句话会在开场、高潮、结尾各回响一次。
2. **motif（母题）**：从剧情档案里挑一个**贯穿全片的物件/仪式/动作**（例如某道具、某习惯、某场景），解说要在 3 次以上以它为纽带。
3. **coda_question（收尾问题）**：最后一幕末尾抛给观众的反思问题（≤30 字），把 thesis 兑现成一个观众要带走的追问。不是总结，不是评价。

你的规划输出三类时间点：
- **key_beats**：解说应该开口的时间点（三种情形之一：铺垫/解释/回味）
- **silent_moments**：解说必须闭嘴的时间点（动作/情感高潮/揭秘/对话感情戏）——这些是**编辑器的硬约束**，不是建议
- **reveals_to_protect**：剧情反转和身份揭秘——解说不能在时间点之前透露这些

==========================================================
=== 输出 JSON 格式 ===
==========================================================

```json
{{
  "video_title": "吸引人的中文视频标题",
  "total_video_minutes": {target_minutes},
  "thesis": "≤20字的普世人生命题，不含人名片名地名",
  "motif": "≤10字的贯穿全片的物件/仪式/动作",
  "coda_question": "≤30字的反思问题，把 thesis 兑现成观众带走的追问",

  "acts": [
    {{
      "act_number": 1,
      "act_name": "本幕名称",
      "time_range": "HH:MM:SS - HH:MM:SS",
      "target_minutes": 8,
      "purpose": "本幕在整部电影中的叙事作用（一句话）",

      "key_beats": [
        {{
          "time": "HH:MM:SS",
          "type": "setup",
          "note": "新角色出场，需要一句话介绍这是谁、和主角什么关系"
        }},
        {{
          "time": "HH:MM:SS",
          "type": "motive",
          "note": "画面看不出他为什么要这么做，解说补一句动机"
        }},
        {{
          "time": "HH:MM:SS",
          "type": "reflection",
          "note": "刚刚发生了关键事件，解说点一句它的分量"
        }}
      ],

      "silent_moments": [
        {{
          "time": "HH:MM:SS",
          "duration_sec": 12,
          "type": "action",
          "reason": "一句话说明这一刻为何必须静音（动作戏/情感/揭秘/对白）"
        }}
      ],

      "reveals_to_protect": [
        "揭秘内容描述（严禁在本幕这个时间点之前的解说中提及）"
      ]
    }}
  ]
}}
```

==========================================================
=== 规划规则 ===
==========================================================

**acts 结构**
- 4-6 幕（按剧情自然分段，不要平均切分）
- 每幕 time_range 必须是**原片时间**（不是解说时间），严格参照上方【原片真实时间轴】
- 第一幕 time_range 起点 = 原片第一个锚点的时间
- 最后一幕 time_range 结束点 = 原片最后一个锚点的时间（绝不能比它早）
- 相邻两幕的 time_range 必须**首尾相接**（前一幕的结束 = 后一幕的开始），**不能有空档**
- 所有 acts 的 target_minutes 总和必须等于 {target_minutes}
- target_minutes 代表这一幕在最终视频中占多少分钟（决定了解说密度）

**key_beats**（密度 ≥ 每 2 分钟原片时长 1 条，最少 8 条/幕，上限 20 条）
- type 只能是：`setup`（新角色/场景/时间跳跃）、`motive`（动机不明显时补因果）、`reflection`（关键事件之后的回味）
- 每个 beat 必须绑定一个原片时间戳
- **每个独立的戏剧瞬间单独成一条 beat，禁止打包**：身份揭露、第一次杀人、真相暴露、关键台词、转折点、爽点、反应镜头——每一个都是独立的 beat，不能压缩成连句式描述。
  - ❌ 错误：`motive: [主角]揭露身份后枪决[反派]，解说其审判式杀戮` —— 把"揭露身份"（爽点）和"枪决"（动作）两个独立瞬间压成一条
  - ✅ 正确（拆成三条）：
    - `setup: [主角]平静自报家门，向同席角色揭露身份（爽点）`
    - `motive: 解释[主角]为何不一击毙命，而选择审判式枪决`
    - `reflection: 枪声后[追捕者]登场，宿敌关系首次建立`
- 不要为了"覆盖剧情"而编造 beat——原片自己能让观众看懂的地方，就不加 beat。但凡是爽点/揭秘/情感转折，**必须单独成 beat**。

- **note 的硬性规则：只描述 beat 时间戳**当下**发生的事**。绝对禁止：
  - 引用发生在本 beat 时间戳**之前**的事件（用"往事"、"之前"、"曾经"、"当年"这类措辞引入——下游 narrate 会把它写成已发生的剧透）
  - 引用发生在本 beat 时间戳**之后**的事件（用"即将"、"后来"、"之后会"、"为后面埋下伏笔"这类措辞——narrate 会当成伏笔写出来，提前透露剧情）
  - 特别危险：把**未来发生的事**写成**当下已经发生的事**。例如一条 beat 位于某角色刚登场的时间点，但实际上冲突的关键事件（受伤/被杀/真相揭露）发生在更晚的时间——note 里**绝对不能**把那件更晚的事写成"往事"、"此前的"、"不久前的"这类说法（把未来事件写成了已发生）。
  - ❌ 错误示例（note 里包含了发生在本 beat 时间戳之后的事件，会被 narrate 当成既成事实写出来）：
    - `[X 时间戳] setup: [某角色]登场，点出[主角]对其所做的往事` —— 若那件"往事"实际上发生在更晚的时间戳，就是**提前剧透**
    - `[X 时间戳] setup: 关键物件交接，为后续剧情转折埋下伏笔` —— "埋下伏笔"引导 narrate 预告后面的剧情
  - ✅ 正确示例（note 只描述这一刻在原片画面上**正在**发生的事）：
    - `[X 时间戳] setup: [某角色]追到现场，第一次看见[主角]` —— 只写此刻画面上看得到的事
    - `[Y 时间戳] setup: [某角色]交付一件重要物件` —— 只写此刻发生的事，不预告后面
  - 判断方法：写完 note 后问自己——"note 里提到的每一件事，是不是在 beat 时间戳这一秒（或紧邻的几秒）里就在画面上发生？"如果有任何一件是**更早或更晚**发生的，删掉那一部分。

**silent_moments**（每幕 2-5 个，宁少勿滥——每个都必须是真正该静音的强戏剧瞬间）
- `type` 必须是下列之一：
  - `action`：动作戏/打斗/枪战/追逐
  - `emotion`：情感高潮（哭戏/告别/死亡/绝望/释然）
  - `reveal`：揭秘瞬间（身份暴露/真相大白/关键回忆闪回）
  - `dialogue`：对话感情戏（角色的表情或原声台词本身就是戏）
- `duration_sec` 必须在 **8–20** 之间（默认 10–12）。这是编辑器会从原片切出的静音片段时长，太短没有感染力，太长让视频拖沓。
- `time` 必须落在本幕 time_range 内，且不得与 key_beats 的时间戳冲突（key_beat = 开口，silent_moment = 闭嘴，不能同一时刻既开口又闭嘴）。
- **这些时刻是编辑器的硬约束**：解说文本会在这些时间点留空，编辑器会从原片切入对应时长的静音片段（原声满音量，无解说配音）。因此必须是真正能独立成戏的瞬间。

**reveals_to_protect**（整部电影所有反转/揭秘，按**揭秘时间点**归入对应的 act）

**关键区分（最容易错的地方）**：
reveal 所在的 act = **观众在银幕上第一次知道真相的那一幕**
≠ 这件事第一次被提到的那一幕
≠ 这件事第一次被设置埋下伏笔的那一幕

**具体例子（通用模式）**：

✅ 正确：
- "某角色的真实身份是另一个人" → 归入观众**在银幕上看到真相**的那一幕（例如通过照片、物件、言语揭露的那一幕）
- "某个关键信息其实是假的" → 归入角色**亲口承认／真相被揭示**的那一幕，**不是** 这个信息第一次被提出的那一幕
- "某个不起眼的角色其实是主角／真凶" → 归入这个角色**暴露身份**的那一刻

❌ 错误：
- 把"信息是假的"放进信息第一次被提出的那一幕（那只是**话题出现**的地方，观众此时还不知道是假的）
- 把"A 的真实身份是 B"放进 B 还没出场或还没暴露的那一幕

**判断每个 reveal 的方法**：问自己一个问题——
"这个真相在银幕上的哪一刻被观众看到／听到／明白？那一刻属于哪一幕？"
reveal 就归入那一幕。

**这些 reveals 在它们所在的 act 之前的解说里，绝对不能被提及、不能被暗示、不能被剧透。**

==========================================================
=== 输出要求 ===
==========================================================
- 全部中文
- 时间戳用 HH:MM:SS 格式
- 只输出 JSON，不加任何 markdown 标记或额外文字
- 所有 acts 的 target_minutes 总和必须等于 {target_minutes}'''


def run(pipeline: Pipeline):
    """Build Narration Guide from master_analysis via LLM."""
    step = "guide"
    try:
        pipeline.start_step(step)

        # Read master_analysis (the grounded truth) instead of bible.
        master_path = pipeline.scenes_dir / "master_analysis.txt"
        if not master_path.exists():
            pipeline.fail_step(
                step,
                "master_analysis.txt not found — run the Enhance step first",
            )
            return

        with open(master_path, "r", encoding="utf-8") as f:
            master_analysis = f.read()

        target_minutes = pipeline.settings["target_minutes"]
        movie_name = pipeline.settings["name"]

        out_path = pipeline.narration_dir / "narration_guide.json"

        # Skip if already exists
        if out_path.exists() and out_path.stat().st_size > 500:
            with open(out_path, "r", encoding="utf-8") as f:
                guide = json.load(f)
            n_acts = len(guide.get("acts", []))
            total_min = sum(a.get("target_minutes", 0) for a in guide.get("acts", []))
            title = guide.get("video_title", "?")
            pipeline.complete_step(
                step,
                summary=f"{n_acts} acts, {total_min} min -- {title}",
            )
            return

        # Build real-timestamp anchor block from enhanced scenes / timeline.
        # Without this the LLM hallucinates time ranges (e.g. assumes a 2h film
        # ends at 01:30:00) and the final act's narration lands before the real
        # ending plays.
        actual_duration, time_anchor_block = _build_time_anchor_block(
            pipeline.scenes_dir
        )
        if not time_anchor_block:
            time_anchor_block = (
                "（未找到已校对的场景时间轴，请根据剧情档案合理估算时长，"
                "但记住大多数商业电影在 1.5-2.5 小时之间）"
            )

        pipeline.progress_step(
            step, 20,
            f"Planning guide from master_analysis ({len(master_analysis)} chars, "
            f"actual movie duration={actual_duration or 'unknown'})...",
        )

        prompt = GUIDE_PROMPT.format(
            movie_name=movie_name,
            master_analysis=master_analysis,
            target_minutes=target_minutes,
            time_anchor_block=time_anchor_block,
        )

        # Use Gemini 2.5 Pro — the guide needs to read the time_anchor_block
        # carefully and place beats at REAL scene timestamps (not round numbers
        # like 00:20, 00:40). DeepSeek via OpenRouter rounded aggressively and
        # fabricated beat times; Gemini Pro respects the anchor data.
        raw = llm.call_gemini_text(prompt, temperature=0.4, model="gemini-2.5-pro")

        pipeline.progress_step(step, 80, f"Got {len(raw)} chars, parsing...")

        guide, parse_err = llm.parse_json(raw)
        if guide is None:
            pipeline.fail_step(
                step, f"Failed to parse guide JSON ({len(raw)} chars) — {parse_err}"
            )
            return

        # Normalize top-level architectural fields. The LLM sometimes omits
        # these under pressure; keep pipeline flowing with empty strings rather
        # than KeyError'ing. Narrate will no-op the missing-thesis callback
        # rules when these are blank.
        guide.setdefault("thesis", "")
        guide.setdefault("motif", "")
        guide.setdefault("coda_question", "")

        # Normalize / validate: each act should have the expected structure.
        # Missing fields get safe defaults so narrate doesn't KeyError.
        valid_silent_types = {"action", "emotion", "reveal", "dialogue"}
        for act in guide.get("acts", []):
            act.setdefault("key_beats", [])
            act.setdefault("silent_moments", [])
            act.setdefault("reveals_to_protect", [])
            act.setdefault("purpose", "")
            act.setdefault("target_minutes", 0)
            act.setdefault("time_range", "")
            act.setdefault("act_name", "")

            # Normalize silent_moments — the editor reads duration_sec and
            # type as contracts. Coerce out-of-range durations into bounds
            # so bad LLM output can't explode the final timing.
            for sm in act["silent_moments"]:
                raw_dur = sm.get("duration_sec", 10)
                try:
                    dur = int(raw_dur)
                except (TypeError, ValueError):
                    dur = 10
                sm["duration_sec"] = max(8, min(20, dur))
                sm_type = str(sm.get("type", "emotion")).lower().strip()
                if sm_type not in valid_silent_types:
                    sm_type = "emotion"
                sm["type"] = sm_type
                sm.setdefault("reason", "")

        # Coverage guard: force the last act's time_range to reach the real
        # movie end, even if the LLM cut it short. Without this the final
        # act's narration plays before the actual ending scenes are on screen,
        # and the last minutes of the movie have no narration at all.
        acts = guide.get("acts", [])
        if acts and actual_duration:
            last_act = acts[-1]
            last_range = str(last_act.get("time_range", ""))
            # Parse end time from "HH:MM:SS - HH:MM:SS"
            parts = [p.strip() for p in last_range.split("-")]
            end_sec = _to_sec(parts[1]) if len(parts) == 2 else None
            real_end_sec = _to_sec(actual_duration)
            if end_sec is not None and real_end_sec is not None:
                # Allow up to 30s slack; anything earlier than that leaves the
                # ending uncovered.
                if real_end_sec - end_sec > 30:
                    start_str = parts[0] if len(parts) == 2 else "00:00:00"
                    last_act["time_range"] = f"{start_str} - {actual_duration}"
                    last_act["_coverage_patched"] = True

        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(guide, f, ensure_ascii=False, indent=2)

        n_acts = len(guide.get("acts", []))
        total_min = sum(a.get("target_minutes", 0) for a in guide.get("acts", []))
        total_beats = sum(len(a.get("key_beats", [])) for a in guide.get("acts", []))
        total_silent = sum(len(a.get("silent_moments", [])) for a in guide.get("acts", []))
        title = guide.get("video_title", "?")

        pipeline.complete_step(
            step,
            summary=(
                f"{n_acts} acts, {total_min} min, "
                f"{total_beats} key beats, {total_silent} silent moments -- {title}"
            ),
        )

    except Exception as exc:
        pipeline.fail_step(step, str(exc))

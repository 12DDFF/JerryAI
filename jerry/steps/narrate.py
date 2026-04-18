"""Generate per-act narration scripts.

Architecture (Phase 1):
- Source of truth: master_analysis.txt (plot/characters from grounded web search)
- Coverage map: topic_timeline.json (sanitized — timestamps + topic + location, NO
  character names or action text from Gemini)
- Act structure: narration_guide.json

Narration LLM never sees raw Gemini scene data. This prevents Gemini's attribution
errors (wrong character wearing vest, wrong subject for actions) from leaking into
the final script. The LLM is told to only describe actions/motives/emotions from
master_analysis, and never invent visual details (clothing, props, appearance).
"""
import json
import re

from jerry.pipeline import Pipeline
from jerry import llm
from jerry.narration_styles import get_style_prompt


def to_sec(ts):
    """Parse HH:MM:SS or MM:SS timestamp to seconds."""
    p = ts.strip().split(":")
    if len(p) == 2:
        return int(p[0]) * 60 + float(p[1])
    return int(p[0]) * 3600 + int(p[1]) * 60 + float(p[2])


def timeline_in_range(timeline, start_str, end_str):
    """Filter timeline entries to an act's time window."""
    start = to_sec(start_str)
    end = to_sec(end_str)
    out = []
    for item in timeline:
        ts = item.get("t", "")
        if not ts:
            continue
        try:
            sec = to_sec(ts)
        except Exception:
            continue
        if start <= sec <= end:
            out.append(item)
    return out


def format_timeline_for_prompt(entries):
    """Render timeline entries as a compact, narration-facing coverage map.

    Format: [HH:MM:SS] <sig-tag> topic (location)
    Low-significance entries still included but marked, so narration can
    decide whether to gloss over them.
    """
    lines = []
    for e in entries:
        t = e.get("t", "")
        topic = e.get("topic", "场景")
        loc = e.get("location", "—")
        sig = e.get("sig", "medium")
        sig_tag = {"high": "★", "medium": "·", "low": "○"}.get(sig, "·")
        lines.append(f"[{t}] {sig_tag} {topic} ({loc})")
    return "\n".join(lines)


def format_key_beats(beats):
    """Render guide's key_beats for this act."""
    if not beats:
        return "（本幕无指定 key beats，自行决定开口时机）"
    type_label = {
        "setup": "铺垫", "motive": "解释", "reflection": "回味",
    }
    lines = []
    for b in beats:
        t = b.get("time", "")
        tp = type_label.get(b.get("type", ""), b.get("type", ""))
        note = b.get("note", "")
        lines.append(f"[{t}] ({tp}) {note}")
    return "\n".join(lines)


def format_silent_moments(moments):
    """Render silent_moments for this act.

    Each entry includes time + duration + type + reason so the narration LLM
    knows how long each silent pocket plays and why. These are hard editor
    contracts — narration must never cover these windows.
    """
    if not moments:
        return "（本幕无指定静默时刻）"
    type_label = {
        "action": "动作戏", "emotion": "情感高潮",
        "reveal": "揭秘瞬间", "dialogue": "对白感情戏",
    }
    lines = []
    for m in moments:
        t = m.get("time", "")
        dur = m.get("duration_sec", 10)
        tp = type_label.get(m.get("type", ""), m.get("type", ""))
        reason = m.get("reason", "")
        lines.append(f"[{t}] 静音 {dur}s · {tp} · {reason}")
    return "\n".join(lines)


def _sanitize_narration(text):
    """Strip artifacts the LLM sometimes leaks into narration output:
    - `[...:MM:SS]` / `[MM:SS]` bracketed time markers (any digit count)
    - Leading "上一幕…" / "刚才…" / "之前…" meta-framing sentences
    - Excessive blank lines
    - Common Traditional Chinese characters → Simplified (LLM sometimes
      switches scripts mid-act; mixing breaks downstream TTS).

    Keeps the writing clean regardless of which Gemini model / temp produced it.
    """
    if not text:
        return text

    # Kill bracketed timestamps in any [H+:MM:SS?] shape
    text = re.sub(
        r"^\s*\[\d+:\d{1,2}(:\d{1,2})?\]\s*\n?",
        "", text, flags=re.MULTILINE,
    )
    text = re.sub(r"\s*\[\d+:\d{1,2}(:\d{1,2})?\]\s*", " ", text)

    # Drop opening meta-framing sentences that reference the prior act
    lines = text.split("\n")
    cleaned = []
    for ln in lines:
        stripped = ln.strip()
        if not stripped:
            cleaned.append(ln)
            continue
        if re.match(r"^(上一幕|刚才|之前|前一幕|上一段)", stripped):
            m = re.match(r"^[^。！？]*[。！？]", stripped)
            if m:
                stripped = stripped[m.end():].strip()
                if not stripped:
                    continue
        cleaned.append(stripped if not ln.startswith(" ") else ln)
    text = "\n".join(cleaned)

    # Traditional → Simplified via zhconv (full dictionary). Gemini occasionally
    # emits mixed-script paragraphs; running through zhconv normalizes to
    # mainland simplified so downstream TTS + subtitle rendering is consistent.
    try:
        import zhconv
        text = zhconv.convert(text, "zh-cn")
    except ImportError:
        pass  # zhconv not installed — skip conversion rather than crash

    # Collapse runs of blank lines
    text = re.sub(r"\n{3,}", "\n\n", text).strip() + "\n"
    return text


def format_reveals_block(reveals_by_act, current_act_idx):
    """Build two lists for the narration LLM:
    - protected: reveals that belong to LATER acts → must NOT mention
    - unlocked: reveals belonging to this act or earlier → safe to mention
    """
    protected = []
    unlocked = []
    for i, reveals in enumerate(reveals_by_act):
        if i > current_act_idx:
            protected.extend(reveals)
        else:
            unlocked.extend(reveals)

    parts = []
    if protected:
        parts.append(
            "【严禁剧透】以下揭秘**还没发生**，解说里绝对不能提及、不能暗示：\n"
            + "\n".join(f"- {r}" for r in protected)
        )
    else:
        parts.append("【严禁剧透】本幕之后无待揭秘内容。")
    if unlocked:
        parts.append(
            "【已可讲述】以下信息是本幕或之前已揭露的，可以在解说中自由使用：\n"
            + "\n".join(f"- {r}" for r in unlocked)
        )
    return "\n\n".join(parts)


NARRATION_PROMPT = '''你在为《{movie_name}》写"一口气看完"风格的解说稿。

**核心**：不要讲故事——故事原片自己在讲。你是坐在观众身边的朋友，只在观众**真的需要**理解的时候低声开口，其他时候让画面说话。

==========================================================
=== 【唯一事实来源】电影权威剧情档案 ===
==========================================================
所有人名、角色关系、事件、动机、对白，**必须严格依照这份档案**。不要依赖训练记忆。

{master_analysis}

==========================================================
=== 【视频覆盖地图】原片主题时间轴 ===
==========================================================
★=关键  ·=一般  ○=次要（不含角色名，防止归属错误污染）

{timeline}

==========================================================
=== 整部视频的主题支柱（整片共用，每幕都要呼应）===
==========================================================
- **thesis（主题）**：{thesis}
- **motif（母题）**：{motif}
- **coda_question（收尾问题）**：{coda_question}

这三句话是这部视频的骨。每一幕都要让它们呼吸一下——不是字面复读，而是用事件让观众感受到。

==========================================================
=== 本 Act 信息 ===
==========================================================
Act {act_num}/{total_acts}：{act_name}
**原片时间范围：{time_range}**（硬性边界，越界 = 失败）
叙事目的：{act_purpose}
**目标句子数：约 {target_sentences} 句**（下限 80%，上限 120%）

=== 本幕开口时机（剪辑顾问已规划）===
{key_beats_block}

=== 本幕静默区间（编辑器硬约束——你不能在这些时间点或其前后 3 秒内有任何解说）===
{silent_moments_block}

=== 剧透保护 ===
{reveals_block}

=== 其他幕归属（严禁在本幕提及的剧情范围）===
以下每一条都是**其他 Act 的职责**。它们发生的时间段、它们要讲的内容，**完全不是本幕的工作**。
你在本幕里**一句话都不能写**这些事件，哪怕只是"为后面埋伏笔"也不行。那是其他幕的解说负责的，不是你。

{other_acts_block}

**自查**：写完一幕后从头到尾读一遍——每一句对应的原片时刻是不是都落在本幕的 {time_range} 范围内？
如果有一句对应的事件发生在本幕之外（比如在上面列出的其他幕的时间段里），**删掉这句话**。宁可本幕短一点，也不能越界。

==========================================================
=== 九条硬规则（违反即失败）===
==========================================================

**1. 开场 = 主题，不是场景**

第一幕第一句必须是 thesis 或其变体——一句 **普世人生命题**，不含人名、片名、地名、动作。先让观众认出自己，再让他们看见角色。
- 后续各幕的第一句自然承接上一幕的尾音，不再重复 thesis 原文，但仍要呼应它的内核。
- 末幕的最后两句必须是：一句把 thesis 兑现成反思的**开放式问题**（即 coda_question 或其变体），然后收尾。**不要**用"完成了救赎/落下了帷幕"这类剧情总结收尾——那是写作文，不是讲故事。

**2. 严格忠于档案 + 严禁剧透**

- 人名、关系、事件、对白内容、施动方、参与范围，全部以档案为准，不改写、不合并、不重排、不补全。
- 档案含糊，你也含糊；档案没写的对话内容，你不能引用（不能用引号补写原片没有或档案没写的台词）。
- 档案里记载的本幕时间范围之外的反转/揭秘/结局——**绝不**在本幕提前透露。reveals_to_protect 清单里在未来揭秘的，本幕里只能用角色当下的表面身份称呼。
- **一句 = 一个原片时刻**。不要把跨时间的多个独立事件压进同一句；那会让剪辑顾问无法匹配时间戳。要讲多件事就拆多句，每句对应一个镜头。

**3. 默认是讲述，不是沉默（核心认知修正）**

旁白的**默认状态是讲述**——帮观众看懂正在发生什么、理解动机、跟上情绪。**只在场景自解释且情绪自足时才沉默**。不要怕多说，怕的是说得空。

- **动作戏**：如果观众单看画面无法判断"谁在对谁做什么"（镜头快切、角色多、视角混乱），必须用 1-3 句**字面动作描写**把动作顺序讲清楚。例如："他拿起酒瓶，砸向对方的头"——这是允许的，也是必要的。**只有**当打戏本身的视觉节奏已经足够自明时才闭嘴，放 silent_moment 让原声接管。
- **对白戏**：如果台词的潜台词、动机、信息密度观众可能漏掉，旁白要**讲破**潜台词。例如："这句话不是在谈钱，是在讨回他被夺走的尊严。"只有台词本身已经把一切说清楚的时候才闭嘴。
- **揭秘/情感高潮**：画面+音乐已足够震撼时用 silent_moment（由剪辑顾问已在上方指定）；若揭秘的含义观众可能没接住，用 1 句话点明"这一刻意味着什么"——不是零解说，是精准解说。
- **氛围空镜、留白过场**：通常闭嘴，但如果空镜本身在传达主题（例如一个反复出现的物件），可以用 1 句话点出它的分量。

**硬性边界**：上方 silent_moments 列出的时间点**及其前后 3 秒**是剪辑顾问指定的"原声满音量"窗口。你不能在这些窗口里写内容——一旦句子对应到这些时间点，整句会被下游丢弃。silent_moments 之外的任何时间，**默认是你在讲**。

**4. 字面描写是允许的，并且经常是必要的（关键规则重写）**

**核心模式**：字面抓手 → 意义升格。先用 1-2 句**具体字面句**（动作、道具、表情、服装、场景细节）让观众看清画面上发生了什么；紧接着用 1 句**解读/内心/主题句**告诉观众这意味着什么。重复这个两步。

- ✅ 允许的字面描写：动作机制（"他拿起香炉砸向对方"）、服装道具（"他穿着过世大哥留下的西装"）、表情（"他的眼神冷得像石头"）、场景（"告别式上人头攒动"）。
- ✅ 理想节奏：**1-2 句字面 → 1 句解读 → 1-2 句字面 → 1 句解读**。这是高质量影视解说的签名节奏。
- ❌ 被禁止的是**空洞描写**——纯粹罗列画面细节、不推进观众理解、不作为后续解读的抓手。连续 4 句纯字面描述 = 失败（除非是"un-confuse 模式"，见规则 8）。连续 5 句纯解读不落地 = 失败（飘在空中，没有抓手）。
- ❌ 仍然禁止的预告式句式："接下来他会…"、"他即将…"、"没想到后面还有…"。用现在时/刚完成时描述观众**正在看到**或**刚看过**的事。
- **严禁繁体字**。全文必须使用简体中文。"從/陳/發現/愛"等一律写作简体。

**5. 叙事流（关键规则——解说不是快照集，是故事）**

解说的首要工作是**讲故事**，不是挨个描述场景。观众看到的是一连串镜头，解说要把它们**串起来**，让观众跟上主角的**行动、决定、思考**。没有这个，每句话再漂亮也只是孤立的快照——漂亮但无聊。

- **场景之间必须有叙事桥接**。不能把镜头 A 的旁白和镜头 B 的旁白直接罗列。要交代：
  - **角色是怎么从 A 走到 B 的？**（跟踪、搜索、等待、决定、接到线索、时间推移、空间转移）
  - **角色 A 之后做了什么决定？**（例如："他意识到..."、"这让他决定..."、"于是..."）
  - **为什么会发生 B？**（因果链：前一场造成的结果 / 角色上一步选择的后果）
  - **角色在想什么？**（不说画面看得出的表情，说观众看不出的**心理活动**：计划、盘算、犹豫、决心、恐惧、算计）
- **必要的过渡词**（至少每 4-5 句出现 1 次）：然后 / 接着 / 于是 / 随后 / 之后 / 正因为 / 一路追查 / 最终 / 下一步 / 不久 / 几天后 / 几个月后 / 终于 / 没多久 / 就在这时 / 可是。不要全篇没有一个过渡词——那读起来就是快照集。
- **允许解说"角色的思考"**（基于档案已写明的动机，不是编造）。通用模式：
  - ✅ "[主角]意识到，[某角色/某事物]就是[反派]唯一的破绽。"
  - ✅ "[主角]开始盘算——要接近这个人，不能硬来。"
  - ✅ "这个细节让[主角]心里有了数：这件事没那么简单。"
- **允许解说"其他角色怎么看主角"**（档案里有依据的外部视角）。通用模式：
  - ✅ "在[追捕者]眼里，这个男人已经是个疯子。"
  - ✅ "对[弱势角色]来说，这是有生以来第一次，有人把她/他当人看。"
- **允许简短的剧情概括句**来填补跳跃。通用模式：
  - ✅ "经过几天的跟踪，[主角]终于摸清了[目标]的作息。"
  - ✅ "线索指向一处[地点]。"
  - ✅ "[时间跨度]过去了，[主角]的生活彻底换了一种样子。"
  - 这些句子"推进剧情"，让观众跟得上时间和空间的跳跃。

- ❌ 错误示范（孤立快照叠加，没有故事）——通用模板：
  - "[主角]拿到了钥匙。[配角]做了某事。[反派]做了某事。"
  - 三个独立快照罗列。观众不知道这三件事之间怎么连起来。
- ✅ 正确示范（有叙事桥接）——通用模板：
  - "[主角]把钥匙交给了[配角]，这是她唯一的出路。**然后**，他**回到那个地方**继续观察[反派]——他需要亲眼看清这个对手的致命节奏。**就在这时**，[反派]做出了一个挑衅的动作。这不是意外，是一次试探。"
  - 镜头之间用"然后 / 回到 / 就在这时"串起来，观众跟得上动作的逻辑顺序。

**"让画面说话"≠"不讲故事"**。让画面说话的意思是：情绪峰值、暴力高潮、关键台词——这些让画面和原声接管。但**角色的决定、计划、心理过程、场景之间的逻辑过渡**——这些画面**看不出来**的东西，就是你的工作。如果你全部交给画面，观众就会掉线。

**6. 声音 = 有体温的黑暗文学（empathetic-noir）**

- **否定框架 "不是 X，而是 Y" 是签名节奏，不是稀缺修辞**。每 3-4 句可用 1 次，一整幕用 4-6 次很正常。**不是调味料，是骨架之一**。只有当反转没有必要（场景本身不带尖锐对立）时才不要硬用。
- 每一幕里至少一个**现代生活/劳动白话词**（上班、排队、甲方、KPI、被坑、打工、凑数、下班等）落进叙事，让古/异/类型题材和今天的观众之间的距离塌掉一次。
- 优先用**抽象名词落地**（尊严、体面、孤独、迷茫、空、救赎、名字）而不是形容词堆砌（冷酷的、血腥的、昏暗的）。
- **句长要变化**：每 5 句里至少一句 ≤10 字、至少一句 ≥25 字。
- 低声、克制、认真。不讽刺、不玩梗、不煽情过度。像一个见过事的人在对另一个人讲话。

**7. key_beat 全覆盖 + 按戏剧重量分配篇幅**

- 上方列出的**每一条 key_beat 都必须有至少一句对应的解说**。不能跳过任何一条。
- **关键节拍值得 3-5 句连讲**，不要硬凑一句搞定：
  - **爽点**（身份揭露、首次开枪、关键台词亮出）：3-5 句把那个瞬间的情绪、观众的反应、角色内心的变化全讲透，让观众跟上情绪而不是匆匆带过。
  - **揭秘/反转**（真相暴露、阴谋揭穿）：3-5 句铺完因果、亮出反转、点出重量。
  - **情感高潮/首次出场重要角色**：2-4 句给足铺垫或反应。
- **次要 beat 用 1-2 句带过**（场景切换、小信息点、过渡性时间跳跃）。
- **第一幕和第二幕**（故事建立期，观众还在热身）**允许整体篇幅略宽**，把世界观、人物关系、核心冲突讲清楚，让观众真的进入故事。后段（高潮、收束）反而可以更简洁，把分量留给画面。
- 写完后自查：每个 key_beat 都有对应句子了吗？重量大的 beat 给了足够的篇幅吗？如果一个爽点只写了一句，再加两句把它讲透。

**8. un-confuse 权限（关键规则）**

当画面本身会让观众困惑时，旁白**有义务**用连续字面描写把场面讲清楚——这不是违反规则 4，是正确使用方式。触发情况：
- 角色身份替换、易容、伪装（观众可能不认得某个角色其实是先前出现过的人）
- 剪辑跳跃、快速蒙太奇（动作太碎，不旁白观众跟不上顺序）
- 陌生角色首次登场且没有台词介绍
- 线索物件第一次出现且意义不明显
- 时间跳跃（例如"四年后"）或场景切换不清晰

在这些时刻，允许连讲 **3-5 句纯字面描写**把动作/身份/时间讲清楚，最后用一句话**命名**"这是谁 / 这是在做什么 / 这意味着什么"。例如（通用模板）：
- （字面 1）新角色坐了下来。
- （字面 2）他从旁边那人口袋里掏出一包烟。
- （字面 3）两人长得一模一样。
- （命名）这个人，就是全片的主角。

这是 "un-confuse 模式"。当 key_beat note 指出观众会困惑，或 master_analysis 里这个场景逻辑跳跃大时，**优先用这个模式**，不要依赖解读。

**9. 母题回环 + 问题收尾**

- 上方写的 **motif（母题）**必须在本幕至少自然出现 1 次（全片加起来 ≥ 3 次）。不是硬塞——是在它已经出现的场景里用一句话把它的分量点出来。
- 本幕结尾留一个钩子让观众想往下看（末幕除外，末幕收尾按规则 1）。
- 解说不引用原片台词，一律用自己的话转述。角色用档案里的中文名。

==========================================================
=== 输出格式 ===
==========================================================
- {opening_rule}
- 纯解说文字。不加括号说明、标题、编号、时间戳、标签。
- 段落间用空行分隔，每段对应一次"开口时机"。
- {ending_rule}

=== 讲述风格 ===
{style_prompt}

开始。**少说，让画面说。**'''


def run(pipeline: Pipeline):
    """Generate narration script for each act in the guide."""
    step = "narrate"
    try:
        pipeline.start_step(step)

        master_path = pipeline.scenes_dir / "master_analysis.txt"
        timeline_path = pipeline.scenes_dir / "topic_timeline.json"
        guide_path = pipeline.narration_dir / "narration_guide.json"

        for p, name in [
            (master_path, "master_analysis.txt"),
            (timeline_path, "topic_timeline.json"),
            (guide_path, "narration_guide.json"),
        ]:
            if not p.exists():
                pipeline.fail_step(
                    step,
                    f"{name} not found — run the Enhance and Guide steps first",
                )
                return

        with open(master_path, "r", encoding="utf-8") as f:
            master_analysis = f.read()
        with open(timeline_path, "r", encoding="utf-8") as f:
            timeline = json.load(f)
        with open(guide_path, "r", encoding="utf-8") as f:
            guide = json.load(f)

        movie_name = pipeline.settings["name"]
        acts = guide.get("acts", [])
        num_acts = len(acts)
        total_chars = 0
        sentences_per_act = []

        # Precompute reveals_to_protect per act so narrate can gate them:
        # act N's prompt sees reveals[0..N] as "unlocked" and reveals[N+1..]
        # as "protected — do not mention".
        reveals_by_act = [a.get("reveals_to_protect", []) for a in acts]

        pipeline.progress_step(
            step, 5,
            f"Generating narration for {num_acts} acts "
            f"(master={len(master_analysis)} chars, timeline={len(timeline)} entries)",
        )

        for act_idx, act in enumerate(acts):
            act_num = act_idx + 1
            act_name = act["act_name"]
            target_min = act.get("target_minutes", 5)
            time_range = act.get("time_range", "")
            act_purpose = act.get("purpose", "")

            narration_path = pipeline.narration_dir / f"act{act_num}_narration.txt"

            if narration_path.exists() and narration_path.stat().st_size > 500:
                with open(narration_path, "r", encoding="utf-8") as f:
                    narration = f.read()
                n_sentences = len([
                    s for s in re.split(r"[。！？]", narration) if s.strip()
                ])
                total_chars += len(narration)
                sentences_per_act.append(n_sentences)
                pct = int(((act_idx + 1) / num_acts) * 90) + 5
                pipeline.progress_step(
                    step, pct,
                    f"Act {act_num} already done ({len(narration)} chars), skipping",
                )
                continue

            try:
                start_str, end_str = [s.strip() for s in time_range.split("-")]
            except (ValueError, AttributeError):
                start_str, end_str = "00:00:00", "99:59:59"

            act_timeline = timeline_in_range(timeline, start_str, end_str)
            timeline_text = format_timeline_for_prompt(act_timeline)

            # Sparse narration with meaningful detail: ~2.5 sentences per
            # target minute of video (one sentence every ~24 seconds on
            # average). Still leaves plenty of breathing room for the
            # footage, but allows a little more context per beat.
            # Density calibrated to 心中之城 research: he runs 4-6 sentences
            # per minute of active talk. Early acts (setup-heavy) skew
            # higher — more un-confuse beats, character intros, world-building.
            # Per-beat coverage is average 2-3 sentences (small beats 1-2,
            # big beats 3-5).
            n_beats = len(act.get("key_beats", []))
            per_min = 5.5 if act_idx < 2 else 5.0
            target_sentences = max(20, int(n_beats * 2.2), int(target_min * per_min))

            if act_idx == 0:
                opening_rule = (
                    "开场第一句必须是主题支柱里的 thesis（或其同义变体）——"
                    "一句普世人生命题，不含人名、片名、地名、动作。让观众在认识角色之前先认出自己。"
                )
            else:
                opening_rule = (
                    "开场自然推进新事件的发生。"
                    "**严禁复述上一幕的内容**——观众已经看过了，上一幕的事件由上一幕的解说负责。"
                    "直接切入本幕时间范围内正在发生的新事件，不要用\"上一幕\"、\"刚才\"、\"之前\"类起手。"
                )

            if act_idx == num_acts - 1:
                ending_rule = (
                    "末幕结尾：倒数第 2 句把主角的弧光呼应回 thesis，"
                    "最后一句是 coda_question（或其同义变体）——一句反思性的开放问题，"
                    "让观众带着这个问题走。**严禁**用\"完成了救赎/落下了帷幕/最后的审判\"这类剧情总结收尾。"
                )
            else:
                ending_rule = (
                    "结尾留一个钩子，让观众想看下一段。"
                    "**严禁**在本幕出现 coda_question 或任何收束整片的总结语——那是末幕的职责。"
                )

            style_id = pipeline.settings.get("narration_style", "mixed")
            style_prompt = get_style_prompt(style_id)

            key_beats_block = format_key_beats(act.get("key_beats", []))
            silent_moments_block = format_silent_moments(act.get("silent_moments", []))
            reveals_block = format_reveals_block(reveals_by_act, act_idx)

            # Explicit out-of-scope map: list every OTHER act's range + name so
            # the LLM sees what belongs elsewhere. Without this, Act 3 tends to
            # treat master_analysis as a whole-movie summary assignment and
            # narrate events from later acts.
            other_acts_lines = []
            for j, other in enumerate(acts):
                if j == act_idx:
                    continue
                other_acts_lines.append(
                    f"- Act {j+1} ({other.get('act_name','')}, "
                    f"{other.get('time_range','')}): "
                    f"{other.get('purpose','')[:60]}"
                )
            other_acts_block = "\n".join(other_acts_lines) if other_acts_lines else "（无）"

            prompt = NARRATION_PROMPT.format(
                movie_name=movie_name,
                master_analysis=master_analysis,
                timeline=timeline_text,
                act_num=act_num,
                total_acts=num_acts,
                act_name=act_name,
                time_range=time_range,
                act_purpose=act_purpose,
                target_sentences=target_sentences,
                key_beats_block=key_beats_block,
                silent_moments_block=silent_moments_block,
                reveals_block=reveals_block,
                other_acts_block=other_acts_block,
                opening_rule=opening_rule,
                ending_rule=ending_rule,
                style_prompt=style_prompt,
                thesis=guide.get("thesis") or "（guide 未提供——用本幕最核心的普世命题开场）",
                motif=guide.get("motif") or "（guide 未提供——从档案里自选一个贯穿本幕的物件或仪式）",
                coda_question=guide.get("coda_question") or "（guide 未提供——末幕自拟一个开放式反思问题）",
            )

            pct = int((act_idx / num_acts) * 90) + 5
            pipeline.progress_step(
                step, pct,
                f"Act {act_num}/{num_acts}: writing narration "
                f"({len(act_timeline)} timeline entries, ~{target_sentences} sentences)...",
            )

            # Narrate uses its own Gemini model (default 2.5 Pro) because
            # narrative writing needs stronger constraint-following than Flash.
            # User can override via the narrate step's UI settings.
            from jerry.config import GEMINI_NARRATE_MODEL
            narrate_model = (
                pipeline.settings.get("gemini_narrate_model")
                or GEMINI_NARRATE_MODEL
            )
            narration = llm.call_gemini_text(
                prompt, temperature=0.5, model=narrate_model,
            )
            narration = _sanitize_narration(narration)

            with open(narration_path, "w", encoding="utf-8") as f:
                f.write(narration)

            n_sentences = len([
                s for s in re.split(r"[。！？]", narration) if s.strip()
            ])
            total_chars += len(narration)
            sentences_per_act.append(n_sentences)

            pct_after = int(((act_idx + 1) / num_acts) * 90) + 5
            pipeline.progress_step(
                step, pct_after,
                f"Act {act_num} done -- {len(narration)} chars, {n_sentences} sentences",
            )

        per_act_str = ", ".join(
            f"Act{i+1}={n}" for i, n in enumerate(sentences_per_act)
        )
        pipeline.complete_step(
            step,
            summary=f"{total_chars} chars total, sentences: [{per_act_str}]",
        )

    except Exception as exc:
        pipeline.fail_step(step, str(exc))

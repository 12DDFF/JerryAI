"""Run Editor Advisor to match narration sentences to scene timestamps (EDL)."""
import json
import re
import time

from jerry.pipeline import Pipeline
from jerry import llm, config

ADVISOR_PROMPT = '''你是影视解说视频的"剪辑顾问"。

你的任务：
1. 拿到解说稿（逐句）
2. 拿到电影场景时间轴（时间戳/动作/台词/角色）
3. 为每句解说分配一个时间戳和类型

=== 句子分类 ===

每句解说分两类：

**"scene"（场景句）**：描述或**引用**具体的剧情动作、角色行为、事件
→ 匹配场景时间轴中语义最对应的场景时间戳
→ 关键原则：**只要句子引用了一个具体的剧情事件**（具体动作：杀人、逃跑、发现、揭露、离开、对峙、刺伤等），**即使是事后回味、解释动机、点出意义的语气**，也算 "scene"，必须匹配到那个事件**实际发生**的时间戳。
→ 例："[主角]被碎片击中，警报响起" → 匹配**击中事件**发生的时间戳
→ 例："[主角]之所以敢当众杀人，是为了扬名立万" → 引用"当众杀人"事件 → 匹配**枪击发生**的时间戳（不是旁人在议论他的时间戳）
→ 例："他刺瞎了对手的眼睛，让对方再也没法开枪" → 引用"刺眼"事件 → 匹配刺眼发生的时间戳

**"bridge"（桥接句）**：**纯元评论**——完全脱离具体剧情事件的抒情／吐槽／互动／悬念
→ 不需要精确匹配，设 match_ts 为 "PREV"（继续播放上一句画面）
→ 例："他凶残又狂妄，谁也拿他没办法。" → 纯评价，没引用具体事件 → "PREV"
→ 例："但他不知道，这份安心撑不了多久。" → 悬念钩子 → "PREV"
→ 例："好家伙，这波操作真的离谱。" → 吐槽 → "PREV"
→ 例："换做是你，你会怎么选？" → 观众互动 → "PREV"

**区分方法**：问自己——这句话里有没有"杀人／逃跑／发现／揭露／离开／对峙／刺伤"这类具体动作？
- 有 → **scene**，匹配到那个动作**发生**的时间戳（不是那个动作被**讨论／铺垫**的时间戳）
- 没有 → **bridge**

=== "事后回味"型 scene 的匹配规则（重要）===

有些 scene 句是**事后回味**——用过去式语气评论一个**刚发生完**的事件。
例如："他的右眼这天被刺瞎了"（回味刺瞎事件）
例如："这一枪，让所有警察记住了他"（回味枪击事件）
例如："这个发现，彻底改变了他的人生"（回味发现）

**这类句子不能匹配到事件的开始**，因为观众会先听到"结果"再看到"过程"，剧透自己。

**匹配规则**：
- 找到事件所在的场景区间
- 匹配到这个场景**之后**的下一个场景时间戳（让观众先看完事件，再听回味）
- 如果没有明显的"下一场景"，就匹配到事件场景的较晚时间戳

例：
  句子："他的右眼这天被刺瞎了"
  时间轴：[06:51] 激烈搏斗刺瞎右眼 / [08:14] 屋顶追逐
  ❌ 匹配 06:51（在刺瞎发生之前就剧透）
  ✅ 匹配 08:14（观众看完刺瞎，再听这句回味）

判断方法：如果句子含"这一XX"、"就这样"、"这天"、"从此"、"后来"这类回味语气，且引用的是**刚演完**的事件 → 往后挪到下一个场景时间戳。

=== 匹配规则 ===
1. "scene" 句的 match_ts 必须是时间轴里实际存在的时间戳
2. "scene" 句的 match_ts 必须按时间递增（允许相等，不能倒退）
3. "bridge" 句的 match_ts 写 "PREV"
4. 不要编造时间戳
5. 70%以上的句子应该是 "scene"，bridge 不要超过30%

=== 语义优先 vs 时间分散（重要）===

**语义匹配 > 时间分散**：你的目标是让每句解说匹配到它**语义最准确**的场景，**不是**把句子均匀摊开到不同时间戳。

**多句可以共享同一 match_ts**：如果两句以上的解说都在描述**同一个视觉场景**，它们**应当共享同一个 match_ts**，不要强行分到前后不同的场景。

**关键词不够，要看实际动作**：两个场景可能都有同一个地点关键词，但只有一个场景真的在演解说描述的那个具体动作。只匹配到**动作最符合**的那个场景，忽略无关的近似关键词场景。

例：
  场景时间轴：
    [01:33] 次要角色们在某地点争执，主角在旁边观察（主角没做主要动作）
    [02:33] 主角和另一个角色正在做某个具体动作（如"吃东西""对话"）
  解说："[地点]上，主角正在做那个具体动作。"
  ❌ 匹配 01:33（只是因为也在同一地点）
  ✅ 匹配 02:33（实际动作真的发生在这里）

=== 角色在场检查（重要）===

**如果解说句里提到了一个具体的角色名，match_ts 对应的场景的角色列表（括号里的）里必须包含这个角色**。

- 例：解说说"主角正在做某事"，那么 match_ts 场景的角色列表必须包含"主角"。
- 如果候选场景在角色列表里没有解说句提到的角色，**就不是正确的匹配**——换一个包含这个角色的场景。
- 例：解说"[主角]坐在葬礼上"，两个候选：
  - [A] 角色列表=[某已故角色]（只是遗照的镜头，主角不在）→ ❌ 不匹配
  - [B] 角色列表=[主角,...]（主角实际在场）→ ✅ 匹配

输入解说稿：
{narration}

输入场景时间轴（共{scene_count}个场景）：
{scenes}

输出 JSON 数组：
[
  {{
    "idx": 0,
    "text": "解说句子原文",
    "type": "scene",
    "match_ts": "HH:MM:SS",
    "match_action": "匹配到的场景动作（中文）"
  }},
  {{
    "idx": 1,
    "text": "评论/钩子句",
    "type": "bridge",
    "match_ts": "PREV",
    "match_action": ""
  }},
  ...
]

规则：
- 条目数 = 解说句子数量
- 全部输出中文
- 只输出 JSON 数组'''


def to_sec(ts):
    """Parse HH:MM:SS or MM:SS timestamp to seconds."""
    p = ts.strip().split(":")
    if len(p) == 3:
        return int(p[0]) * 3600 + int(p[1]) * 60 + int(p[2])
    elif len(p) == 2:
        return int(p[0]) * 60 + int(p[1])
    return 0


def sec_to_ts(sec):
    """Convert seconds to HH:MM:SS string."""
    sec = int(sec)
    return f"{sec // 3600:02d}:{(sec % 3600) // 60:02d}:{sec % 60:02d}"


def parse_narration_to_sentences(narration_text):
    """Split narration into sentences for matching."""
    # Strip any existing [HH:MM:SS] tags
    clean = re.sub(r"\[\d{2}:\d{2}:\d{2}\]", "", narration_text)
    clean = re.sub(r"\[\d+:\d+\]", "", clean)
    # Split by Chinese sentence-ending punctuation
    sentences = re.split(r"(?<=[。！？])\s*", clean)
    sentences = [s.strip() for s in sentences if s.strip() and len(s.strip()) > 5]
    return sentences


def compact_scenes_for_advisor(scenes, time_start_sec=None, time_end_sec=None):
    """Build compact scene timeline for the advisor prompt."""
    lines = []
    for s in scenes:
        cut = s["cut_id"]
        sec = to_sec(cut)
        if time_start_sec is not None and sec < time_start_sec - 5:
            continue
        if time_end_sec is not None and sec > time_end_sec + 5:
            continue
        a = s.get("action", "")[:50]
        d = (s.get("dialogue") or "")[:60]
        chars = ",".join((s.get("characters") or [])[:2])
        if d:
            lines.append(f'[{cut}] ({chars}) {a} | "{d}"')
        else:
            lines.append(f"[{cut}] ({chars}) {a}")
    return "\n".join(lines)


def call_advisor(narration_sentences, scenes_compact):
    """Call LLM to match sentences to scenes.

    Uses Gemini 2.5 Pro as the primary matcher — its semantic + instruction-
    following is substantially better than DeepSeek for the abstract
    thematic narration we now generate (where a sentence like "这不是泄愤，
    是审判" has to be matched to the scene it's riffing on). call_gemini_text
    has its own fallback chain (2.5 Pro → 3.1 Pro Preview) so no further
    resilience plumbing needed here.
    """
    sentences_block = "\n".join(f"{i}. {s}" for i, s in enumerate(narration_sentences))
    prompt = ADVISOR_PROMPT.format(
        narration=sentences_block,
        scene_count=scenes_compact.count("\n") + 1,
        scenes=scenes_compact,
    )

    try:
        raw = llm.call_gemini_text(prompt, temperature=0.2, model="gemini-2.5-pro")
        if raw:
            parsed, _ = llm.parse_json(raw)
            if parsed is not None:
                return parsed
    except Exception:
        pass

    return None


def run(pipeline: Pipeline):
    """Run Editor Advisor to produce EDL for each act."""
    step = "advise"
    try:
        pipeline.start_step(step)

        # Load required files
        scenes_path = pipeline.scenes_dir / "scenes_enhanced.json"
        if not scenes_path.exists():
            scenes_path = pipeline.scenes_dir / "scenes_full.json"
        guide_path = pipeline.narration_dir / "narration_guide.json"

        for p, name in [(scenes_path, "scenes_full.json"),
                        (guide_path, "narration_guide.json")]:
            if not p.exists():
                pipeline.fail_step(step, f"{name} not found")
                return

        with open(scenes_path, "r", encoding="utf-8") as f:
            all_scenes = json.load(f)
        with open(guide_path, "r", encoding="utf-8") as f:
            guide = json.load(f)

        acts = guide.get("acts", [])
        num_acts = len(acts)
        total_edl_entries = 0

        pipeline.progress_step(step, 5, f"Processing EDL for {num_acts} acts")

        for act_idx, act in enumerate(acts):
            act_num = act_idx + 1
            act_name = act["act_name"]
            time_range = act.get("time_range", "")

            # Read narration for this act
            narration_path = pipeline.narration_dir / f"act{act_num}_narration.txt"
            if not narration_path.exists():
                pipeline.fail_step(
                    step, f"act{act_num}_narration.txt not found"
                )
                return
            with open(narration_path, "r", encoding="utf-8") as f:
                narration_text = f.read()

            edl_path = pipeline.narration_dir / f"act{act_num}_edl.json"

            # Skip if already exists
            if edl_path.exists() and edl_path.stat().st_size > 500:
                with open(edl_path, "r", encoding="utf-8") as f:
                    edl = json.load(f)
                total_edl_entries += len(edl)
                pct = int(((act_idx + 1) / num_acts) * 90) + 5
                pipeline.progress_step(
                    step, pct,
                    f"Act {act_num} EDL already done ({len(edl)} entries), skipping",
                )
                continue

            pipeline.progress_step(
                step,
                int((act_idx / num_acts) * 90) + 5,
                f"Advising Act {act_num}/{num_acts}: {act_name}...",
            )

            # Parse time range for scene filtering
            time_start_sec = time_end_sec = None
            if time_range:
                try:
                    start_str, end_str = [s.strip() for s in time_range.split("-")]
                    time_start_sec = to_sec(start_str)
                    time_end_sec = to_sec(end_str)
                except Exception:
                    pass

            scenes_compact = compact_scenes_for_advisor(
                all_scenes, time_start_sec, time_end_sec
            )
            sentences = parse_narration_to_sentences(narration_text)

            # Process batches concurrently — each call_advisor request is a
            # ~10s LLM round-trip and batches are independent. Threading gives
            # ~3x wall-time reduction on multi-batch acts.
            batch_size = 15
            batch_tasks = []  # [(bi, batch), ...]
            for bi in range(0, len(sentences), batch_size):
                batch_tasks.append((bi, sentences[bi:bi + batch_size]))
            num_batches = len(batch_tasks)

            pipeline.progress_step(
                step,
                int((act_idx / num_acts) * 90) + 5,
                f"Act {act_num}: advising {num_batches} batches concurrently...",
            )

            from concurrent.futures import ThreadPoolExecutor, as_completed
            batch_results = {}  # bi -> result
            workers = min(3, num_batches) if num_batches > 0 else 1
            done = [0]
            with ThreadPoolExecutor(max_workers=workers) as ex:
                futs = {
                    ex.submit(call_advisor, batch, scenes_compact): bi
                    for bi, batch in batch_tasks
                }
                for fut in as_completed(futs):
                    bi = futs[fut]
                    try:
                        batch_results[bi] = fut.result()
                    except Exception:
                        batch_results[bi] = None
                    done[0] += 1
                    pct = (
                        int((act_idx / num_acts) * 90) + 5
                        + int((done[0] / num_batches) * (90 / num_acts))
                    )
                    pipeline.progress_step(
                        step, pct,
                        f"Act {act_num} batch {done[0]}/{num_batches}",
                    )

            # Assemble in original order so idx values are stable and the EDL
            # reads chronologically.
            all_edl = []
            for bi, batch in batch_tasks:
                result = batch_results.get(bi)
                if result is None:
                    for j, sent in enumerate(batch):
                        all_edl.append({
                            "idx": bi + j,
                            "text": sent,
                            "type": "scene",
                            "match_ts": "00:00:00",
                            "match_action": "(no match)",
                        })
                else:
                    for j, item in enumerate(result):
                        item["idx"] = bi + j
                        if "text" not in item or not item["text"]:
                            item["text"] = batch[j] if j < len(batch) else ""
                        all_edl.append(item)

            # Resolve "PREV" bridge timestamps + enforce monotonic for scene timestamps.
            # Bootstrap with the act's time_range start (not 00:00:00) so the opening
            # thesis-style bridges — which fire before any scene is matched — play over
            # the first real scene of the act rather than the production-logo frames
            # that sit at 00:00:00 in most films.
            if time_start_sec is not None:
                last_scene_sec = int(time_start_sec)
                last_scene_ts = sec_to_ts(last_scene_sec)
            else:
                last_scene_ts = "00:00:00"
                last_scene_sec = 0

            for item in all_edl:
                item_type = item.get("type", "scene")
                ts = item.get("match_ts", "PREV")

                if item_type == "bridge" or ts == "PREV" or ts == "":
                    item["type"] = "bridge"
                    item["match_ts"] = last_scene_ts
                else:
                    item["type"] = "scene"
                    try:
                        sec = to_sec(ts)
                        if sec < last_scene_sec - 30:
                            item["match_ts"] = sec_to_ts(last_scene_sec)
                        else:
                            last_scene_sec = max(last_scene_sec, sec)
                            last_scene_ts = item["match_ts"]
                    except Exception:
                        item["match_ts"] = last_scene_ts

            for item in all_edl:
                item.pop("original_audio", None)
                item.pop("original_audio_translation", None)
                item.pop("max_original_seconds", None)

            # 事后回味 safety net: if a sentence opens with "这一X" / "从此" /
            # "就这样" / "这天" / "这一刻" / "此刻", it's a reflective callback
            # on an event that just happened. The advisor prompt has a rule
            # for this, but Pro models still slip occasionally. Force-shift
            # any matched sentence to the NEXT scene (so viewers see the event
            # first, then hear the reflection — not spoiler-reversed).
            REFLECTIVE_PATTERN = re.compile(r"^(这一|这天|这一刻|此刻|从此|就这样|从今天起)")
            # Pre-index scene timestamps from the act's scene list for "next scene" lookup.
            scene_secs = []
            for s in all_scenes:
                ts = s.get("cut_id", "")
                try:
                    scene_secs.append(to_sec(ts))
                except Exception:
                    continue
            scene_secs = sorted(set(scene_secs))
            reflect_shifts = 0
            for item in all_edl:
                if item.get("type") != "scene":
                    continue
                text = item.get("text", "") or ""
                if not REFLECTIVE_PATTERN.match(text.lstrip()):
                    continue
                try:
                    cur_sec = to_sec(item["match_ts"])
                except Exception:
                    continue
                # Find the next scene strictly after cur_sec
                next_sec = None
                for sec in scene_secs:
                    if sec > cur_sec:
                        next_sec = sec
                        break
                if next_sec is not None:
                    item["match_ts"] = sec_to_ts(next_sec)
                    item["_reflective_shifted"] = True
                    reflect_shifts += 1

            # Act time-range veto: drop any sentence whose matched scene
            # timestamp falls outside the act's time_range. This is the
            # deterministic backstop for narrate overshoot — without it, edit
            # silently skips out-of-range sentences via compute_tts_windows,
            # hiding the problem. Here we make the drop explicit, logged, and
            # fail the act if the overshoot rate suggests narrate is broken.
            VETO_ALLOW_SLACK_SEC = 10.0  # ±10s slack on act boundaries
            vetoed = 0
            vetoed_reasons = []  # for diagnostics
            if time_start_sec is not None and time_end_sec is not None:
                lo = time_start_sec - VETO_ALLOW_SLACK_SEC
                hi = time_end_sec + VETO_ALLOW_SLACK_SEC
                kept = []
                for item in all_edl:
                    if item.get("type") == "bridge":
                        # Bridges inherit the previous scene's time — keep if
                        # that time was in range.
                        kept.append(item)
                        continue
                    try:
                        sec = to_sec(item.get("match_ts", "00:00:00"))
                    except Exception:
                        kept.append(item)
                        continue
                    if lo <= sec <= hi:
                        kept.append(item)
                    else:
                        vetoed += 1
                        if len(vetoed_reasons) < 5:
                            vetoed_reasons.append(
                                f"@{item.get('match_ts','?')}: "
                                f"{(item.get('text') or '')[:40]}"
                            )
                all_edl = kept

            # Fail the act if the narrate overshoot is too severe — better
            # to stop and have the user re-run narrate than to produce a
            # badly-trimmed act.
            total_narrated = len(sentences)
            overshoot_rate = vetoed / max(total_narrated, 1)
            if overshoot_rate > 0.30:
                pipeline.fail_step(
                    step,
                    f"Act {act_num}: narrate overshoot too high — "
                    f"{vetoed}/{total_narrated} sentences ({overshoot_rate:.0%}) "
                    f"matched outside {time_range}. Re-run Narrate. "
                    f"Samples: {' | '.join(vetoed_reasons)}",
                )
                return

            # Inject silent_pocket entries from the guide. These are non-TTS
            # clips the editor will render at full original audio with zero
            # narration. They're positioned by the guide's silent_moments
            # timestamps and sorted into the EDL by time.
            silent_moments = act.get("silent_moments", []) or []
            SILENT_GUARD_SEC = 3.0  # drop narrated sentences within this window
            silent_entries = []
            silent_windows = []  # [(start_sec, end_sec), ...] for guard check
            for sm in silent_moments:
                sm_ts = sm.get("time", "")
                try:
                    sm_sec = to_sec(sm_ts)
                except Exception:
                    continue
                dur = int(sm.get("duration_sec", 10))
                silent_entries.append({
                    "type": "silent_pocket",
                    "match_ts": sm_ts,
                    "match_sec": sm_sec,
                    "duration_sec": dur,
                    "silent_type": sm.get("type", "emotion"),
                    "reason": sm.get("reason", ""),
                    "text": "",
                })
                silent_windows.append(
                    (sm_sec - SILENT_GUARD_SEC, sm_sec + dur + SILENT_GUARD_SEC)
                )

            # Drop narrated sentences that fall inside a silent window — these
            # are LLM misbehavior (narrate was told these windows are silent,
            # but a sentence slipped through). Keeping them would cover the
            # silent pocket with TTS.
            def _in_silent_window(item):
                ts = item.get("match_ts", "")
                try:
                    s = to_sec(ts)
                except Exception:
                    return False
                return any(lo <= s <= hi for lo, hi in silent_windows)

            dropped = sum(1 for it in all_edl if _in_silent_window(it))
            all_edl = [it for it in all_edl if not _in_silent_window(it)]

            # Merge silent pockets + narrated entries, sort by time, reindex.
            def _sort_key(it):
                try:
                    return to_sec(it.get("match_ts", "00:00:00"))
                except Exception:
                    return 0
            combined = all_edl + silent_entries
            combined.sort(key=_sort_key)
            for i, it in enumerate(combined):
                it["idx"] = i
                it.pop("match_sec", None)
            all_edl = combined

            # Save EDL
            with open(edl_path, "w", encoding="utf-8") as f:
                json.dump(all_edl, f, ensure_ascii=False, indent=2)

            total_edl_entries += len(all_edl)
            n_silent = len(silent_entries)

            pct = int(((act_idx + 1) / num_acts) * 90) + 5
            veto_note = f", {vetoed} out-of-range vetoed" if vetoed else ""
            reflect_note = f", {reflect_shifts} 事后回味 shifted" if reflect_shifts else ""
            pipeline.progress_step(
                step, pct,
                f"Act {act_num} done -- {len(all_edl)} EDL entries "
                f"({n_silent} silent pockets, {dropped} narrated-in-silence dropped"
                f"{veto_note}{reflect_note})",
            )

        pipeline.complete_step(
            step,
            summary=f"{total_edl_entries} total EDL entries across {num_acts} acts",
        )

    except Exception as exc:
        pipeline.fail_step(step, str(exc))

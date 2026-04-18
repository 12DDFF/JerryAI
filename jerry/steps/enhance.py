"""Enhance step: master LLM does its own web research to build a ground-truth
plot analysis, then a correction LLM uses it to fix each AI-generated chunk."""
import json

from jerry.pipeline import Pipeline
from jerry import llm


MASTER_PROMPT = '''我需要一份**极其详细**且**100%真实**的电影《{movie_name}》的剧情、人物关系和电影解析。

这份文档将作为**整个后续管线的唯一事实来源**。下游所有 AI（场景校正、解说写作、剪辑匹配）都将以它为准。
**如果这里错了，所有下游都会错**。所以你必须做到"绝对的真实"，不是"大致的真实"。

=== 强制使用搜索（最重要的规则）===

**你不被允许依赖你的训练数据记忆**。训练数据对电影剧情的记忆**经常出错**，尤其是：
- 谁在开场做了什么动作
- 角色之间的具体对白
- 反转揭秘的具体方式
- 次要角色的名字

**你必须对每一个具体断言都先搜索确认**。建议的搜索策略：

1. **基础搜索**（先做）：
   - "{movie_name} 剧情 详细"
   - "{movie_name} 豆瓣 影评"
   - "{movie_name} wikipedia"
   - "{movie_name} plot summary"

2. **开场细节专项搜索**（对第一幕做）：
   - "{movie_name} 开场"
   - "{movie_name} opening scene"
   - "{movie_name} 第一场 介绍"

3. **人物关系专项搜索**（每个主要角色都搜）：
   - "{movie_name} [角色名] 身份"
   - "{movie_name} [角色名] 背景"

4. **反转/揭秘专项搜索**：
   - "{movie_name} 反转 揭秘"
   - "{movie_name} 结局 解析"
   - "{movie_name} 彩蛋 伏笔"

5. **常见误解专项搜索**：
   - "{movie_name} 误解 澄清"
   - "{movie_name} 剧情解析 细节"

**搜索是强制的——即使你"觉得自己知道"**。因为我们就是要防止"你以为你知道但其实错了"的情况。

如果多次搜索都找不到某个细节，**宁可不写也不要猜**。

=== 资料来源优先级 ===
1. 维基百科（中文或英文）
2. 豆瓣影评详细剧透版
3. IMDb plot synopsis
4. 专业影评站的深度解析文章
5. 详细剧情解说视频的文字稿（如果搜到）

=== 输出要求 ===

**1. 开场详解（特别重要）**
开场 5-10 分钟的场景细节最容易被AI分析出错，请**特别详细**地描写：
- 电影如何开场（画面、氛围、音效线索）
- 第一个出场的角色是谁、他们在做什么
- 主角如何首次亮相（具体的出场动作、周围环境、和谁互动）
- 开场场景里每一个重要角色出现的先后顺序
- 每个角色在开场做了什么具体动作（吃东西、走路、讲话、观察等）

**2. 完整剧情时间线**
按电影顺序逐段复述。对于每一个重要场景：
- 角色在做什么**具体动作**（不要只写"他们谈话"，写"A 递给 B 一张纸，B 看完后撕碎"）
- 对话的**关键内容**和**发起者**（谁先开口，谈了什么）
- 场景的地点和转场
- 保留所有人名、地名、物件、数字、时间细节

**3. 人物关系网**
每个有名有姓的角色：身份、动机、背景、与其他角色的关系。
**特别注明**伪装身份、化名、隐藏关系（例如某角色的真实身份其实是另一个人）。

**4. 关键转折点**
反转、揭秘、死亡、身份暴露——逐条列出，说明：
- 在电影大约哪一段发生（前 1/3 / 中段 / 结局等）
- 由哪个角色揭示／触发
- 揭示的形式（对话、物件、画面闪回）

**5. 经常被误认的细节（重要）**
如果资料里提到某些场景**常被观众误解或剪辑分析弄错**，请特别指出：
- 谁**不是**某事件的主角（例：某场景容易以为是主角做的，其实是另一个配角做的）
- 哪些人物长相容易被混淆
- 哪些物件在不同场景中反复出现，意义不同

**6. 电影解析**
主题、象征、导演意图、关键伏笔与回收。

=== 硬性规则 ===
- 每一个细节必须是你通过搜索找到的，不可依赖你自己的记忆（训练数据可能有错）。
- 施动方向（谁对谁做了什么）必须准确，不可颠倒。
- 资料中模糊或没说的地方，保持模糊，宁可省略也不要编造。
- 字数 **5000-8000 字**，用中文输出。细节宁多勿少。

只输出分析正文。'''


TIMELINE_PROMPT = '''你的任务：根据视频场景数据，为电影《{movie_name}》生成一份**脱敏的主题时间轴**。

这份时间轴供"解说写作 LLM"使用。它**只需要知道视频每个时间点在演什么主题**，不能包含任何可能有误的细节（角色归属、服装、道具、动作归属、台词）。

=== 准确剧情分析（作为主题词汇参考）===
{master_analysis}

=== 视频场景数据（时间戳准确，但其他细节可能有误，不可照抄）===
{scenes_json}

=== 输出规则 ===

对每个场景，输出一行脱敏标签：
- **t**：时间戳（照抄原始的 cut_id，格式 HH:MM:SS）
- **topic**：本段在演什么主题。用 6-15 个字的中性短语。可以参考上面的准确剧情分析中的事件名。
- **location**：场景发生的地点（通用地名，如"葬礼"、"医院"、"酒吧"、"山脚"、"家中"等）。不确定则写 "—"。
- **sig**：场景重要性（照抄 significance，high/medium/low）。

=== 严格禁止 ===
- **禁止写任何具体角色名**（不写人名，只能说"主要人物"、"反派"、"次要角色"等通用描述）
- **禁止写角色做什么**（不写"A杀B"、"A走向C"这类归属明确的动作）
- **禁止写服装、武器、外貌、表情**
- **禁止写台词内容**
- **禁止写动作细节**
- 只能写"场景主题"和"地点"

=== 示例（通用）===
AI场景："[某角色]身穿某服装、手持某物，在人群中走向某场景"
✅ 脱敏："主要人物登场" / 地点："场景地点"
❌ 错误："[某角色]登场"（写了角色名）
❌ 错误："身穿某服装登场"（写了服装）

AI场景："[某角色]告诉[另一角色]某个关键信息"
✅ 脱敏："关键信息传达" / 地点："对话地点"
❌ 错误："[某角色]告诉[另一角色]..."（写了角色和具体动作）

=== 输出格式（JSON 数组）===
[
  {{"t":"HH:MM:SS","topic":"主题短语","location":"地点","sig":"high/medium/low"}}
]

条目数量必须等于输入场景数量。只输出 JSON 数组。'''


CORRECT_PROMPT = '''你是影视内容质检员（**保守模式**）。以下是AI通过视频分析自动生成的场景数据（时间戳**准确**，但角色识别、动作描述**可能**有误），以及一份来自电影专家的准确剧情档案。

**你的工作范围非常有限**——只修正**档案能明确证伪**的错误，其他一律保持原样。

=== 准确的电影剧情档案 ===
{master_analysis}

=== AI自动生成的场景数据（可能有误）===
{chunk_scenes}

=== 核心原则（违反即失败）===

**1. 你没有看过视频，你无法知道画面里到底是谁。** 档案不会针对每一秒告诉你画面里是谁。所以：

**2. 绝对禁止**：
- ❌ **禁止把一个具体角色名替换成另一个具体角色名**（例：把一个泛指角色改成档案里的某个具体人名）。
  即使你觉得档案里某场景涉及不同角色，你**无权**擅自替换。Gemini 看过视频，你没看过。
- ❌ **禁止添加档案里没有、Gemini 也没写的动作或细节**（例：Gemini 只说"递食物"，你不能加上"大口吃着便当"）。
- ❌ **禁止用档案里的事件"覆盖"Gemini 某个时间戳的内容**。档案的事件发生在电影里**某个未知的确切时刻**，你无法知道对应哪个 Gemini 时间戳，**不要强行对齐**。

**3. 允许做什么**：
- ✅ **剧情走向错误**且**档案明确矛盾**：比如 Gemini 写"A 杀了 B"，档案明确说"B 杀了 A"，可以修正施动方向。
- ✅ **明显的名字拼写错误**（同音字、识别误差）：可以按档案修正拼写。
- ✅ **如果 Gemini 写了一个档案里根本没有的角色名**：可以把这个名字改成通用描述（如"某帮派成员"、"某人"），**但不要换成档案里的另一个具体名字**。
- ✅ 添加 "analysis" 字段做剧情解析（但不引入新事实）。
- ✅ 统一字段名和格式。

**4. 默认动作**：如果不确定该不该改——**不要改**。宁可保留可能的错误，也不要凭空创造新的错误。

=== 输出格式（JSON数组）===

[{{"cut_id":"HH:MM:SS","action":"动作描述（大多数情况保持原样）","dialogue":"台词或null","characters":["角色列表（谨慎修改）"],"significance":"high/medium/low","analysis":"剧情解析（不引入新事实）"}}]

注意：使用完整字段名（cut_id, action, dialogue, characters, significance），不要用缩写（t, a, d, c, s）。
时间戳保持原样，但格式统一为 HH:MM:SS（如果原始是 MM:SS，补零变成 00:MM:SS）。

=== 规则 ===
- 保持原始条目数量不变
- **默认保持原样**，只修正明显矛盾
- analysis 字段说明你是否修改了原数据及理由（如果没修改，写剧情解读）
- 字段值中不要用双引号，用单引号
- significance 用英文小写: high, medium, low
- 只输出JSON数组'''


def run(pipeline: Pipeline):
    """Generate master analysis then correct each chunk."""
    step = "enhance"
    try:
        pipeline.start_step(step, "Starting enhancement...")

        scenes_path = pipeline.scenes_dir / "scenes_full.json"
        if not scenes_path.exists():
            pipeline.fail_step(step, "scenes_full.json not found")
            return

        movie_name = pipeline.settings.get("name", "未知电影")
        master_path = pipeline.scenes_dir / "master_analysis.txt"
        enhanced_path = pipeline.scenes_dir / "scenes_enhanced.json"

        if enhanced_path.exists() and enhanced_path.stat().st_size > 5000:
            with open(enhanced_path, "r", encoding="utf-8") as f:
                enhanced = json.load(f)
            pipeline.complete_step(step, summary=f"{len(enhanced)} enhanced scenes")
            return

        # ── Step A: Master analysis via grounded web search ──
        # The master LLM sees ONLY the movie name + its own web-search results.
        # It never sees our AI scene data — that's the correction LLM's job.
        if master_path.exists() and master_path.stat().st_size > 1000:
            with open(master_path, "r", encoding="utf-8") as f:
                master_analysis = f.read()
            pipeline.progress_step(step, 20, f"Loaded cached master analysis ({len(master_analysis)} chars)")
        else:
            pipeline.progress_step(step, 10, f"Master LLM researching '{movie_name}' via Google Search...")

            master_prompt = MASTER_PROMPT.format(movie_name=movie_name)
            master_analysis, sources = llm.call_gemini_with_search(
                master_prompt, temperature=0.2,
            )

            if not master_analysis or len(master_analysis) < 500:
                pipeline.fail_step(
                    step,
                    f"Master LLM produced insufficient output for '{movie_name}' "
                    f"({len(master_analysis) if master_analysis else 0} chars). "
                    "Check movie name or retry.",
                )
                return

            # Append the source URLs so we can audit what the LLM actually read
            if sources:
                master_analysis += "\n\n---\n## 引用来源\n" + "\n".join(
                    f"- {u}" for u in sources
                )

            with open(master_path, "w", encoding="utf-8") as f:
                f.write(master_analysis)
            pipeline.progress_step(
                step, 22,
                f"Master analysis: {len(master_analysis)} chars, {len(sources)} sources",
            )

        # ── Step B: Load and group scenes by chunk ──
        with open(scenes_path, "r", encoding="utf-8") as f:
            all_scenes = json.load(f)

        chunks = {}
        for s in all_scenes:
            c = s.get("chunk", 1)
            chunks.setdefault(c, []).append(s)
        chunk_ids = sorted(chunks.keys())
        total_chunks = len(chunk_ids)

        # ── Step C: Correct each chunk against master analysis ──
        all_enhanced = []
        for i, cid in enumerate(chunk_ids):
            chunk_scenes = chunks[cid]

            # Check if this chunk was already enhanced
            chunk_enhanced_path = pipeline.scenes_dir / f"chunk_{cid}_enhanced.json"
            if chunk_enhanced_path.exists() and chunk_enhanced_path.stat().st_size > 500:
                with open(chunk_enhanced_path, "r", encoding="utf-8") as f:
                    enhanced_chunk = json.load(f)
                all_enhanced.extend(enhanced_chunk)
                pct = int(((i + 1) / total_chunks) * 70) + 25
                pipeline.progress_step(step, pct, f"Chunk {cid} already enhanced ({len(enhanced_chunk)} scenes)")
                continue

            pct = int((i / total_chunks) * 70) + 25
            pipeline.progress_step(
                step, pct,
                f"Correcting chunk {cid}/{total_chunks} ({len(chunk_scenes)} scenes)...",
            )

            # Batch-correct: split into sub-batches of ~80 scenes so output
            # stays under Gemini's token limit. Batches are independent — run
            # up to 3 concurrent Gemini calls so a chunk with 9 sub-batches
            # finishes in ~3x the wall time of a single batch instead of 9x.
            BATCH_SIZE = 80
            sub_batches = [chunk_scenes[j:j + BATCH_SIZE]
                           for j in range(0, len(chunk_scenes), BATCH_SIZE)]
            num_batches = len(sub_batches)
            any_failed = False

            def _run_batch(bi_batch):
                bi, batch = bi_batch
                batch_json = json.dumps(batch, ensure_ascii=False)
                prompt = CORRECT_PROMPT.format(
                    master_analysis=master_analysis,
                    chunk_scenes=batch_json,
                )
                try:
                    raw = llm.call_gemini_text(prompt, temperature=0.2)
                except Exception as e:
                    return bi, None, f"call failed: {str(e)[:100]}"
                result, err = llm.parse_json(raw)
                return bi, result, err

            from concurrent.futures import ThreadPoolExecutor, as_completed
            workers = min(3, num_batches) if num_batches > 0 else 1
            batch_results = {}
            done = [0]
            with ThreadPoolExecutor(max_workers=workers) as ex:
                futs = [ex.submit(_run_batch, (bi, b)) for bi, b in enumerate(sub_batches)]
                for fut in as_completed(futs):
                    bi, result, err = fut.result()
                    batch_results[bi] = (result, err)
                    done[0] += 1
                    if num_batches > 1:
                        pipeline.progress_step(
                            step, pct,
                            f"Chunk {cid} batch {done[0]}/{num_batches}",
                        )

            # Assemble results in original order for chronological output
            enhanced_chunk = []
            for bi, batch in enumerate(sub_batches):
                result, err = batch_results.get(bi, (None, "missing"))
                if result is None:
                    for s in batch:
                        s["analysis"] = ""
                    enhanced_chunk.extend(batch)
                    any_failed = True
                    pipeline.progress_step(
                        step, pct,
                        f"Chunk {cid} batch {bi+1} failed ({err}), keeping original",
                    )
                else:
                    for s in result:
                        s["chunk"] = cid
                        if "t" in s and "cut_id" not in s:
                            ts = s.pop("t")
                            if ts.count(":") == 1:
                                ts = "00:" + ts
                            s["cut_id"] = ts
                        if "a" in s and "action" not in s:
                            s["action"] = s.pop("a")
                        if "d" in s and "dialogue" not in s:
                            s["dialogue"] = s.pop("d")
                        if "c" in s and "characters" not in s:
                            s["characters"] = s.pop("c")
                        if "s" in s and "significance" not in s:
                            sig_map = {"H": "high", "M": "medium", "L": "low"}
                            s["significance"] = sig_map.get(s.pop("s"), "medium")
                    enhanced_chunk.extend(result)

            # --- Post-filter: drop LLM-fabricated entries ---
            # The correction LLM sometimes invents extra scenes at timestamps
            # outside this chunk's time window (e.g., references plot points
            # from later in the movie). Filter to chunk's valid time range.
            chunk_start_sec = (cid - 1) * 1500  # 25-min chunks
            chunk_end_sec = chunk_start_sec + 1500
            def _in_chunk(item):
                ts = item.get("cut_id", "")
                try:
                    parts = ts.split(":")
                    sec = int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2])
                    return chunk_start_sec <= sec < chunk_end_sec + 60
                except (ValueError, IndexError):
                    return True  # keep if can't parse — don't break pipeline
            filtered = [s for s in enhanced_chunk if _in_chunk(s)]
            if len(filtered) < len(enhanced_chunk):
                pipeline.progress_step(
                    step, pct,
                    f"Chunk {cid}: dropped {len(enhanced_chunk) - len(filtered)} "
                    "out-of-range fabricated entries",
                )
            # Dedupe consecutive identical action/cut_id pairs (LLM
            # occasionally repeats the same entry multiple times).
            deduped = []
            for s in filtered:
                if deduped and deduped[-1].get("cut_id") == s.get("cut_id") \
                        and deduped[-1].get("action") == s.get("action"):
                    continue
                deduped.append(s)
            enhanced_chunk = deduped

            # Save per-chunk enhanced
            with open(chunk_enhanced_path, "w", encoding="utf-8") as f:
                json.dump(enhanced_chunk, f, ensure_ascii=False, indent=2)

            all_enhanced.extend(enhanced_chunk)

            pct = int(((i + 1) / total_chunks) * 70) + 25
            pipeline.progress_step(
                step, pct,
                f"Chunk {cid} done: {len(enhanced_chunk)} scenes",
            )

        # ── Step D: Save combined enhanced scenes ──
        pipeline.progress_step(step, 90, "Saving enhanced scenes...")

        with open(enhanced_path, "w", encoding="utf-8") as f:
            json.dump(all_enhanced, f, ensure_ascii=False, indent=2)

        # ── Step E: Sanitized topic timeline for narration ──
        # Narration LLM never sees the correction output's action/character
        # text (it may still carry Gemini attribution errors). It only sees
        # topics + locations + significance — enough to know video coverage,
        # not enough to leak attribution bugs into the narration script.
        timeline_path = pipeline.scenes_dir / "topic_timeline.json"

        if timeline_path.exists() and timeline_path.stat().st_size > 500:
            pipeline.progress_step(step, 95, "Topic timeline already exists, skipping")
        else:
            pipeline.progress_step(step, 92, "Generating sanitized topic timeline...")

            # Feed LLM a stripped-down scene list: timestamp + action as a
            # hint only. Prompt explicitly forbids copying character/action
            # text into the output.
            scene_hints = [
                {
                    "cut_id": s.get("cut_id", ""),
                    "action": (s.get("action") or "")[:200],
                    "significance": s.get("significance", "medium"),
                }
                for s in all_enhanced
            ]

            timeline_prompt = TIMELINE_PROMPT.format(
                movie_name=movie_name,
                master_analysis=master_analysis,
                scenes_json=json.dumps(scene_hints, ensure_ascii=False),
            )

            raw = llm.call_gemini_text(timeline_prompt, temperature=0.2)
            timeline, err = llm.parse_json(raw)

            if timeline is None or not isinstance(timeline, list) or len(timeline) == 0:
                # Fallback: build a minimal timeline from enhanced scenes,
                # using only the timestamp + significance and a generic topic.
                # This keeps the pipeline moving even if the sanitizer LLM fails.
                timeline = [
                    {
                        "t": s.get("cut_id", ""),
                        "topic": "场景",
                        "location": "—",
                        "sig": s.get("significance", "medium"),
                    }
                    for s in all_enhanced
                ]
                pipeline.progress_step(
                    step, 94,
                    f"Timeline LLM failed ({err}), using fallback generic labels",
                )
            else:
                # Normalize: ensure required fields, pad timestamps, coerce sig
                sig_map = {"H": "high", "M": "medium", "L": "low",
                           "high": "high", "medium": "medium", "low": "low"}
                for item in timeline:
                    ts = item.get("t") or item.get("cut_id") or ""
                    if ts.count(":") == 1:
                        ts = "00:" + ts
                    item["t"] = ts
                    item["topic"] = (item.get("topic") or "场景")[:40]
                    item["location"] = item.get("location") or "—"
                    item["sig"] = sig_map.get(item.get("sig", "medium"), "medium")
                    # Drop any unexpected fields (protect against LLM leaking
                    # character names back in under different keys)
                    for bad_key in ("characters", "c", "action", "a", "dialogue", "d"):
                        item.pop(bad_key, None)

            # Coverage backfill: LLM output often truncates at max_output_tokens
            # for long movies, leaving the final act without timeline entries.
            # For any source scene past the LLM output's last timestamp, add a
            # generic (character-stripped) entry so downstream narration still
            # covers the ending.
            def _ts_to_sec(ts):
                if not isinstance(ts, str):
                    return -1
                parts = ts.strip().split(":")
                try:
                    if len(parts) == 2:
                        return int(parts[0]) * 60 + float(parts[1])
                    if len(parts) == 3:
                        return (
                            int(parts[0]) * 3600
                            + int(parts[1]) * 60
                            + float(parts[2])
                        )
                except ValueError:
                    return -1
                return -1

            if timeline:
                last_tl_sec = max(
                    (_ts_to_sec(it.get("t", "")) for it in timeline), default=-1
                )
                missing_tail = []
                for s in all_enhanced:
                    ts = s.get("cut_id", "")
                    sec = _ts_to_sec(ts)
                    if sec < 0 or sec <= last_tl_sec:
                        continue
                    missing_tail.append({
                        "t": ts,
                        "topic": "场景",
                        "location": "—",
                        "sig": s.get("significance", "medium"),
                    })
                if missing_tail:
                    timeline.extend(missing_tail)
                    # Re-sort so downstream time-range filters work
                    timeline.sort(key=lambda it: _ts_to_sec(it.get("t", "")))
                    pipeline.progress_step(
                        step, 96,
                        f"Backfilled {len(missing_tail)} tail timeline entries "
                        f"(LLM truncated after {last_tl_sec:.0f}s)",
                    )

            with open(timeline_path, "w", encoding="utf-8") as f:
                json.dump(timeline, f, ensure_ascii=False, indent=2)

            pipeline.progress_step(step, 97, f"Topic timeline: {len(timeline)} entries")

        pipeline.complete_step(
            step,
            summary=(
                f"{len(all_enhanced)} enhanced scenes from {total_chunks} chunks, "
                f"topic timeline ready\nMaster analysis: {len(master_analysis)} chars"
            ),
        )

    except Exception as exc:
        pipeline.fail_step(step, str(exc))

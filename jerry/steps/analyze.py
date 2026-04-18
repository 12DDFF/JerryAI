"""Analyze each video chunk with Gemini — extract per-shot scene data."""
import json
import os

from jerry.pipeline import Pipeline
from jerry import llm

# Scene analysis prompt — produces useful data for narration generation
PROMPT_TEMPLATE = '''你是专业影视内容分析师。这是电影《{movie_name}》的一个片段。

将视频按"叙事节点"分析——每一个角色做的**具体动作**或**具体对话**都是一个独立节点。

输出JSON数组：
[{{"t":"MM:SS","a":"场景描述","d":"台词或null","c":["角色名"],"s":"H/M/L"}}]

=== 字段要求 ===

**t：时间戳（最关键的字段）**
- t 必须是这一条叙事节点里**描述的那个动作／对话实际发生的那一秒**，**不是** 场景切入的那一秒。
- **不要**把前置的空镜、过场、建立镜头的时间戳当作 t。
- 如果一个场景里从镜头切入到具体动作发生中间有 5-10 秒的建立镜头，t 应该标记在**动作发生时**，不是切入时。
- 例：
  - 镜头 02:25 切到某个场景（建立镜头，空境，人群走动）
  - 到 02:35 才出现主要人物的具体动作
  - 到 02:40 才有对白
  - → t 应该是 "02:40"（对白发生的那一秒），不是 "02:25"（镜头切入）
- 如果一个"场景"里有多个独立动作／对话（比如先建立场景，再一段对白，再反应），**拆成多条节点**，每条有自己的 t。

**a：节点描述（中文，30-50字）**
- 必须包含：谁在做什么（用角色名）、在哪里、为什么重要。
- 例（通用格式）："[角色A]在[地点]做[具体动作]，[角色B]向他讲述[某事]，[角色A]的反应暗示了某种心理。"
- 不要写："男子说话"这种没有具体角色和动作的空描述。

**d：台词（中文）**
- 这个节点里的核心对白。纯动作节点填 null。
- 如果一个对话场景很长，拆成多个节点，每条 d 是那一节点的台词。

**c：角色名（极其重要 — 读画面上的标签，不要猜）**

视频中**主要角色的脸上会出现绿色边框 + 中文名字标签**（画面上直接印出来的中文人名）。这些标签是**事实来源**。

**硬性规则**：
1. 如果一个角色在画面上有标签，**必须**使用那个标签里的名字，不能改成别的名字。
2. 如果一个角色**没有标签**（比如龙套、背景人物、不重要的小角色），**不要编造名字**。用通用描述如"某男子"、"某女子"、"帮派成员"、"警察"、"服务员"、"路人"等。
3. **不要**根据你对电影的预先印象猜测谁是谁。
4. **不要**把没有标签的人物归到某个有标签的角色名下。比如一个没有标签的年轻男子不应被称为某个已经出现过标签的角色名。
5. 如果一段场景里有多个人物，只给画面上**真的出现标签的人物**写真名，其他用通用描述。
6. 如果整段场景里没有任何角色出现标签，`c` 填空数组 `[]`，描述里用通用词。

同一人跨场景用同一名字（来自标签）。

**s：重要性**
- H=关键剧情转折/情感高潮（枪击、揭秘、死亡、反转）
- M=推动剧情/揭示信息（对白、动机、关系揭示）
- L=过场/铺垫（空境、建立镜头、氛围）

=== 密度控制 ===
- 每分钟 5-8 个节点。25 分钟片段 ≈ 125-200 条。
- 宁可多拆几条、让 t 更精确，也不要把多个动作压缩成一条大场景。
- 建立镜头／过场可以单独成一条（用 L 重要性标记），让后面的动作节点有自己精确的 t。

=== 其他规则 ===
- 覆盖整个片段，按时间顺序
- 字段值中不要用双引号"，用单引号'
- 只输出JSON数组'''


def run(pipeline: Pipeline):
    """Upload each chunk to Gemini, analyze scenes, save per-chunk JSON."""
    step = "analyze"
    try:
        pipeline.start_step(step, "Scanning chunks...")

        # Build prompt with movie name for better character recognition
        movie_name = pipeline.settings.get("name", "未知电影")
        prompt = PROMPT_TEMPLATE.format(movie_name=movie_name)

        # Gather chunk files, sorted by number. Prefer labeled variants
        # (chunk_N_labeled.mp4) when face_recog has produced them — these
        # have character names burned on faces so Gemini sees ground truth.
        all_files = os.listdir(pipeline.chunks_dir)

        def _chunk_num(fn):
            # fn is "chunk_1.mp4" or "chunk_1_labeled.mp4"
            return int(fn.replace("chunk_", "").split("_")[0].split(".")[0])

        raw_chunks = {
            _chunk_num(f): f for f in all_files
            if f.startswith("chunk_") and f.endswith(".mp4")
            and "_labeled" not in f
        }
        labeled_chunks = {
            _chunk_num(f): f for f in all_files
            if f.startswith("chunk_") and f.endswith("_labeled.mp4")
        }

        chunk_files = []
        using_labeled = 0
        for n in sorted(raw_chunks.keys()):
            if n in labeled_chunks:
                chunk_files.append(labeled_chunks[n])
                using_labeled += 1
            else:
                chunk_files.append(raw_chunks[n])
        if using_labeled:
            pipeline.progress_step(
                step, 1,
                f"Using {using_labeled}/{len(chunk_files)} labeled chunks "
                "(face_recog output)",
            )

        if not chunk_files:
            pipeline.fail_step(step, "No chunk mp4 files found in chunks_dir")
            return

        total_scenes = 0
        num_chunks = len(chunk_files)

        # Separate already-done chunks so we only dispatch work for pending ones.
        pending = []  # [(idx, filename), ...]
        for idx, filename in enumerate(chunk_files):
            chunk_num = _chunk_num(filename)
            out_json = pipeline.scenes_dir / f"chunk_{chunk_num}_scenes.json"
            if out_json.exists() and out_json.stat().st_size > 5000:
                with open(out_json, "r", encoding="utf-8") as f:
                    existing = json.load(f)
                n = len(existing) if isinstance(existing, list) else 0
                total_scenes += n
                pipeline.progress_step(
                    step, int(((idx + 1) / num_chunks) * 100),
                    f"Chunk {chunk_num} already done ({n} scenes), skipping",
                )
            else:
                pending.append((idx, filename))

        from jerry.config import GEMINI_VIDEO_MODEL
        from concurrent.futures import ThreadPoolExecutor, as_completed

        # Each worker handles one chunk end-to-end (upload → analyze → save →
        # delete). Run 2 workers in parallel so chunk N's Gemini video call
        # overlaps chunk N+1's upload/processing. Going higher risks hitting
        # the Files API simultaneous-active quota.
        def _process_chunk(idx, filename):
            chunk_num = _chunk_num(filename)
            chunk_path = pipeline.chunks_dir / filename
            out_json = pipeline.scenes_dir / f"chunk_{chunk_num}_scenes.json"
            size_mb = chunk_path.stat().st_size / 1024 / 1024
            video_file = None
            try:
                video_file = llm.upload_video(str(chunk_path))
                response = llm.call_gemini_video(
                    video_file, prompt, model=GEMINI_VIDEO_MODEL,
                )
                raw = response.text.strip() if response.text else ""
                if not raw:
                    return chunk_num, None, "Gemini returned empty response"
                raw_path = pipeline.scenes_dir / f"chunk_{chunk_num}_raw.txt"
                raw_path.write_text(raw, encoding="utf-8")
                scenes, parse_err = llm.parse_json(raw)
                if scenes is None:
                    return chunk_num, None, f"parse failed ({parse_err})"
                if isinstance(scenes, list) and len(scenes) > 5:
                    cleaned = list(scenes)
                    while len(cleaned) > 1 and cleaned[-1].get("a") == cleaned[-2].get("a"):
                        cleaned.pop()
                    scenes = cleaned
                with open(out_json, "w", encoding="utf-8") as f:
                    json.dump(scenes, f, ensure_ascii=False, indent=2)
                n = len(scenes) if isinstance(scenes, list) else 0
                return chunk_num, n, f"{size_mb:.0f}MB"
            finally:
                if video_file is not None:
                    llm.delete_video(video_file)

        if pending:
            workers = min(2, len(pending))
            pipeline.progress_step(
                step, 2,
                f"Analyzing {len(pending)} chunks with {workers} parallel workers",
            )
            done_count = 0
            failures = []
            with ThreadPoolExecutor(max_workers=workers) as ex:
                futs = {ex.submit(_process_chunk, i, f): (i, f) for i, f in pending}
                for fut in as_completed(futs):
                    idx, filename = futs[fut]
                    try:
                        chunk_num, n, info = fut.result()
                    except Exception as e:
                        chunk_num = _chunk_num(filename)
                        n, info = None, f"exception: {str(e)[:100]}"
                    done_count += 1
                    if n is None:
                        failures.append(f"Chunk {chunk_num}: {info}")
                        pipeline.progress_step(
                            step,
                            int(2 + (done_count / len(pending)) * 96),
                            f"Chunk {chunk_num} FAILED — {info}",
                        )
                    else:
                        total_scenes += n
                        pipeline.progress_step(
                            step,
                            int(2 + (done_count / len(pending)) * 96),
                            f"Chunk {chunk_num} done — {n} scenes ({info})",
                        )

            if failures:
                pipeline.fail_step(step, "; ".join(failures))
                return

        pipeline.complete_step(
            step,
            summary=f"{total_scenes} scenes across {num_chunks} chunks",
        )

    except Exception as exc:
        pipeline.fail_step(step, str(exc))

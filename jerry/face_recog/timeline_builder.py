"""Merge face detections + cast embeddings into a per-frame timeline.

Per-face labeling with nearest-neighbor + margin:
  - For each face, compute min distance to EACH cast member's headshots.
  - Label the face with the closest actor's character name IFF:
      * distance < ABS_THRESHOLD  (face is actually this actor)
      * best_dist + MARGIN < second_best_dist  (clearly this one, not a
        lookalike)
  - Otherwise → no label (filters ambiguous cases).

Chinese character names are preferred — parsed from master_analysis.txt
("阮经天 饰 陈桂林" style mentions) and override the English TMDB names.
"""
import json
import pickle
import re
from pathlib import Path

import numpy as np


# Per-face thresholds (euclidean on L2-normalized embeddings).
# Tuned to balance recall (catch all real faces) vs precision (no wrong labels).
ABS_THRESHOLD = 1.10       # face must be at least this close to best actor
MARGIN = 0.08              # best actor must beat 2nd-best by this much


def _extract_chinese_names(master_text, actors):
    """For each actor, find their Chinese character name in master_analysis.

    Looks for common patterns:
      "阮经天 饰 陈桂林"
      "阮经天（饰）陈桂林"
      "阮经天饰演陈桂林"
      "陈桂林（阮经天 饰）"

    Returns dict: actor_name → character_name (Chinese) or None if not found.
    """
    QUOTES_OPEN = "\"'“‘「『"
    QUOTES_CLOSE = "\"'”’」』"

    # Generic role/relation words — not useful as character names. Drop these
    # if they're the adjacent plain-Chinese block, and fall back to a nearby
    # quoted nickname instead.
    GENERIC_ROLES = {
        "小弟", "大哥", "先生", "女士", "小姐", "夫人", "老爷", "阿姨",
        "小孩", "母亲", "父亲", "兄弟", "姐妹", "警察", "医生", "老师",
        "护士", "司机", "老板", "老婆", "老公", "妻子", "丈夫", "女儿",
        "儿子", "朋友", "同事", "队长", "队员", "保镖", "手下", "部下",
        "继女", "继子", "岳父", "岳母", "女朋友", "男朋友", "情人",
    }

    def _plain_adjacent(window):
        """Return the plain Chinese-char block directly before end of window.

        If the run is 2-4 chars, use all (typical Chinese name length).
        If 5-20 chars (descriptive phrases like "主角陈桂林" or
        "建立了主角陈桂林"), trim leading prefix words and fall back to the
        last 2-4 chars — Chinese character names cluster at the end of the
        phrase immediately before the "(actor 饰)" marker.
        """
        chars = []
        for ch in reversed(window):
            if "\u4e00" <= ch <= "\u9fff" or ch == "·":
                chars.append(ch)
            else:
                break
        if not chars:
            return None
        full = "".join(reversed(chars))
        if 2 <= len(full) <= 4:
            return full
        if 5 <= len(full) <= 30:
            # Strip common prefixes like "主角/配角/男主/女主/反派/角色" that
            # precede the actual name.
            PREFIXES = (
                "主角色", "配角色", "主角", "配角",
                "男主角", "女主角", "男配角", "女配角",
                "男主", "女主", "反派", "角色", "由",
            )
            trimmed = full
            changed = True
            while changed:
                changed = False
                for p in PREFIXES:
                    if trimmed.startswith(p) and len(trimmed) > len(p) + 1:
                        trimmed = trimmed[len(p):]
                        changed = True
                        break
            if 2 <= len(trimmed) <= 4:
                return trimmed
            # Still too long — take the last 3 chars as a best-guess
            return full[-3:]
        return None

    def _last_quoted(window, max_end_distance):
        """Return most-recently-closed quoted name within max_end_distance
        of the window's end (i.e., close to `pos`)."""
        for oq, cq in zip(QUOTES_OPEN, QUOTES_CLOSE):
            if cq not in window:
                continue
            cq_idx = window.rfind(cq)
            # Only accept if the close-quote is near the end of the window
            if len(window) - cq_idx > max_end_distance:
                continue
            oq_idx = window.rfind(oq, 0, cq_idx)
            if oq_idx < 0 or not (0 < cq_idx - oq_idx - 1 <= 8):
                continue
            inner = window[oq_idx + 1:cq_idx].strip()
            if inner and all(
                "\u4e00" <= c <= "\u9fff" or c == "·" for c in inner
            ):
                return inner
        return None

    def _last_bold(window):
        """Return the last markdown-bold (`**X**`) Chinese name near end."""
        import re as _re
        m = _re.findall(r"\*\*([\u4e00-\u9fff·]{2,6})\*\*", window)
        if m:
            last = m[-1]
            if last not in GENERIC_ROLES:
                return last
        return None

    def _name_before(pos):
        """Priority:
          1. Plain adjacent Chinese block (if not a generic role word).
          2. Markdown bold (`**X**`) within the lookback window.
          3. Quote ending ≤ 10 chars before pos (catches "金毛"小弟 pattern).
          4. Plain adjacent even if generic (last resort).
        """
        window = master_text[max(0, pos - 50):pos]

        plain = _plain_adjacent(window)
        if plain and plain not in GENERIC_ROLES:
            return plain

        # Markdown bold — catches "**陈桂林** (阮经天 饰)" style entries
        bold = _last_bold(window)
        if bold:
            return bold

        # Plain is missing or generic — look for a tight quoted nickname
        quoted = _last_quoted(window, max_end_distance=10)
        if quoted:
            return quoted

        # Last resort: return the generic plain if nothing else found
        return plain

    result = {}
    for actor in actors:
        name = None
        # Look for "（actor" or "(actor" that's followed by 饰 within ~10 chars
        for open_paren in ("（", "("):
            needle = f"{open_paren}{actor}"
            pos = 0
            while True:
                idx = master_text.find(needle, pos)
                if idx < 0:
                    break
                tail = master_text[idx + len(needle): idx + len(needle) + 10]
                if "饰" in tail:
                    cand = _name_before(idx)
                    if cand:
                        name = cand
                        break
                pos = idx + 1
            if name:
                break
        result[actor] = name
    return result


def build_timeline(
    face_recog_dir,
    master_analysis_path=None,
    abs_threshold=ABS_THRESHOLD,
    margin=MARGIN,
):
    """Build per-frame face-label timeline via per-face nearest-neighbor.

    Returns (path, stats).
    """
    face_recog_dir = Path(face_recog_dir)
    with open(face_recog_dir / "all_faces.pkl", "rb") as f:
        all_faces = pickle.load(f)
    with open(face_recog_dir / "cast_headshots" / "cast_embeddings.pkl", "rb") as f:
        cast_emb = pickle.load(f)

    # Stack all cast embeddings + parallel metadata (actor name + character)
    stacked_embs = []
    actor_per_emb = []
    actor_to_chinese = {}
    if master_analysis_path and Path(master_analysis_path).exists():
        master_text = Path(master_analysis_path).read_text(encoding="utf-8")
        actor_to_chinese = _extract_chinese_names(
            master_text, [c["actor"] for c in cast_emb]
        )

    actor_to_character_en = {}
    for cast in cast_emb:
        actor_to_character_en[cast["actor"]] = cast["character"]
        for e in cast["embeddings"]:
            stacked_embs.append(e)
            actor_per_emb.append(cast["actor"])
    if not stacked_embs:
        raise RuntimeError("No cast embeddings available")
    stacked_embs = np.stack(stacked_embs)
    actor_per_emb = np.array(actor_per_emb)

    # ── Self-enrichment pass ──
    # For actors with only 1-2 TMDB headshots, find high-confidence in-movie
    # faces and add their embeddings as additional references. This makes
    # subsequent verification more forgiving for actors with weak priors.
    def _embed_distances(embs_stack, face_emb):
        return np.linalg.norm(embs_stack - face_emb, axis=1)

    # First pass: tight threshold for enrichment candidates
    ENRICH_TIGHT = 0.85
    enrichment = {}  # actor → [extra embeddings]
    for face in all_faces:
        fe = face.get("embedding")
        if fe is None:
            continue
        dists = _embed_distances(stacked_embs, fe)
        best_idx = int(dists.argmin())
        if dists[best_idx] < ENRICH_TIGHT:
            actor = str(actor_per_emb[best_idx])
            enrichment.setdefault(actor, []).append(fe)

    # Add enriched embeddings to the stack (capped to avoid bloat)
    MAX_ENRICH_PER_ACTOR = 8
    for actor, extras in enrichment.items():
        # Take spatially-diverse samples (greedy farthest-first)
        if len(extras) > MAX_ENRICH_PER_ACTOR:
            picked = [extras[0]]
            remaining = extras[1:]
            while len(picked) < MAX_ENRICH_PER_ACTOR and remaining:
                picked_arr = np.stack(picked)
                best_d = -1; best_i = 0
                for i, e in enumerate(remaining):
                    mind = float(np.linalg.norm(picked_arr - e, axis=1).min())
                    if mind > best_d:
                        best_d = mind; best_i = i
                picked.append(remaining.pop(best_i))
            extras = picked
        for e in extras:
            stacked_embs = np.concatenate([stacked_embs, e[None, :]], axis=0)
            actor_per_emb = np.concatenate([actor_per_emb, np.array([actor])], axis=0)
    enrich_count = sum(len(v) for v in enrichment.values())

    # Per-face verification: find nearest cast actor + check margin.
    # Vectorized across all faces: (N_faces, N_embs) distance matrix reduced
    # to per-actor min via segment-min. ~10x faster than the Python loop on
    # long movies (4-6k faces × 150+ cast embeddings).
    verified_faces = []
    skipped_abs = 0
    skipped_margin = 0
    skipped_no_emb = 0

    # Build flat arrays for vectorized ops
    face_embs = []
    face_refs = []
    for face in all_faces:
        emb = face.get("embedding")
        if emb is None:
            skipped_no_emb += 1
            continue
        face_embs.append(emb)
        face_refs.append(face)
    if not face_embs:
        verified_faces = []
        face_refs = []
    face_embs_arr = np.stack(face_embs) if face_embs else np.zeros((0, stacked_embs.shape[1]))

    # (N_faces, N_embs) distance matrix
    # Use matmul trick since embeddings are unit-norm: dist = sqrt(2 - 2*cos)
    # But safer to compute explicit L2 so threshold semantics stay identical.
    if face_embs_arr.shape[0] > 0:
        # Chunk to avoid (N,M,512) memory blowup on huge movies
        CHUNK = 1024
        all_dists = np.empty((face_embs_arr.shape[0], stacked_embs.shape[0]), dtype=np.float32)
        for i in range(0, face_embs_arr.shape[0], CHUNK):
            chunk = face_embs_arr[i:i + CHUNK]
            # Broadcasting (C,1,D) - (1,M,D) → (C,M,D)
            diff = chunk[:, None, :] - stacked_embs[None, :, :]
            all_dists[i:i + CHUNK] = np.linalg.norm(diff, axis=2)
    else:
        all_dists = np.empty((0, stacked_embs.shape[0]), dtype=np.float32)

    # Reduce per-actor: min distance across that actor's headshot embeddings
    actor_ids = np.asarray(actor_per_emb)
    unique_actors_list = sorted(set(actor_ids.tolist()))
    # Shape: (N_faces, N_unique_actors)
    if all_dists.shape[0] > 0 and unique_actors_list:
        per_actor = np.full(
            (all_dists.shape[0], len(unique_actors_list)), 99.0, dtype=np.float32
        )
        for ai, a in enumerate(unique_actors_list):
            cols = np.where(actor_ids == a)[0]
            if cols.size > 0:
                per_actor[:, ai] = all_dists[:, cols].min(axis=1)
    else:
        per_actor = np.zeros((0, 0), dtype=np.float32)

    for fi, face in enumerate(face_refs):
        row = per_actor[fi]
        # Top two actors by distance
        if row.size >= 2:
            # argpartition is O(n) vs argsort's O(n log n)
            top2 = np.argpartition(row, 1)[:2]
            if row[top2[0]] > row[top2[1]]:
                top2 = top2[::-1]
            best_actor = unique_actors_list[top2[0]]
            best_dist = float(row[top2[0]])
            second_dist = float(row[top2[1]])
        elif row.size == 1:
            best_actor = unique_actors_list[0]
            best_dist = float(row[0])
            second_dist = 99.0
        else:
            continue

        if best_dist > abs_threshold:
            skipped_abs += 1
            continue
        if second_dist - best_dist < margin:
            skipped_margin += 1
            continue

        # Pick display name — prefer Chinese from master, fall back to TMDB's English
        display_name = (
            actor_to_chinese.get(best_actor)
            or actor_to_character_en.get(best_actor, best_actor)
        )

        verified_faces.append({
            "frame_idx": face["frame_idx"],
            "ts_sec": face["ts_sec"],
            "bbox": face["bbox"],
            "name": display_name,
            "actor": best_actor,
            "best_distance": best_dist,
            "margin": second_dist - best_dist,
        })

    # Group by frame
    by_frame = {}
    for f in verified_faces:
        by_frame.setdefault(f["frame_idx"], []).append(f)

    timeline = []
    for frame_idx in sorted(by_frame.keys()):
        faces = by_frame[frame_idx]
        timeline.append({
            "frame_idx": frame_idx,
            "ts_sec": faces[0]["ts_sec"],
            "faces": [
                {"name": f["name"], "bbox": f["bbox"]}
                for f in faces
            ],
        })

    out = face_recog_dir / "face_timeline.json"
    out.write_text(
        json.dumps(timeline, ensure_ascii=False),
        encoding="utf-8",
    )

    stats = {
        "total_faces": len(all_faces),
        "verified": len(verified_faces),
        "self_enriched_refs": enrich_count,
        "skipped_abs_threshold": skipped_abs,
        "skipped_margin": skipped_margin,
        "skipped_no_emb": skipped_no_emb,
        "timeline_frames": len(timeline),
        "name_mapping": {
            a: actor_to_chinese.get(a) or actor_to_character_en.get(a)
            for a in unique_actors_list
        },
    }
    (face_recog_dir / "timeline_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return out, stats

"""Face Recognition step — runs before Analyze.

Orchestrates:
  A. Extract face detections + ArcFace embeddings from the movie
  B. Cluster embeddings (HDBSCAN + centroid-merge)
  C. Fetch cast + reference headshots from TMDB
  D. Match clusters to cast by embedding similarity

Outputs (inside <project>/face_recog/):
  - all_faces.pkl          — per-detection records
  - cluster_index.json     — clusters with thumbnails
  - clusters/              — thumbnail images per cluster
  - cast.json              — cast list from TMDB
  - cast_embeddings.pkl    — cast headshot embeddings
  - match_candidates.json  — per-cluster match results
"""
import json
from pathlib import Path

from jerry.pipeline import Pipeline
from jerry.face_recog.arcface_extractor import extract_faces
from jerry.face_recog.clusterer import cluster_faces
from jerry.face_recog.cast_fetcher import fetch_cast
from jerry.face_recog.matcher import build_cast_embeddings, match_clusters_to_cast
from jerry.face_recog.timeline_builder import build_timeline
from jerry.face_recog.labeler import burn_labels


def run(pipeline: Pipeline):
    step = "face_recog"
    try:
        pipeline.start_step(step, "Starting face recognition...")

        movie_path = pipeline.video_dir / "movie.mp4"
        if not movie_path.exists():
            pipeline.fail_step(step, "movie.mp4 not found (run Split step first)")
            return

        face_dir = pipeline.project_dir / "face_recog"
        face_dir.mkdir(exist_ok=True)

        movie_name = pipeline.settings.get("name", "")
        year = pipeline.settings.get("year")
        sample_fps = float(pipeline.settings.get("face_sample_fps", 1.0))
        min_face_size = int(pipeline.settings.get("min_face_size", 50))

        # ── A. Extract faces + embeddings ──
        all_faces_path = face_dir / "all_faces.pkl"
        if all_faces_path.exists() and all_faces_path.stat().st_size > 1000:
            pipeline.progress_step(step, 20, "Face extraction cached, skipping")
        else:
            def prog_a(pct, msg):
                pipeline.progress_step(step, int(pct * 0.5), f"[extract] {msg}")
            extract_faces(
                movie_path, face_dir,
                sample_fps=sample_fps,
                min_face_size=min_face_size,
                progress_fn=prog_a,
            )

        # ── B. Cluster ──
        cluster_path = face_dir / "cluster_index.json"
        if cluster_path.exists() and cluster_path.stat().st_size > 100:
            pipeline.progress_step(step, 55, "Clustering cached, skipping")
        else:
            def prog_b(pct, msg):
                pipeline.progress_step(step, 50 + int(pct * 0.2), f"[cluster] {msg}")
            cluster_faces(
                all_faces_path, face_dir,
                min_cluster_size=int(pipeline.settings.get("face_min_cluster", 8)),
                merge_threshold=float(pipeline.settings.get("face_merge_thresh", 0.85)),
                progress_fn=prog_b,
            )

        # ── C. Fetch cast from TMDB ──
        cast_dir = face_dir / "cast_headshots"
        cast_json = cast_dir / "cast.json"
        if cast_json.exists() and cast_json.stat().st_size > 100:
            pipeline.progress_step(step, 72, "Cast list cached, skipping fetch")
            cast_records = json.loads(cast_json.read_text(encoding="utf-8"))
        else:
            pipeline.progress_step(
                step, 72, f"Fetching cast for '{movie_name}' from TMDB..."
            )
            try:
                cast_records = fetch_cast(movie_name, year=year, out_dir=cast_dir)
            except Exception as e:
                pipeline.fail_step(
                    step,
                    f"TMDB cast fetch failed for '{movie_name}': {e}. "
                    "Check movie name spelling, year, and TMDB API key in settings.",
                )
                return

        # ── D. Embed cast + match ──
        cast_emb_path = cast_dir / "cast_embeddings.pkl"
        if cast_emb_path.exists() and cast_emb_path.stat().st_size > 1000:
            pipeline.progress_step(step, 82, "Cast embeddings cached")
            import pickle
            with open(cast_emb_path, "rb") as f:
                cast_emb = pickle.load(f)
        else:
            pipeline.progress_step(
                step, 82, f"Embedding {len(cast_records)} cast headshots..."
            )
            cast_emb = build_cast_embeddings(cast_records, cast_emb_path)

        pipeline.progress_step(step, 92, "Matching clusters to cast...")
        results = match_clusters_to_cast(cluster_path, cast_emb)

        match_path = face_dir / "match_candidates.json"
        match_path.write_text(
            json.dumps(results, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        # Summary stats
        high = sum(1 for r in results if r["tier"] == "high")
        medium = sum(1 for r in results if r["tier"] == "medium")
        none = sum(1 for r in results if r["tier"] == "none")

        # Auto-consolidate: for clusters that best-match to the same actor,
        # carry the high-confidence name down to low-confidence clusters of
        # the same actor. (Fragments of the same person in different lighting.)
        actor_high_conf = {}
        for r in results:
            if r["tier"] == "high":
                actor_high_conf[r["best"]["actor"]] = r["best"]["character"]
        for r in results:
            if r["tier"] != "high":
                act = r["best"]["actor"]
                if act in actor_high_conf:
                    r["auto_consolidated"] = True
                    r["resolved_character"] = actor_high_conf[act]
                else:
                    r["auto_consolidated"] = False
                    r["resolved_character"] = None
            else:
                r["auto_consolidated"] = False
                r["resolved_character"] = r["best"]["character"]

        match_path.write_text(
            json.dumps(results, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        # ── E. Build per-frame face timeline + burn labels on each chunk ──
        pipeline.progress_step(step, 95, "Building face timeline...")
        master_path = pipeline.scenes_dir / "master_analysis.txt"
        tl_path, tl_stats = build_timeline(
            face_dir,
            master_analysis_path=master_path if master_path.exists() else None,
        )
        pipeline.progress_step(
            step, 96,
            f"Timeline: {tl_stats['verified']} verified faces "
            f"(+{tl_stats.get('self_enriched_refs', 0)} self-enriched refs)",
        )

        # Burn labels onto each chunk in chunks/ dir as chunk_N_labeled.mp4.
        # The analyze step prefers these labeled chunks over raw when present.
        import os as _os, re as _re
        # Match chunk_N.mp4 strictly (ignore stray files like chunk_1_test.mp4)
        chunk_pat = _re.compile(r"^chunk_(\d+)\.mp4$")
        chunk_files = []
        for f in _os.listdir(pipeline.chunks_dir):
            m = chunk_pat.match(f)
            if m:
                chunk_files.append((int(m.group(1)), f))
        chunk_files.sort()
        chunk_files = [f for _, f in chunk_files]
        # Compute chunk N's starting offset in the full movie (seconds). Splits
        # are uniform `config.CHUNK_DURATION_SEC` chunks, so chunk N (1-indexed
        # via the filename) starts at `(N-1) * chunk_sec`. The labeler needs
        # this to look up the whole-movie timeline correctly — otherwise the
        # chunk's frame_idx=0 falls back to chunk 1's labels.
        from jerry import config as _cfg
        chunk_sec = _cfg.CHUNK_DURATION_SEC
        for i, chunk_fn in enumerate(chunk_files):
            src = pipeline.chunks_dir / chunk_fn
            dst = pipeline.chunks_dir / chunk_fn.replace(".mp4", "_labeled.mp4")
            if dst.exists() and dst.stat().st_size > src.stat().st_size * 0.5:
                continue  # already labeled
            # Parse chunk number from filename (chunk_N.mp4) to compute start_sec
            m = chunk_pat.match(chunk_fn)
            chunk_num = int(m.group(1)) if m else (i + 1)
            start_sec = (chunk_num - 1) * chunk_sec
            pct = 96 + int(((i + 1) / len(chunk_files)) * 3)
            pipeline.progress_step(
                step, pct,
                f"Burning labels on {chunk_fn} ({i+1}/{len(chunk_files)}, "
                f"start={start_sec}s)...",
            )
            try:
                burn_labels(src, tl_path, dst, start_sec=start_sec)
            except Exception as e:
                pipeline.progress_step(
                    step, pct,
                    f"Label burn failed for {chunk_fn}: {str(e)[:100]}",
                )

        pipeline.complete_step(
            step,
            summary=(
                f"{len(results)} clusters, {len(cast_records)} cast — "
                f"{high} high / {medium} medium / {none} unmatched — "
                f"{tl_stats['verified']} verified face labels burned into {len(chunk_files)} chunks"
            ),
        )

    except Exception as exc:
        pipeline.fail_step(step, str(exc))

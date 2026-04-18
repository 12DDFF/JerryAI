"""Match face clusters (from our movie) to cast members (with reference headshots).

Strategy:
 1. For each cast member, extract ArcFace embeddings from their headshots.
 2. For each cluster, compute similarity to every cast member.
 3. Best match per cluster → assign if confidence above threshold.

Thresholds (L2-euclidean on L2-normalized embeddings, smaller = more similar):
 - high confidence:  distance < 0.9  (cosine sim > 0.60)
 - medium:           distance < 1.1
 - low (no match):   distance >= 1.1 → leave unlabeled
"""
import json
import pickle
from pathlib import Path

import cv2
import numpy as np

from jerry.face_recog.arcface_extractor import FaceEngine


def _imread_unicode(path):
    """cv2.imread that handles Unicode paths on Windows."""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:
        return None


def _embed_headshot(engine, img_path):
    """Detect face in a headshot image + return its ArcFace embedding.

    Headshots can have multiple faces (rare but possible); we take the largest.
    """
    img = _imread_unicode(img_path)
    if img is None:
        return None
    dets, kpss = engine.detect(img)
    if len(dets) == 0:
        return None
    # Pick largest face (most likely the actor, not background)
    sizes = (dets[:, 2] - dets[:, 0]) * (dets[:, 3] - dets[:, 1])
    best_idx = int(sizes.argmax())
    embs, keep = engine.embed(img, [kpss[best_idx]])
    if len(embs) == 0:
        return None
    return embs[0]


def build_cast_embeddings(cast_records, out_path):
    """For each cast member, compute ArcFace embeddings of all their headshots.

    Saves pickle: [{actor, character, embeddings: [...], source_paths: [...]}]
    """
    engine = FaceEngine()
    enriched = []
    for c in cast_records:
        embs = []
        sources = []
        for p in c.get("headshot_paths", []):
            e = _embed_headshot(engine, p)
            if e is not None:
                embs.append(e)
                sources.append(p)
        if embs:
            enriched.append({
                "actor": c["actor"],
                "character": c["character"],
                "embeddings": np.stack(embs),
                "source_paths": sources,
            })
    with open(out_path, "wb") as f:
        pickle.dump(enriched, f)
    print(f"[matcher] embedded {len(enriched)} cast members → {out_path}")
    return enriched


def match_clusters_to_cast(
    cluster_index_path,
    cast_embeddings,
    high_thresh=0.9,
    medium_thresh=1.1,
):
    """Match each cluster centroid to the closest cast member.

    Returns list of match records:
      [{
        cluster_id, face_count,
        best: {actor, character, distance},
        tier: "high" | "medium" | "none",
        alternatives: [top 3 candidates with distances]
      }]
    """
    clusters = json.loads(Path(cluster_index_path).read_text(encoding="utf-8"))
    if not cast_embeddings:
        return []

    results = []
    for c in clusters:
        centroid = np.array(c["centroid"])

        # Compute min distance to each cast member
        candidates = []
        for cast in cast_embeddings:
            # Min distance from centroid to any of this actor's headshot embeddings
            dists = np.linalg.norm(cast["embeddings"] - centroid, axis=1)
            min_d = float(dists.min())
            candidates.append({
                "actor": cast["actor"],
                "character": cast["character"],
                "distance": min_d,
            })
        candidates.sort(key=lambda x: x["distance"])

        best = candidates[0]
        if best["distance"] < high_thresh:
            tier = "high"
        elif best["distance"] < medium_thresh:
            tier = "medium"
        else:
            tier = "none"

        results.append({
            "cluster_id": c["cluster_id"],
            "face_count": c["face_count"],
            "thumbnails": c.get("thumbnails", []),
            "best": best,
            "tier": tier,
            "alternatives": candidates[:3],
        })
    return results

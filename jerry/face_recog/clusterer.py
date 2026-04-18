"""HDBSCAN clustering of face embeddings.

Input: all_faces.pkl from extractor.py
Output: clusters directory with:
  - cluster_index.json (summary of each cluster)
  - cluster_<id>/thumb_<n>.jpg (representative thumbnails)

Noise faces (too few appearances) get label -1 and are treated as "extras".
"""
import json
import pickle
import shutil
from pathlib import Path

import numpy as np


def _merge_similar_clusters(grouped, merge_threshold=0.55):
    """Post-process HDBSCAN output: merge clusters whose centroids are very
    close in cosine space (likely same person split across variations).

    Args:
        grouped: dict {cluster_id: [face_dicts, ...]}
        merge_threshold: euclidean distance on L2-normalized embeddings;
            lower = more aggressive merging. 0.55 ≈ cosine similarity 0.85.

    Returns:
        new grouped dict with merged clusters
    """
    if len(grouped) < 2:
        return grouped

    # Compute centroid per cluster
    cluster_ids = sorted(grouped.keys())
    centroids = []
    for cid in cluster_ids:
        embs = np.stack([f["embedding"] for f in grouped[cid]])
        c = embs.mean(axis=0)
        c /= max(np.linalg.norm(c), 1e-6)
        centroids.append(c)
    centroids = np.stack(centroids)

    # Union-find: find pairs below threshold and merge
    parent = {cid: cid for cid in cluster_ids}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    # Pairwise euclidean distance on L2-normalized vectors
    n = len(cluster_ids)
    for i in range(n):
        for j in range(i + 1, n):
            dist = np.linalg.norm(centroids[i] - centroids[j])
            if dist < merge_threshold:
                union(cluster_ids[i], cluster_ids[j])

    # Rebuild grouped dict using roots
    merged = {}
    for cid in cluster_ids:
        root = find(cid)
        merged.setdefault(root, []).extend(grouped[cid])

    # Update face records with new cluster ID
    for root, faces in merged.items():
        for f in faces:
            f["cluster"] = int(root)

    return merged


def _pick_diverse_thumbs(faces, n=3):
    """Pick N visually diverse faces from a cluster (max dissimilarity).

    Strategy: greedy — start with highest-confidence face, then repeatedly
    add the face most dissimilar from already-picked ones.
    """
    if len(faces) <= n:
        return [f for f in faces if f.get("crop_path")]

    # Filter to only faces with saved crops
    with_crops = [f for f in faces if f.get("crop_path")]
    if len(with_crops) <= n:
        return with_crops

    picked = [max(with_crops, key=lambda f: f["det_score"])]
    remaining = [f for f in with_crops if f is not picked[0]]

    while len(picked) < n and remaining:
        # For each remaining face, compute min distance to any picked
        best = None
        best_min_dist = -1
        picked_embs = np.stack([p["embedding"] for p in picked])
        for f in remaining:
            dists = np.linalg.norm(picked_embs - f["embedding"], axis=1)
            min_d = dists.min()
            if min_d > best_min_dist:
                best_min_dist = min_d
                best = f
        picked.append(best)
        remaining.remove(best)

    return picked


def cluster_faces(
    all_faces_path,
    out_dir,
    min_cluster_size=8,
    min_samples=3,
    n_thumbs=3,
    merge_threshold=0.55,
    progress_fn=None,
):
    """Cluster the face embeddings and save cluster metadata + thumbnails.

    Args:
        all_faces_path: path to all_faces.pkl (from extractor)
        out_dir: directory to write clusters/
        min_cluster_size: HDBSCAN min cluster size (characters with fewer
                          appearances become noise). 8 at 2fps ≈ 4 seconds
                          of screen time, so main characters pass easily.
        min_samples: HDBSCAN min_samples (density threshold).
        n_thumbs: how many representative thumbnails per cluster to save.
        progress_fn: optional callback(percentage, message)

    Returns:
        Path to cluster_index.json
    """
    import hdbscan

    out_dir = Path(out_dir)
    clusters_dir = out_dir / "clusters"
    if clusters_dir.exists():
        shutil.rmtree(clusters_dir)
    clusters_dir.mkdir(parents=True)

    with open(all_faces_path, "rb") as f:
        all_faces = pickle.load(f)

    if not all_faces:
        raise RuntimeError("No faces to cluster (all_faces.pkl is empty)")

    if progress_fn:
        progress_fn(0, f"Clustering {len(all_faces)} face embeddings...")

    embeddings = np.stack([f["embedding"] for f in all_faces])

    # HDBSCAN on cosine distance — density-based, no need to know K
    # Using precomputed-distance mode to allow cosine metric cleanly.
    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        metric="euclidean",  # L2 on L2-normalized embeddings ≈ cosine
        cluster_selection_method="eom",
    )
    labels = clusterer.fit_predict(embeddings)

    # Assign cluster labels back to faces
    for face, lbl in zip(all_faces, labels):
        face["cluster"] = int(lbl)

    # Group by cluster (skip -1 noise)
    grouped = {}
    for face in all_faces:
        cid = face["cluster"]
        if cid == -1:
            continue
        grouped.setdefault(cid, []).append(face)

    if progress_fn:
        progress_fn(
            40,
            f"HDBSCAN found {len(grouped)} clusters "
            f"({sum(1 for l in labels if l == -1)} noise faces)",
        )

    # Post-process: merge clusters whose centroids are nearly identical
    # (HDBSCAN tends to over-split when face angle/lighting varies).
    pre_merge_count = len(grouped)
    grouped = _merge_similar_clusters(grouped, merge_threshold=merge_threshold)
    if progress_fn:
        progress_fn(
            55,
            f"After centroid-merge: {len(grouped)} clusters "
            f"(merged {pre_merge_count - len(grouped)} fragments)",
        )

    # For each cluster: compute centroid embedding, pick diverse thumbnails
    cluster_records = []
    for cid, faces in sorted(grouped.items(), key=lambda kv: -len(kv[1])):
        cluster_dir = clusters_dir / f"cluster_{cid:03d}"
        cluster_dir.mkdir(parents=True, exist_ok=True)

        embs = np.stack([f["embedding"] for f in faces])
        centroid = embs.mean(axis=0)
        centroid /= max(np.linalg.norm(centroid), 1e-6)

        # Pick visually diverse thumbnails (max dissimilarity within cluster)
        diverse = _pick_diverse_thumbs(faces, n=n_thumbs)
        thumb_paths = []
        for i, face in enumerate(diverse):
            src = face.get("crop_path")
            if src and Path(src).exists():
                dst = cluster_dir / f"thumb_{i}.jpg"
                shutil.copy(src, dst)
                thumb_paths.append(str(dst.relative_to(out_dir)))

        ts_list = [f["ts_sec"] for f in faces]
        cluster_records.append({
            "cluster_id": cid,
            "face_count": len(faces),
            "timestamp_start": min(ts_list),
            "timestamp_end": max(ts_list),
            "centroid": centroid.tolist(),
            "thumbnails": thumb_paths,
        })

    # Save updated all_faces.pkl with cluster labels
    with open(all_faces_path, "wb") as f:
        pickle.dump(all_faces, f)

    index_path = out_dir / "cluster_index.json"
    with open(index_path, "w", encoding="utf-8") as f:
        json.dump(cluster_records, f, ensure_ascii=False, indent=2)

    if progress_fn:
        progress_fn(
            100,
            f"Saved {len(cluster_records)} cluster records + thumbnails",
        )

    return index_path

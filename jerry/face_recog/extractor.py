"""Sample frames from a video and extract face detections + embeddings.

Uses facenet-pytorch (MTCNN detection + InceptionResnetV1 embeddings).
Embeddings are 512-dim L2-normalized vectors suitable for cosine similarity.
"""
import os
import pickle
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

# facenet-pytorch imports are expensive; load lazily
_mtcnn = None
_resnet = None
_device = None


def _init_models():
    """Load MTCNN + InceptionResnetV1 once. Uses GPU if available."""
    global _mtcnn, _resnet, _device
    if _mtcnn is not None:
        return
    from facenet_pytorch import MTCNN, InceptionResnetV1
    _device = "cuda" if torch.cuda.is_available() else "cpu"
    # MTCNN: keep all faces per frame, small threshold to catch more
    _mtcnn = MTCNN(
        keep_all=True,
        device=_device,
        thresholds=[0.6, 0.7, 0.7],
        min_face_size=50,  # ignore tiny background faces
        post_process=False,
    )
    # VGGFace2-pretrained InceptionResnetV1 gives better embeddings than casia
    _resnet = InceptionResnetV1(pretrained="vggface2").eval().to(_device)


def _to_pil(frame_bgr):
    """cv2 BGR → PIL RGB."""
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def _embed_crops(crops):
    """Run InceptionResnetV1 on a list of PIL crops → list of 512-dim np arrays.

    crops: list of PIL 160x160 RGB images (or raw tensors).
    Returns: np.ndarray of shape (N, 512), L2-normalized.
    """
    if not crops:
        return np.zeros((0, 512), dtype=np.float32)
    # Stack into a tensor [N,3,160,160]
    tensors = []
    for c in crops:
        if isinstance(c, Image.Image):
            # Resize to 160 if needed
            c = c.resize((160, 160))
            arr = np.asarray(c).astype(np.float32) / 255.0
            t = torch.from_numpy(arr).permute(2, 0, 1)  # [3,160,160]
            tensors.append(t)
        elif isinstance(c, torch.Tensor):
            # MTCNN returns tensors already normalized — use as-is
            tensors.append(c.float())
        else:
            raise ValueError(f"Unknown crop type: {type(c)}")
    batch = torch.stack(tensors).to(_device)
    with torch.no_grad():
        emb = _resnet(batch).cpu().numpy()
    # L2 normalize
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    emb = emb / np.clip(norms, 1e-6, None)
    return emb.astype(np.float32)


def extract_faces(
    video_path,
    out_dir,
    sample_fps=2.0,
    save_crops=True,
    progress_fn=None,
):
    """Detect faces + embed across the video at `sample_fps` samples per second.

    Args:
        video_path: input movie file
        out_dir: directory to write cache files and face crops
        sample_fps: how many frames per second to sample (default 2)
        save_crops: whether to save face crop jpgs (needed for cluster thumbnails)
        progress_fn: optional callback(percentage, message)

    Returns:
        Path to all_faces.pkl
    """
    _init_models()

    video_path = Path(video_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    crops_dir = out_dir / "crops"
    if save_crops:
        crops_dir.mkdir(exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration_sec = total_frames / src_fps if src_fps else 0

    stride = max(1, int(round(src_fps / sample_fps)))
    n_samples = total_frames // stride

    if progress_fn:
        progress_fn(
            0,
            f"Face extraction: {duration_sec:.0f}s video, "
            f"sampling every {stride} frames (~{n_samples} samples)",
        )

    all_faces = []
    frame_idx = 0
    processed = 0
    face_id_counter = 0

    # Batch frames for faster MTCNN processing
    BATCH_SIZE = 8
    batch_frames = []
    batch_meta = []

    def flush_batch():
        nonlocal face_id_counter
        if not batch_frames:
            return
        pil_frames = [_to_pil(f) for f in batch_frames]
        # MTCNN batched detect: returns lists with None entries for empty frames
        boxes_batch, probs_batch = _mtcnn.detect(pil_frames, landmarks=False)
        faces_batch = _mtcnn.extract(pil_frames, boxes_batch, save_path=None)

        # Normalize outputs to same length as input; each entry may be None or array
        n = len(batch_frames)
        if boxes_batch is None:
            boxes_batch = [None] * n
        if probs_batch is None:
            probs_batch = [None] * n
        if faces_batch is None:
            faces_batch = [None] * n

        for idx in range(n):
            frame_bgr = batch_frames[idx]
            meta = batch_meta[idx]
            boxes = boxes_batch[idx]
            probs = probs_batch[idx]
            faces = faces_batch[idx]

            if boxes is None or faces is None:
                continue
            # faces is a tensor [K,3,160,160]; skip if empty
            if hasattr(faces, "shape") and faces.shape[0] == 0:
                continue

            embs = _embed_crops(list(faces))  # (K, 512)
            for i in range(len(boxes)):
                box = boxes[i]
                prob = probs[i] if probs is not None else None
                emb = embs[i]
                if prob is None or prob < 0.9:
                    continue
                x1, y1, x2, y2 = map(int, box)
                crop_path = None
                if save_crops:
                    crop = frame_bgr[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]
                    if crop.size > 0:
                        crop_path = str(
                            crops_dir / f"f{meta['frame_idx']:07d}_{i}.jpg"
                        )
                        cv2.imwrite(
                            crop_path, crop,
                            [cv2.IMWRITE_JPEG_QUALITY, 85],
                        )
                all_faces.append({
                    "face_id": face_id_counter,
                    "frame_idx": meta["frame_idx"],
                    "ts_sec": meta["ts_sec"],
                    "bbox": [x1, y1, x2, y2],
                    "det_score": float(prob),
                    "embedding": emb,
                    "crop_path": crop_path,
                })
                face_id_counter += 1
        batch_frames.clear()
        batch_meta.clear()

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % stride == 0:
            batch_frames.append(frame)
            batch_meta.append({
                "frame_idx": frame_idx,
                "ts_sec": frame_idx / src_fps,
            })
            processed += 1
            if len(batch_frames) >= BATCH_SIZE:
                flush_batch()
                if progress_fn and processed % 50 == 0:
                    pct = int((processed / max(n_samples, 1)) * 100)
                    progress_fn(
                        min(pct, 99),
                        f"Extracted {face_id_counter} faces from "
                        f"{processed}/{n_samples} sampled frames",
                    )
        frame_idx += 1

    flush_batch()
    cap.release()

    out_path = out_dir / "all_faces.pkl"
    with open(out_path, "wb") as f:
        pickle.dump(all_faces, f)

    if progress_fn:
        progress_fn(
            100,
            f"Done: {face_id_counter} face detections across "
            f"{processed} sampled frames → {out_path.name}",
        )

    return out_path

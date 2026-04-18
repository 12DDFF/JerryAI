"""Face extractor using SCRFD (detection) + ArcFace (recognition) via onnxruntime.

Same output format as extractor.py but much better on Asian faces.
No compilation required — just onnxruntime + pre-downloaded ONNX files.

Models expected under <project_root>/models/buffalo_l/:
  - det_10g.onnx   (SCRFD detector)
  - w600k_r50.onnx (ArcFace recognizer, 512-dim embedding)
"""
import os
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np


def _add_cuda_dll_paths():
    """Add nvidia-* pip-installed DLL directories to the Windows DLL search
    path so onnxruntime-gpu can find cuDNN/CUBLAS without a full CUDA install.
    Safe to call repeatedly; no-op on non-Windows.
    """
    if sys.platform != "win32":
        return
    try:
        import nvidia  # type: ignore
    except ImportError:
        return
    for root in nvidia.__path__:
        root_p = Path(root)
        # Add every <pkg>/bin directory under nvidia/ (cudnn, cublas, cufft,
        # curand, cusolver, cusparse, cuda_nvrtc, cuda_runtime, nvjitlink, ...).
        if not root_p.is_dir():
            continue
        for sub in root_p.iterdir():
            bin_dir = sub / "bin"
            if not bin_dir.is_dir():
                continue
            bin_str = str(bin_dir)
            try:
                os.add_dll_directory(bin_str)
            except OSError:
                pass
            if bin_str not in os.environ.get("PATH", ""):
                os.environ["PATH"] = bin_str + os.pathsep + os.environ.get("PATH", "")


_add_cuda_dll_paths()
import onnxruntime as ort  # noqa: E402  (imported after DLL path setup)


_MODELS_DIR = Path(__file__).resolve().parent.parent.parent / "models" / "buffalo_l"


# ArcFace standard 5-point alignment template (112x112)
_ARCFACE_DST = np.array([
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041],
], dtype=np.float32)


def _get_providers():
    """Return onnxruntime providers in order of preference.

    Priority: CUDA (if cuDNN works) → DirectML (Windows, any GPU) → CPU.
    """
    avail = ort.get_available_providers()
    if "CUDAExecutionProvider" in avail:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    if "DmlExecutionProvider" in avail:
        return ["DmlExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


class FaceEngine:
    """Wraps SCRFD detector + ArcFace recognizer."""

    def __init__(self):
        providers = _get_providers()

        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.log_severity_level = 3  # suppress benign shape warnings

        self.detector = ort.InferenceSession(
            str(_MODELS_DIR / "det_10g.onnx"),
            sess_options=so,
            providers=providers,
        )
        self.recognizer = ort.InferenceSession(
            str(_MODELS_DIR / "w600k_r50.onnx"),
            sess_options=so,
            providers=providers,
        )

        # Report the provider that actually loaded (not just what was requested).
        # If CUDA DLLs were missing, ort silently falls back to CPU.
        active = self.detector.get_providers()
        if "CUDAExecutionProvider" in active:
            self.device = "cuda"
        elif "DmlExecutionProvider" in active:
            self.device = "dml"
        else:
            self.device = "cpu"
        # SCRFD input/output names
        self._det_input = self.detector.get_inputs()[0].name
        self._det_outputs = [o.name for o in self.detector.get_outputs()]
        # SCRFD config for 640x640 input model
        self._det_size = 640
        self._nms_thresh = 0.4
        self._det_thresh = 0.5
        # Strides [8, 16, 32] for the 9-output model (det_10g has 9 outputs)
        self._strides = [8, 16, 32]
        self._num_anchors = 2  # 2 anchors per location
        # ArcFace input/output
        self._rec_input = self.recognizer.get_inputs()[0].name

    # -------- SCRFD detection --------

    def _preprocess_det(self, img):
        """Letterbox resize to det_size x det_size, return blob + scale."""
        h, w = img.shape[:2]
        scale = self._det_size / max(h, w)
        nh, nw = int(h * scale), int(w * scale)
        resized = cv2.resize(img, (nw, nh))
        det_img = np.zeros((self._det_size, self._det_size, 3), dtype=np.uint8)
        det_img[:nh, :nw] = resized
        # BGR → RGB, to CHW, normalize with (x-127.5)/128
        blob = cv2.dnn.blobFromImage(
            det_img, 1.0 / 128.0, (self._det_size, self._det_size),
            (127.5, 127.5, 127.5), swapRB=True,
        )
        return blob, scale

    def _distance2bbox(self, points, distance):
        x1 = points[:, 0] - distance[:, 0]
        y1 = points[:, 1] - distance[:, 1]
        x2 = points[:, 0] + distance[:, 2]
        y2 = points[:, 1] + distance[:, 3]
        return np.stack([x1, y1, x2, y2], axis=-1)

    def _distance2kps(self, points, distance):
        preds = []
        for i in range(0, distance.shape[1], 2):
            px = points[:, 0] + distance[:, i]
            py = points[:, 1] + distance[:, i + 1]
            preds.append(px)
            preds.append(py)
        return np.stack(preds, axis=-1)

    def _nms(self, dets):
        """Non-max suppression on [x1,y1,x2,y2,score] boxes."""
        if len(dets) == 0:
            return []
        x1, y1, x2, y2, s = dets[:, 0], dets[:, 1], dets[:, 2], dets[:, 3], dets[:, 4]
        areas = (x2 - x1 + 1) * (y2 - y1 + 1)
        order = s.argsort()[::-1]
        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(i)
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])
            w = np.maximum(0.0, xx2 - xx1 + 1)
            h = np.maximum(0.0, yy2 - yy1 + 1)
            inter = w * h
            ovr = inter / (areas[i] + areas[order[1:]] - inter)
            inds = np.where(ovr <= self._nms_thresh)[0]
            order = order[inds + 1]
        return keep

    def detect(self, img):
        """Detect faces in a BGR image.

        Returns:
            bboxes: np.ndarray [N, 5] — x1,y1,x2,y2,score (in original img coords)
            kpss:   np.ndarray [N, 5, 2] — 5-point landmarks (for alignment)
        """
        blob, scale = self._preprocess_det(img)
        outs = self.detector.run(self._det_outputs, {self._det_input: blob})

        # det_10g outputs: 9 tensors (3 strides × 3 heads: score, bbox, kps)
        scores_list, bboxes_list, kpss_list = [], [], []
        for stride_idx, stride in enumerate(self._strides):
            scores = outs[stride_idx]
            bbox_preds = outs[stride_idx + len(self._strides)] * stride
            kps_preds = outs[stride_idx + 2 * len(self._strides)] * stride

            height = self._det_size // stride
            width = self._det_size // stride
            # Generate anchor centers
            anchor_centers = np.stack(
                np.mgrid[:height, :width][::-1], axis=-1
            ).astype(np.float32)
            anchor_centers = (anchor_centers * stride).reshape((-1, 2))
            anchor_centers = np.stack(
                [anchor_centers] * self._num_anchors, axis=1
            ).reshape((-1, 2))

            pos_inds = np.where(scores.reshape(-1) >= self._det_thresh)[0]
            if len(pos_inds) == 0:
                continue
            bboxes = self._distance2bbox(
                anchor_centers, bbox_preds.reshape(-1, 4)
            )
            kpss = self._distance2kps(
                anchor_centers, kps_preds.reshape(-1, 10)
            ).reshape(-1, 5, 2)

            scores_list.append(scores.reshape(-1, 1)[pos_inds])
            bboxes_list.append(bboxes[pos_inds])
            kpss_list.append(kpss[pos_inds])

        if not scores_list:
            return np.zeros((0, 5), dtype=np.float32), np.zeros((0, 5, 2), dtype=np.float32)

        scores = np.vstack(scores_list)
        bboxes = np.vstack(bboxes_list) / scale
        kpss = np.vstack(kpss_list) / scale
        dets = np.hstack([bboxes, scores]).astype(np.float32)
        keep = self._nms(dets)
        return dets[keep], kpss[keep]

    # -------- ArcFace recognition --------

    def _align(self, img, landmarks):
        """Align a face to 112x112 using the 5-point template."""
        # Use cv2.estimateAffinePartial2D (similarity transform)
        M, _ = cv2.estimateAffinePartial2D(
            landmarks.astype(np.float32), _ARCFACE_DST,
            method=cv2.LMEDS,
        )
        if M is None:
            return None
        aligned = cv2.warpAffine(img, M, (112, 112), borderValue=0.0)
        return aligned

    def embed(self, img, landmarks_list):
        """Compute L2-normalized ArcFace embeddings for a batch of faces."""
        aligned_batch = []
        keep_idx = []
        for i, lm in enumerate(landmarks_list):
            aligned = self._align(img, lm)
            if aligned is not None:
                aligned_batch.append(aligned)
                keep_idx.append(i)
        if not aligned_batch:
            return np.zeros((0, 512), dtype=np.float32), []

        # Stack to NCHW, normalize with (x-127.5)/127.5
        blob = cv2.dnn.blobFromImages(
            aligned_batch, 1.0 / 127.5, (112, 112),
            (127.5, 127.5, 127.5), swapRB=True,
        )
        emb = self.recognizer.run(None, {self._rec_input: blob})[0]
        # L2 normalize
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        emb = emb / np.clip(norms, 1e-6, None)
        return emb.astype(np.float32), keep_idx


def extract_faces(
    video_path,
    out_dir,
    sample_fps=1.0,
    save_crops=True,
    min_face_size=60,  # slightly larger min to filter tiny background faces
    progress_fn=None,
):
    """Detect faces + ArcFace embeddings across a video.

    Args match extractor.py.
    """
    engine = FaceEngine()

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
            f"ArcFace extraction ({engine.device}): {duration_sec:.0f}s, "
            f"sampling every {stride} frames (~{n_samples})",
        )

    # Resume from a prior partial checkpoint if present.
    all_faces = []
    face_id_counter = 0
    resume_after_frame = -1
    ckpt_path = out_dir / "all_faces.pkl"
    if ckpt_path.exists() and ckpt_path.stat().st_size > 100:
        try:
            with open(ckpt_path, "rb") as f:
                all_faces = pickle.load(f)
            if all_faces:
                resume_after_frame = max(f["frame_idx"] for f in all_faces)
                face_id_counter = max(f["face_id"] for f in all_faces) + 1
                if progress_fn:
                    progress_fn(
                        0,
                        f"Resuming from checkpoint: {len(all_faces)} faces, "
                        f"skipping through frame {resume_after_frame}",
                    )
        except (EOFError, pickle.UnpicklingError):
            all_faces = []

    processed = sum(1 for f in all_faces if f["frame_idx"] % stride == 0) if all_faces else 0

    # Sequential grab with selective decode: grab() advances the frame cursor
    # without decoding the image (fast); retrieve() decodes the current frame
    # (slow, but only done for sampled frames). Much faster than cap.set() on
    # MP4 because we avoid keyframe-seek decoding on every sample.
    frame_idx = 0
    while frame_idx < total_frames:
        # Skip past already-checkpointed frames without decoding
        if frame_idx <= resume_after_frame:
            if not cap.grab():
                break
            frame_idx += 1
            continue

        if frame_idx % stride == 0:
            # Sample: grab + retrieve
            if not cap.grab():
                break
            ret, frame = cap.retrieve()
            if not ret:
                frame_idx += 1
                continue
        else:
            # Skip: grab only (no decode)
            if not cap.grab():
                break
            frame_idx += 1
            continue

        dets, kpss = engine.detect(frame)
        if len(dets) > 0:
            sizes = (dets[:, 2] - dets[:, 0]) * (dets[:, 3] - dets[:, 1])
            size_mask = sizes >= (min_face_size ** 2)
            dets = dets[size_mask]
            kpss = kpss[size_mask]

        if len(dets) > 0:
            embs, keep_idx = engine.embed(frame, list(kpss))
            for local_i, face_idx in enumerate(keep_idx):
                det = dets[face_idx]
                x1, y1, x2, y2 = map(int, det[:4])
                prob = float(det[4])
                crop_path = None
                if save_crops:
                    crop = frame[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]
                    if crop.size > 0:
                        crop_path = str(
                            crops_dir / f"f{frame_idx:07d}_{face_idx}.jpg"
                        )
                        cv2.imwrite(
                            crop_path, crop,
                            [cv2.IMWRITE_JPEG_QUALITY, 85],
                        )
                all_faces.append({
                    "face_id": face_id_counter,
                    "frame_idx": frame_idx,
                    "ts_sec": frame_idx / src_fps,
                    "bbox": [x1, y1, x2, y2],
                    "det_score": prob,
                    "embedding": embs[local_i],
                    "crop_path": crop_path,
                })
                face_id_counter += 1

        processed += 1
        if progress_fn and processed % 50 == 0:
            pct = int((processed / max(n_samples, 1)) * 100)
            progress_fn(
                min(pct, 99),
                f"Extracted {face_id_counter} faces from "
                f"{processed}/{n_samples} sampled frames",
            )
        # Checkpoint every 500 sampled frames so an interrupt doesn't lose
        # everything. On re-run, _load_checkpoint() below skips already-done
        # frames.
        if processed % 500 == 0:
            ckpt_path = out_dir / "all_faces.pkl"
            with open(ckpt_path, "wb") as f:
                pickle.dump(all_faces, f)
        frame_idx += 1

    cap.release()

    out_path = out_dir / "all_faces.pkl"
    with open(out_path, "wb") as f:
        pickle.dump(all_faces, f)

    if progress_fn:
        progress_fn(
            100,
            f"Done: {face_id_counter} ArcFace detections across "
            f"{processed} sampled frames → {out_path.name}",
        )

    return out_path

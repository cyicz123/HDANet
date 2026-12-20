import contextlib
import hashlib
import json
import os
import re
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import h5py
import numpy as np
import scipy.io as scio
import torch
from lightning import LightningDataModule
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Dataset

from src.data.fusion_datamodule import (
    BLOCK_SIZE,
    TOTAL_TIMESTEPS,
    VALID_SPLIT_PROTOCOLS,
    get_protocol_b_splits,
    load_labels_array,
    load_split_indices,
    load_wifi_array,
    reconstruct_full_video,
)
from src.models.components.detection_resnet import DetectionResNet34
from src.models.components.pretrained_utils import (
    _AuthorCompatPickleModule,
    _resolve_video_ckpt_path,
    freeze_module,
    load_pretrained_state_dict,
)

VALID_PAD_MODES = ("truncate_mask", "repeat_first")
CACHE_VERSION = 2
PRECISION_CONVENTION = "fp64_no_tf32_det"
_LEGACY_VIDEO_RE = re.compile(r"^video_resnet(?:34)?_v\d+(?:_sa\.pth|_mae)")


def to_native_python(obj: Any) -> Any:
    """Recursively convert OmegaConf and NumPy containers/scalars to native Python types."""
    if OmegaConf.is_config(obj):
        obj = OmegaConf.to_container(obj, resolve=True)
    if isinstance(obj, dict):
        return {str(k): to_native_python(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [to_native_python(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(to_native_python(v) for v in obj)
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


@contextlib.contextmanager
def _deterministic_no_tf32_context() -> Iterator[None]:
    """Temporarily disable TF32 and force deterministic cuDNN; restore prior state on exit."""
    cuda_matmul = getattr(getattr(torch.backends, "cuda", None), "matmul", None)
    cudnn = getattr(torch.backends, "cudnn", None)

    prev_matmul_tf32 = getattr(cuda_matmul, "allow_tf32", None) if cuda_matmul is not None else None
    prev_cudnn_tf32 = getattr(cudnn, "allow_tf32", None) if cudnn is not None else None
    prev_cudnn_det = getattr(cudnn, "deterministic", None) if cudnn is not None else None
    prev_cudnn_bench = getattr(cudnn, "benchmark", None) if cudnn is not None else None

    try:
        if cuda_matmul is not None and prev_matmul_tf32 is not None:
            cuda_matmul.allow_tf32 = False
        if cudnn is not None:
            if prev_cudnn_tf32 is not None:
                cudnn.allow_tf32 = False
            if prev_cudnn_det is not None:
                cudnn.deterministic = True
            if prev_cudnn_bench is not None:
                cudnn.benchmark = False
        yield
    finally:
        if cuda_matmul is not None and prev_matmul_tf32 is not None:
            cuda_matmul.allow_tf32 = prev_matmul_tf32
        if cudnn is not None:
            if prev_cudnn_tf32 is not None:
                cudnn.allow_tf32 = prev_cudnn_tf32
            if prev_cudnn_det is not None:
                cudnn.deterministic = prev_cudnn_det
            if prev_cudnn_bench is not None:
                cudnn.benchmark = prev_cudnn_bench


def _file_sha256(path: str, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _file_fingerprint(path: str, full_hash_limit: int = 16 * 1024 * 1024) -> Dict[str, Any]:
    """Fast content fingerprint: full SHA256 for small files, 3x64KB sampled SHA256 for large."""
    size = int(os.path.getsize(path))
    if size <= full_hash_limit:
        return {"size": size, "mode": "full_sha256", "sha256": _file_sha256(path)}
    sample = 64 * 1024
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for offset in (0, max(0, (size - sample) // 2), max(0, size - sample)):
            f.seek(offset)
            h.update(f.read(sample))
    return {"size": size, "mode": "sampled_sha256", "sha256": h.hexdigest()}


def _inspect_ckpt_split_protocol(ckpt_path: str) -> Optional[str]:
    """Read split_protocol metadata from a camera checkpoint without mutating any model."""
    ckpt = torch.load(
        ckpt_path,
        map_location="cpu",
        weights_only=False,
        pickle_module=_AuthorCompatPickleModule,
    )
    if isinstance(ckpt, dict):
        proto = ckpt.get("split_protocol")
        return str(proto) if proto is not None else None
    return None


def split_into_contiguous_blocks(indices: Sequence[int]) -> List[Tuple[int, int]]:
    """Split physical timestamps into sorted inclusive contiguous ``[start, end]`` blocks."""
    arr = np.asarray(indices, dtype=np.int64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("indices must be a non-empty 1D sequence of integer timestamps.")
    sorted_arr = np.sort(arr)
    if np.any(sorted_arr[1:] == sorted_arr[:-1]):
        raise ValueError("Duplicate timestamps detected when building contiguous blocks.")

    blocks: List[Tuple[int, int]] = []
    start = int(sorted_arr[0])
    prev = start
    for ts in sorted_arr[1:]:
        cur = int(ts)
        if cur != prev + 1:
            blocks.append((start, prev))
            start = cur
        prev = cur
    blocks.append((start, prev))
    return blocks


def build_causal_windows(
    indices: Sequence[int],
    window_len: int,
    pad_mode: str = "truncate_mask",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build strictly intra-block causal windows ``[t - L + 1, ..., t]`` for each timestamp."""
    target_ts, win_ts, win_mask, _, _, _ = build_causal_window_pairs(
        indices=indices, window_len=window_len, pad_mode=pad_mode
    )
    return target_ts, win_ts, win_mask


def build_causal_window_pairs(
    indices: Sequence[int],
    window_len: int,
    pad_mode: str = "truncate_mask",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build paired strictly intra-block causal windows of equal length ``L`` at ``t`` and ``t-1``.

    For each timestamp ``t`` inside contiguous block ``[b_start, b_end]``:
      - Current window covers ``[max(b_start, t - L + 1) .. t]`` (length ``L``).
      - Previous window covers ``[max(b_start, t - L) .. t - 1]`` (length ``L``) when
        ``t > b_start``, with ``has_prev_t[i] = True``.
      - When ``t == b_start``, ``has_prev_t[i] = False`` and the previous window repeats
        ``b_start`` with mask ``0.0`` (``truncate_mask``) or ``1.0`` (``repeat_first``).
      - Both windows share the ``(L + 1)`` sequence ``[max(b_start, t - L) .. t]``, so
        ``prev_win_ts[i]`` equals the first ``L`` entries and ``win_ts[i]`` the last ``L``.
    """
    L = int(window_len)
    if L < 1:
        raise ValueError(f"window_len must be >= 1, got {window_len}")
    if pad_mode not in VALID_PAD_MODES:
        raise ValueError(f"Invalid pad_mode '{pad_mode}'. Expected one of {VALID_PAD_MODES}.")

    blocks = split_into_contiguous_blocks(indices)
    total_n = sum(end - start + 1 for start, end in blocks)

    target_ts = np.empty(total_n, dtype=np.int64)
    win_ts = np.empty((total_n, L), dtype=np.int64)
    win_mask = np.zeros((total_n, L), dtype=np.float32)
    prev_win_ts = np.empty((total_n, L), dtype=np.int64)
    prev_win_mask = np.zeros((total_n, L), dtype=np.float32)
    has_prev_t = np.zeros(total_n, dtype=np.bool_)

    cursor = 0
    for b_start, b_end in blocks:
        for t in range(b_start, b_end + 1):
            target_ts[cursor] = t
            has_prev = t > b_start
            has_prev_t[cursor] = has_prev

            # Current window ending at t: slots [t-L+1 .. t]
            for slot in range(L):
                tau = t - (L - 1 - slot)
                if tau < b_start:
                    win_ts[cursor, slot] = b_start
                    win_mask[cursor, slot] = 1.0 if pad_mode == "repeat_first" else 0.0
                else:
                    win_ts[cursor, slot] = tau
                    win_mask[cursor, slot] = 1.0

            # Previous window ending at t-1: slots [t-L .. t-1] (strictly intra-block, length L)
            if has_prev:
                t_prev = t - 1
                for slot in range(L):
                    tau = t_prev - (L - 1 - slot)
                    if tau < b_start:
                        prev_win_ts[cursor, slot] = b_start
                        prev_win_mask[cursor, slot] = 1.0 if pad_mode == "repeat_first" else 0.0
                    else:
                        prev_win_ts[cursor, slot] = tau
                        prev_win_mask[cursor, slot] = 1.0
            else:
                prev_win_ts[cursor, :] = b_start
                prev_win_mask[cursor, :] = 1.0 if pad_mode == "repeat_first" else 0.0

            cursor += 1

    return target_ts, win_ts, win_mask, prev_win_ts, prev_win_mask, has_prev_t


def load_wifi_array_compat(wifi_path: str) -> np.ndarray:
    """Load WiFi density maps shaped ``(N, 1, 140, 80)`` from HDF5 v7.3 or scipy v5 MAT files."""
    if not os.path.exists(wifi_path):
        raise FileNotFoundError(f"WiFi density map file not found: {wifi_path}")

    if h5py.is_hdf5(wifi_path):
        return load_wifi_array(wifi_path)

    mat = scio.loadmat(wifi_path)
    if "des_maps" not in mat:
        raise KeyError(f"Key 'des_maps' not found in MAT file: {wifi_path}")
    arr = np.asarray(mat["des_maps"], dtype=np.float32)

    if arr.ndim == 4 and arr.shape[1:] == (1, 140, 80):
        return np.ascontiguousarray(arr)
    if arr.ndim == 3 and arr.shape[1:] == (140, 80):
        return np.ascontiguousarray(np.expand_dims(arr, axis=1))
    if arr.ndim == 3 and arr.shape[:2] == (140, 80):
        return np.ascontiguousarray(np.expand_dims(np.transpose(arr, (2, 0, 1)), axis=1))
    raise ValueError(
        f"Unsupported 'des_maps' shape {arr.shape} in {wifi_path}; expected (N, 140, 80), "
        "(140, 80, N), or (N, 1, 140, 80)."
    )


def validate_video_ckpt_protocol(
    video_ckpts: Sequence[str],
    expected_split_protocol: Optional[str],
) -> None:
    """Reject legacy Protocol A camera checkpoints when running under Protocol B."""
    if expected_split_protocol != "contiguous_guard":
        return
    for vp in video_ckpts:
        if _LEGACY_VIDEO_RE.search(os.path.basename(str(vp))):
            raise ValueError(
                f"Protocol B leakage guard: refusing legacy Protocol A video weight {vp!r}."
            )


def resolve_and_validate_video_ckpts(
    video_ckpts: Sequence[str],
    visible_cameras: Sequence[int],
    expected_split_protocol: Optional[str],
) -> List[Dict[str, Any]]:
    """Validate protocol guards and return structured metadata for each visible camera checkpoint."""
    ckpt_list = [str(p) for p in video_ckpts]
    if not ckpt_list:
        raise ValueError("video_ckpts must be provided to validate frozen visible-camera anchors.")
    validate_video_ckpt_protocol(ckpt_list, expected_split_protocol)

    resolved_meta: List[Dict[str, Any]] = []
    for cam_id in visible_cameras:
        ckpt_path = _resolve_video_ckpt_path(
            ckpt_list,
            int(cam_id),
            expected_split_protocol=expected_split_protocol,
        )
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"Pretrained checkpoint not found: {ckpt_path}")
        actual_proto = _inspect_ckpt_split_protocol(ckpt_path)
        if expected_split_protocol and actual_proto != expected_split_protocol:
            raise RuntimeError(
                f"Split protocol mismatch for pretrained checkpoint {ckpt_path}: "
                f"expected split_protocol={expected_split_protocol!r}, got {actual_proto!r}."
            )
        resolved_meta.append(
            {
                "camera_id": int(cam_id),
                "path": os.path.abspath(ckpt_path),
                "size": int(os.path.getsize(ckpt_path)),
                "sha256": _file_sha256(ckpt_path),
                "split_protocol": actual_proto,
            }
        )
    return resolved_meta


def load_frozen_video_models(
    video_ckpts: Sequence[str],
    visible_cameras: Sequence[int],
    expected_split_protocol: Optional[str] = "contiguous_guard",
    use_attention: bool = True,
    device: Union[str, torch.device] = "cpu",
) -> List[DetectionResNet34]:
    """Instantiate, validate, load, and freeze ``DetectionResNet34`` for each visible camera."""
    ckpt_list = [str(p) for p in video_ckpts]
    if not ckpt_list:
        raise ValueError("video_ckpts must be provided to extract frozen visible-camera anchors.")
    validate_video_ckpt_protocol(ckpt_list, expected_split_protocol)

    base_prefixes = ("conv1.", "conv2.", "conv3.", "conv4.", "conv5.")
    required_prefixes = (*base_prefixes, "tse5.") if use_attention else base_prefixes
    dev = torch.device(device)

    models: List[DetectionResNet34] = []
    for cam_id in visible_cameras:
        ckpt_path = _resolve_video_ckpt_path(
            ckpt_list,
            int(cam_id),
            expected_split_protocol=expected_split_protocol,
        )
        resnet = DetectionResNet34(output_size=1, use_attention=use_attention)
        load_pretrained_state_dict(
            resnet,
            ckpt_path,
            required_prefixes=required_prefixes,
            expected_split_protocol=expected_split_protocol,
        )
        freeze_module(resnet)
        resnet.to(dev)
        models.append(resnet)
    return models


@torch.no_grad()
def predict_frozen_camera_frames(
    model: DetectionResNet34,
    frames: np.ndarray,
    batch_size: int = 64,
    device: Optional[Union[str, torch.device]] = None,
) -> np.ndarray:
    """Canonical deterministic ``fp64`` no-TF32 frozen inference shared by cache and live checks.

    Running ``DetectionResNet34`` in ``torch.float64`` with TF32 disabled and deterministic
    cuDNN eliminates batch-size-dependent TF32 / Winograd drift on A100 CUDA so cached and live
    predictions match within ``< 1e-6`` across arbitrary batch sizes.
    """
    first_param = next(model.parameters())
    orig_device = first_param.device
    orig_dtype = first_param.dtype
    dev = torch.device(device) if device is not None else orig_device

    num_t = int(frames.shape[0])
    step = max(1, int(batch_size))
    preds_chunks: List[np.ndarray] = []

    with _deterministic_no_tf32_context():
        try:
            freeze_module(model)
            model.to(device=dev, dtype=torch.float64)
            for start in range(0, num_t, step):
                chunk = torch.from_numpy(
                    np.ascontiguousarray(frames[start : start + step])
                ).to(device=dev, dtype=torch.float64)
                pred = model(chunk).reshape(-1).detach().cpu().to(torch.float32).numpy()
                preds_chunks.append(pred)
        finally:
            model.to(device=orig_device, dtype=orig_dtype)
            freeze_module(model)

    out = np.concatenate(preds_chunks, axis=0) if preds_chunks else np.empty((0,), dtype=np.float32)
    if not np.isfinite(out).all():
        raise RuntimeError("Non-finite values detected in frozen camera predictions.")
    return out


@torch.no_grad()
def extract_visible_camera_predictions(
    full_videos_by_cam: Sequence[np.ndarray],
    models: Sequence[DetectionResNet34],
    batch_size: int = 64,
    device: Union[str, torch.device] = "cpu",
) -> np.ndarray:
    """Pre-extract unimodal frozen visible-camera predictions shaped ``(T, K)`` in float32."""
    if len(full_videos_by_cam) != len(models):
        raise ValueError(
            f"Mismatch between videos ({len(full_videos_by_cam)}) and models ({len(models)})."
        )
    if len(models) == 0:
        raise ValueError("At least one visible camera model is required.")

    num_t = int(full_videos_by_cam[0].shape[0])
    dev = torch.device(device)
    out = np.empty((num_t, len(models)), dtype=np.float32)

    for k, (vid_arr, model) in enumerate(zip(full_videos_by_cam, models)):
        if vid_arr.shape[0] != num_t:
            raise ValueError(
                f"Video camera index {k} length {vid_arr.shape[0]} != expected {num_t}."
            )
        out[:, k] = predict_frozen_camera_frames(
            model=model,
            frames=vid_arr,
            batch_size=batch_size,
            device=dev,
        )

    if not np.isfinite(out).all():
        raise RuntimeError("Non-finite values detected in extracted visible-camera predictions.")
    return out


@torch.no_grad()
def verify_vis_anchor_parity(
    cached_vis_preds: np.ndarray,
    full_videos_by_cam: Sequence[np.ndarray],
    models: Sequence[DetectionResNet34],
    timestamps: Sequence[int],
    device: Union[str, torch.device] = "cpu",
) -> float:
    """Compare cached frozen visual predictions against live canonical ``DetectionResNet34`` forward."""
    ts = np.asarray(timestamps, dtype=np.int64)
    if ts.size == 0:
        raise ValueError("timestamps must be non-empty.")
    dev = torch.device(device)
    max_diff = 0.0
    for k, (vid_arr, model) in enumerate(zip(full_videos_by_cam, models)):
        live = predict_frozen_camera_frames(
            model=model,
            frames=vid_arr[ts],
            batch_size=len(ts),
            device=dev,
        )
        cached = np.asarray(cached_vis_preds[ts, k], dtype=np.float32)
        diff = float(np.max(np.abs(live - cached)))
        if diff > max_diff:
            max_diff = diff
    return max_diff


def save_vis_anchor_cache(
    cache_path: str,
    anchors: np.ndarray,
    metadata: Dict[str, Any],
) -> None:
    """Persist frozen visible-camera anchors alongside strict UTF-8 JSON provenance metadata."""
    if not str(cache_path).endswith(".npz"):
        raise ValueError(
            f"vis_preds_cache_path must end with '.npz' for metadata-verified caching, got {cache_path!r}"
        )
    parent = os.path.dirname(os.path.abspath(cache_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    meta_bytes = np.frombuffer(
        json.dumps(metadata, sort_keys=True).encode("utf-8"), dtype=np.uint8
    )
    np.savez(
        cache_path,
        anchors=np.asarray(anchors, dtype=np.float32),
        meta_json=meta_bytes,
    )


def load_and_verify_vis_anchor_cache(
    cache_path: str,
    expected_metadata: Dict[str, Any],
    expected_shape: Tuple[int, int],
) -> np.ndarray:
    """Load and strictly validate a structured visual anchor cache; fail closed on any mismatch."""
    try:
        loaded = np.load(cache_path, allow_pickle=False)
    except Exception as exc:
        raise ValueError(
            f"Failed to load visual anchor cache at {cache_path!r} with allow_pickle=False: {exc}"
        ) from exc

    if not isinstance(loaded, np.lib.npyio.NpzFile):
        raise ValueError(
            f"Visual anchor cache {cache_path!r} lacks structured metadata (bare array cache rejected)."
        )

    with loaded as npz:
        if "anchors" not in npz.files or "meta_json" not in npz.files:
            raise ValueError(
                f"Visual anchor cache {cache_path!r} is missing required 'anchors' or 'meta_json' keys."
            )
        meta_raw = bytes(np.asarray(npz["meta_json"], dtype=np.uint8).tolist()).decode("utf-8")
        actual_meta = json.loads(meta_raw)
        anchors = np.asarray(npz["anchors"], dtype=np.float32)

    if not isinstance(actual_meta, dict):
        raise ValueError(f"Visual anchor cache metadata at {cache_path!r} is not a JSON object.")

    required_keys = (
        "cache_version",
        "visible_cameras",
        "split_protocol",
        "video_expected_split_protocol",
        "video_type_no",
        "video_prefix",
        "video_use_attention",
        "index_file",
        "index_sha256",
        "num_timesteps",
        "precision_convention",
        "video_ckpts",
        "video_sources",
    )
    for key in required_keys:
        if key not in actual_meta:
            raise ValueError(
                f"Visual anchor cache {cache_path!r} missing required metadata field '{key}'."
            )
        if key == "video_ckpts":
            act_ckpts = actual_meta[key]
            exp_ckpts = expected_metadata[key]
            if len(act_ckpts) != len(exp_ckpts):
                raise ValueError(
                    f"Visual anchor cache mismatch for 'video_ckpts' length: "
                    f"cache={len(act_ckpts)} != expected={len(exp_ckpts)}"
                )
            for a_c, e_c in zip(act_ckpts, exp_ckpts):
                for ck in ("camera_id", "size", "sha256", "split_protocol"):
                    if a_c.get(ck) != e_c.get(ck):
                        raise ValueError(
                            f"Visual anchor cache mismatch for video_ckpt field '{ck}' "
                            f"(camera {e_c.get('camera_id')}): cache={a_c.get(ck)!r} != expected={e_c.get(ck)!r}"
                        )
        elif actual_meta[key] != expected_metadata[key]:
            raise ValueError(
                f"Visual anchor cache mismatch for '{key}': "
                f"cache={actual_meta[key]!r} != expected={expected_metadata[key]!r}"
            )

    if anchors.shape != expected_shape:
        raise ValueError(
            f"Cached vis_preds shape {anchors.shape} != expected {expected_shape} at {cache_path}."
        )
    if not np.isfinite(anchors).all():
        raise ValueError(f"Non-finite values found in cached vis_preds at {cache_path}.")
    return anchors


def compute_zone_split(
    video_list: Sequence[int],
    fusion_video_scheme: int,
    num_zones: int = 5,
) -> Tuple[List[int], List[int], List[int]]:
    """Return ``(visible_cameras, seen_indices, unseen_indices)`` preserving camera order."""
    scheme = int(fusion_video_scheme)
    vlist = [int(c) for c in video_list]
    if scheme < 0 or scheme > len(vlist):
        raise ValueError(f"Invalid fusion_video_scheme={scheme} for video_list={vlist}")
    visible_cameras = vlist[:scheme]
    seen_indices = [cam - 1 for cam in visible_cameras if 1 <= cam <= num_zones]
    if len(set(seen_indices)) != len(seen_indices) or len(seen_indices) != len(visible_cameras):
        raise ValueError(
            f"Visible cameras {visible_cameras} must be unique integers in 1..{num_zones}."
        )
    unseen_indices = [i for i in range(num_zones) if i not in seen_indices]
    return visible_cameras, seen_indices, unseen_indices


class CausalCalibDataset(Dataset):
    """Strictly causal intra-block sliding-window dataset with paired length-L ``t`` and ``t-1`` windows."""

    def __init__(
        self,
        wifi_all: np.ndarray,
        vis_preds_all: np.ndarray,
        labels_all: np.ndarray,
        indices: Sequence[int],
        window_len: int = 15,
        pad_mode: str = "truncate_mask",
    ) -> None:
        self.wifi_all = np.asarray(wifi_all, dtype=np.float32)
        self.vis_preds_all = np.asarray(vis_preds_all, dtype=np.float32)
        self.labels_all = np.asarray(labels_all, dtype=np.float32)

        if self.wifi_all.ndim != 4 or self.wifi_all.shape[1:] != (1, 140, 80):
            raise ValueError(
                f"Expected wifi_all shaped (T, 1, 140, 80), got {self.wifi_all.shape}"
            )
        if self.vis_preds_all.ndim != 2 or self.vis_preds_all.shape[0] != self.wifi_all.shape[0]:
            raise ValueError(
                f"Expected vis_preds_all shaped ({self.wifi_all.shape[0]}, K), got {self.vis_preds_all.shape}"
            )
        if self.labels_all.ndim != 2 or self.labels_all.shape != (self.wifi_all.shape[0], 5):
            raise ValueError(
                f"Expected labels_all shaped ({self.wifi_all.shape[0]}, 5), got {self.labels_all.shape}"
            )

        self.window_len = int(window_len)
        self.pad_mode = str(pad_mode)
        (
            self.indices,
            self.window_timestamps,
            self.window_valid_mask,
            self.prev_window_timestamps,
            self.prev_window_valid_mask,
            self.has_prev_t,
        ) = build_causal_window_pairs(
            indices=indices,
            window_len=self.window_len,
            pad_mode=self.pad_mode,
        )

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        win_ts = self.window_timestamps[idx]
        prev_ts = self.prev_window_timestamps[idx]
        ts = int(self.indices[idx])
        prev_first_ts = int(prev_ts[0])

        return {
            "wifi_window": torch.from_numpy(np.ascontiguousarray(self.wifi_all[win_ts])).to(
                torch.float32
            ),
            "vis_preds_window": torch.from_numpy(
                np.ascontiguousarray(self.vis_preds_all[win_ts])
            ).to(torch.float32),
            "window_valid_mask": torch.from_numpy(
                np.ascontiguousarray(self.window_valid_mask[idx])
            ).to(torch.float32),
            "window_timestamps": torch.from_numpy(np.ascontiguousarray(win_ts)).to(torch.int64),
            "prev_wifi_frame": torch.from_numpy(
                np.ascontiguousarray(self.wifi_all[prev_first_ts])
            ).to(torch.float32),
            "prev_vis_preds_frame": torch.from_numpy(
                np.ascontiguousarray(self.vis_preds_all[prev_first_ts])
            ).to(torch.float32),
            "prev_window_valid_mask": torch.from_numpy(
                np.ascontiguousarray(self.prev_window_valid_mask[idx])
            ).to(torch.float32),
            "prev_window_timestamps": torch.from_numpy(np.ascontiguousarray(prev_ts)).to(
                torch.int64
            ),
            "has_prev_t": torch.tensor(bool(self.has_prev_t[idx]), dtype=torch.bool),
            "timestamp": torch.tensor(ts, dtype=torch.int64),
            "target": torch.from_numpy(np.ascontiguousarray(self.labels_all[ts])).to(
                torch.float32
            ),
        }


class CausalCalibDataModule(LightningDataModule):
    """LightningDataModule producing strictly causal intra-block windows for Route 3 calibration."""

    def __init__(
        self,
        data_dir: str = "data/adca",
        index_file: str = "trainidx15rand.mat",
        wifi_file: str = "des_maps_wifi_fz15_sigma2_bs1.mat",
        label_file: str = "gt_counts.mat",
        img_dir: str = "imgdata",
        fusion_video_scheme: int = 3,
        video_list: Sequence[int] = (3, 5, 4, 2, 1),
        video_type_no: int = 3,
        video_save_names: Sequence[str] = ("orig", "roi", "crop", "fg", "fgm"),
        video_ckpts: Optional[Sequence[str]] = None,
        video_use_attention: bool = True,
        video_expected_split_protocol: Optional[str] = "contiguous_guard",
        vis_preds_cache_path: Optional[str] = None,
        vis_extract_batch_size: int = 64,
        vis_extract_device: str = "auto",
        split_protocol: str = "contiguous_guard",
        legacy_val_is_none: bool = False,
        window_len: int = 15,
        pad_mode: str = "truncate_mask",
        batch_size: int = 64,
        num_workers: int = 0,
        pin_memory: bool = False,
        shuffle_train: bool = True,
    ) -> None:
        super().__init__()
        if split_protocol not in VALID_SPLIT_PROTOCOLS:
            raise ValueError(
                f"Invalid split_protocol '{split_protocol}'. Expected one of {VALID_SPLIT_PROTOCOLS}."
            )
        if pad_mode not in VALID_PAD_MODES:
            raise ValueError(f"Invalid pad_mode '{pad_mode}'. Expected one of {VALID_PAD_MODES}.")
        if int(window_len) < 1:
            raise ValueError(f"window_len must be >= 1, got {window_len}")

        data_dir = str(data_dir)
        index_file = str(index_file)
        wifi_file = str(wifi_file)
        label_file = str(label_file)
        img_dir = str(img_dir)
        fusion_video_scheme = int(fusion_video_scheme)
        video_list = [int(v) for v in to_native_python(list(video_list))]
        video_type_no = int(video_type_no)
        video_save_names = [str(s) for s in to_native_python(list(video_save_names))]
        video_ckpts = (
            [str(p) for p in to_native_python(list(video_ckpts))]
            if video_ckpts is not None
            else None
        )
        video_use_attention = bool(video_use_attention)
        video_expected_split_protocol = (
            str(video_expected_split_protocol)
            if video_expected_split_protocol is not None
            else None
        )
        vis_preds_cache_path = (
            str(vis_preds_cache_path) if vis_preds_cache_path is not None else None
        )
        vis_extract_batch_size = int(vis_extract_batch_size)
        vis_extract_device = str(vis_extract_device)
        split_protocol = str(split_protocol)
        legacy_val_is_none = bool(legacy_val_is_none)
        window_len = int(window_len)
        pad_mode = str(pad_mode)
        batch_size = int(batch_size)
        num_workers = int(num_workers)
        pin_memory = bool(pin_memory)
        shuffle_train = bool(shuffle_train)

        self.save_hyperparameters(logger=False)
        self._sanitize_hparams()

        self.visible_cameras, self.seen_indices, self.unseen_indices = compute_zone_split(
            video_list=video_list,
            fusion_video_scheme=fusion_video_scheme,
        )

        self.data_train: Optional[CausalCalibDataset] = None
        self.data_val: Optional[CausalCalibDataset] = None
        self.data_test: Optional[CausalCalibDataset] = None
        self.split_indices: Dict[str, Optional[np.ndarray]] = {}
        self.wifi_all: Optional[np.ndarray] = None
        self.vis_preds_all: Optional[np.ndarray] = None
        self.labels_all: Optional[np.ndarray] = None
        self.batch_size_per_device = batch_size

    def _sanitize_hparams(self) -> None:
        if hasattr(self, "_hparams") and self._hparams is not None:
            for k, v in list(self._hparams.items()):
                self._hparams[k] = to_native_python(v)
        if hasattr(self, "_hparams_initial") and self._hparams_initial is not None:
            for k, v in list(self._hparams_initial.items()):
                self._hparams_initial[k] = to_native_python(v)

    def prepare_data(self) -> None:
        if not os.path.isdir(self.hparams.data_dir):
            raise FileNotFoundError(f"Data directory not found: {self.hparams.data_dir}")

    def _build_cache_metadata(
        self,
        index_path: str,
        img_data_dir: str,
        video_prefix: str,
        resolved_ckpt_meta: List[Dict[str, Any]],
        expected_t: int,
    ) -> Dict[str, Any]:
        video_sources: List[Dict[str, Any]] = []
        for cam_id in self.visible_cameras:
            tr_p = os.path.join(img_data_dir, f"{video_prefix}_video{int(cam_id)}_80x160_train.pt")
            te_p = os.path.join(img_data_dir, f"{video_prefix}_video{int(cam_id)}_80x160_test.pt")
            if not os.path.exists(tr_p) or not os.path.exists(te_p):
                raise FileNotFoundError(f"Missing video source file(s) for camera {cam_id}: {tr_p}, {te_p}")
            video_sources.append(
                {
                    "camera_id": int(cam_id),
                    "train": _file_fingerprint(tr_p),
                    "test": _file_fingerprint(te_p),
                }
            )
        return {
            "cache_version": CACHE_VERSION,
            "visible_cameras": [int(c) for c in self.visible_cameras],
            "split_protocol": str(self.hparams.split_protocol),
            "video_expected_split_protocol": self.hparams.video_expected_split_protocol,
            "video_type_no": int(self.hparams.video_type_no),
            "video_prefix": str(video_prefix),
            "video_use_attention": bool(self.hparams.video_use_attention),
            "index_file": str(self.hparams.index_file),
            "index_sha256": _file_sha256(index_path),
            "num_timesteps": int(expected_t),
            "precision_convention": PRECISION_CONVENTION,
            "video_ckpts": resolved_ckpt_meta,
            "video_sources": video_sources,
        }

    def _load_or_extract_vis_preds(
        self,
        index_path: str,
        img_data_dir: str,
        video_prefix: str,
        trainidx: np.ndarray,
        testidx: np.ndarray,
        expected_t: int,
    ) -> np.ndarray:
        # ALWAYS enforce Protocol B guard and validate checkpoint provenance BEFORE any cache hit
        expected_proto = self.hparams.video_expected_split_protocol
        if self.hparams.split_protocol == "contiguous_guard":
            if expected_proto != "contiguous_guard":
                raise ValueError(
                    "Protocol B leakage guard: video_expected_split_protocol must be "
                    f"'contiguous_guard', got {expected_proto!r}."
                )

        if not self.hparams.video_ckpts:
            raise ValueError(
                "video_ckpts must be provided to validate checkpoint protocol and provenance "
                "(cache hits cannot bypass checkpoint validation)."
            )

        resolved_ckpt_meta = resolve_and_validate_video_ckpts(
            video_ckpts=self.hparams.video_ckpts,
            visible_cameras=self.visible_cameras,
            expected_split_protocol=expected_proto,
        )
        expected_meta = self._build_cache_metadata(
            index_path=index_path,
            img_data_dir=img_data_dir,
            video_prefix=video_prefix,
            resolved_ckpt_meta=resolved_ckpt_meta,
            expected_t=expected_t,
        )

        cache_path = self.hparams.vis_preds_cache_path
        expected_shape = (expected_t, len(self.visible_cameras))
        if cache_path and os.path.exists(cache_path):
            return load_and_verify_vis_anchor_cache(
                cache_path=cache_path,
                expected_metadata=expected_meta,
                expected_shape=expected_shape,
            )

        full_videos = [
            reconstruct_full_video(img_data_dir, video_prefix, int(cam_id), trainidx, testidx)
            for cam_id in self.visible_cameras
        ]
        dev = resolve_device(self.hparams.vis_extract_device)
        models = load_frozen_video_models(
            video_ckpts=self.hparams.video_ckpts,
            visible_cameras=self.visible_cameras,
            expected_split_protocol=expected_proto,
            use_attention=bool(self.hparams.video_use_attention),
            device=dev,
        )
        vis_preds = extract_visible_camera_predictions(
            full_videos_by_cam=full_videos,
            models=models,
            batch_size=int(self.hparams.vis_extract_batch_size),
            device=dev,
        )
        if cache_path:
            save_vis_anchor_cache(cache_path=cache_path, anchors=vis_preds, metadata=expected_meta)
        return vis_preds

    def _build_datasets(self) -> None:
        assert self.wifi_all is not None
        assert self.vis_preds_all is not None
        assert self.labels_all is not None
        tr_idx = self.split_indices["train"]
        va_idx = self.split_indices["val"]
        te_idx = self.split_indices["test"]
        assert tr_idx is not None and te_idx is not None

        self.data_train = CausalCalibDataset(
            wifi_all=self.wifi_all,
            vis_preds_all=self.vis_preds_all,
            labels_all=self.labels_all,
            indices=tr_idx,
            window_len=self.hparams.window_len,
            pad_mode=self.hparams.pad_mode,
        )
        self.data_val = (
            CausalCalibDataset(
                wifi_all=self.wifi_all,
                vis_preds_all=self.vis_preds_all,
                labels_all=self.labels_all,
                indices=va_idx,
                window_len=self.hparams.window_len,
                pad_mode=self.hparams.pad_mode,
            )
            if va_idx is not None
            else None
        )
        self.data_test = CausalCalibDataset(
            wifi_all=self.wifi_all,
            vis_preds_all=self.vis_preds_all,
            labels_all=self.labels_all,
            indices=te_idx,
            window_len=self.hparams.window_len,
            pad_mode=self.hparams.pad_mode,
        )

    def setup(self, stage: Optional[str] = None) -> None:
        if self.data_train is not None and self.data_test is not None:
            return

        if self.trainer is not None:
            if self.hparams.batch_size % self.trainer.world_size != 0:
                raise RuntimeError(
                    f"Batch size ({self.hparams.batch_size}) is not divisible by "
                    f"world_size ({self.trainer.world_size})."
                )
            self.batch_size_per_device = self.hparams.batch_size // self.trainer.world_size

        data_dir = self.hparams.data_dir
        index_path = os.path.join(data_dir, self.hparams.index_file)
        wifi_path = os.path.join(data_dir, self.hparams.wifi_file)
        label_path = os.path.join(data_dir, self.hparams.label_file)
        img_data_dir = os.path.join(data_dir, self.hparams.img_dir)
        video_prefix = self.hparams.video_save_names[int(self.hparams.video_type_no) - 1]

        trainidx, testidx = load_split_indices(index_path)
        self.wifi_all = load_wifi_array_compat(wifi_path)
        self.labels_all = load_labels_array(label_path)

        if self.wifi_all.shape[0] != TOTAL_TIMESTEPS or self.labels_all.shape[0] != TOTAL_TIMESTEPS:
            raise ValueError(
                f"Expected {TOTAL_TIMESTEPS} timesteps, got wifi={self.wifi_all.shape[0]}, "
                f"labels={self.labels_all.shape[0]}"
            )

        self.vis_preds_all = self._load_or_extract_vis_preds(
            index_path=index_path,
            img_data_dir=img_data_dir,
            video_prefix=video_prefix,
            trainidx=trainidx,
            testidx=testidx,
            expected_t=self.wifi_all.shape[0],
        )

        if self.hparams.split_protocol == "legacy_swap":
            self.split_indices = {
                "train": np.sort(trainidx),
                "val": None if self.hparams.legacy_val_is_none else np.sort(testidx),
                "test": np.sort(testidx),
            }
        else:
            tr_idx, va_idx, te_idx = get_protocol_b_splits()
            self.split_indices = {"train": tr_idx, "val": va_idx, "test": te_idx}

        self._build_datasets()

    def reload_wifi(self, wifi_file: str) -> None:
        """Swap WiFi density map file while reusing cached frozen visible-camera anchors."""
        wifi_path = os.path.join(self.hparams.data_dir, wifi_file)
        new_wifi = load_wifi_array_compat(wifi_path)
        if self.labels_all is None or self.vis_preds_all is None:
            raise RuntimeError("Call setup() before reload_wifi().")
        if new_wifi.shape[0] != self.labels_all.shape[0]:
            raise ValueError(
                f"WiFi timestep count {new_wifi.shape[0]} != labels {self.labels_all.shape[0]}"
            )
        self.wifi_all = new_wifi
        self.hparams["wifi_file"] = str(wifi_file)
        self._build_datasets()

    def train_dataloader(self) -> DataLoader[Any]:
        if self.data_train is None:
            raise RuntimeError("Train dataset is not initialized. Call setup() first.")
        return DataLoader(
            dataset=self.data_train,
            batch_size=self.batch_size_per_device,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=bool(self.hparams.shuffle_train),
        )

    def val_dataloader(self) -> Union[DataLoader[Any], List[Any]]:
        if self.data_val is None:
            return []
        return DataLoader(
            dataset=self.data_val,
            batch_size=self.batch_size_per_device,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=False,
        )

    def test_dataloader(self) -> DataLoader[Any]:
        if self.data_test is None:
            raise RuntimeError("Test dataset is not initialized. Call setup() first.")
        return DataLoader(
            dataset=self.data_test,
            batch_size=self.batch_size_per_device,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=False,
        )

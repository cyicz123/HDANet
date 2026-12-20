import os
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import h5py
import numpy as np
import scipy.io as scio
import torch
from lightning import LightningDataModule
from torch.utils.data import DataLoader, Dataset

BLOCK_SIZE = 76
NUM_BLOCKS = 30
TOTAL_TIMESTEPS = BLOCK_SIZE * NUM_BLOCKS  # 2280

PROTOCOL_B_TRAIN_BLOCKS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 20, 21, 22, 23, 24]
PROTOCOL_B_VAL_BLOCKS = [16, 17, 18]
PROTOCOL_B_TEST_BLOCKS = [12, 13, 14, 26, 27, 28, 29]
PROTOCOL_B_GUARD_BLOCKS = [11, 15, 19, 25]

VALID_SPLIT_PROTOCOLS = ("legacy_swap", "contiguous_guard")


def blocks_to_indices(blocks: Sequence[int], block_size: int = BLOCK_SIZE) -> np.ndarray:
    """Convert contiguous block IDs into sorted 1D sample indices."""
    indices: List[int] = []
    for block_id in blocks:
        start = int(block_id) * block_size
        indices.extend(range(start, start + block_size))
    return np.asarray(indices, dtype=np.int64)


def assert_min_temporal_gap(
    indices_a: np.ndarray,
    indices_b: np.ndarray,
    min_gap: int = BLOCK_SIZE,
    pair_name: str = "",
) -> int:
    """Assert that every cross-split pair is separated by at least ``min_gap`` seconds."""
    if len(indices_a) == 0 or len(indices_b) == 0:
        raise ValueError(f"Empty split encountered during temporal gap check ({pair_name}).")
    min_diff = int(np.min(np.abs(indices_a[:, None] - indices_b[None, :])))
    if min_diff < min_gap:
        raise AssertionError(
            f"Temporal leakage detected for {pair_name}: min |t_a - t_b| = {min_diff} < {min_gap}"
        )
    return min_diff


def load_split_indices(index_path: str) -> Tuple[np.ndarray, np.ndarray]:
    """Load legacy split indices from MAT file with the verified train/test swap."""
    with h5py.File(index_path, "r") as allidxs:
        raw_train = np.transpose(allidxs["trainidx"]).astype(np.int64).squeeze()
        raw_test = np.transpose(allidxs["testidx"]).astype(np.int64).squeeze()

    # Legacy swap aligned with crop_video*_{train,test}.pt
    trainidx, testidx = raw_test, raw_train

    train_set = set(trainidx.tolist())
    test_set = set(testidx.tolist())
    if len(train_set) != len(trainidx) or len(test_set) != len(testidx):
        raise AssertionError("Duplicate indices found inside trainidx or testidx.")
    if train_set & test_set:
        raise AssertionError("trainidx and testidx are not disjoint.")
    if (train_set | test_set) != set(range(TOTAL_TIMESTEPS)):
        raise AssertionError(
            f"Union of trainidx and testidx does not equal 0..{TOTAL_TIMESTEPS - 1}."
        )
    return trainidx, testidx


def load_wifi_array(wifi_path: str) -> np.ndarray:
    """Load WiFi density maps shaped ``(2280, 1, 140, 80)`` in float32."""
    with h5py.File(wifi_path, "r") as data_file:
        data = np.transpose(data_file["des_maps"]).astype(np.float32)
    return np.expand_dims(data, axis=1)


def load_labels_array(label_path: str) -> np.ndarray:
    """Load 5-zone crowd count labels ``[S1..S5]`` and verify ``sum(S1..S5) == Total``."""
    raw = scio.loadmat(label_path)["gt_counts"]
    if raw.ndim != 2 or raw.shape[1] < 6:
        raise ValueError(f"Expected gt_counts with >= 6 columns, got shape {raw.shape}")
    raw_int = raw.astype(np.int64)
    if not np.all(raw_int[:, :5].sum(axis=1) == raw_int[:, 5]):
        raise AssertionError("GT invariant violated: sum(gt_counts[:, :5]) != gt_counts[:, 5]")
    return raw[:, :5].astype(np.float32)


def reconstruct_full_video(
    img_data_dir: str,
    video_prefix: str,
    video_idx: int,
    trainidx: np.ndarray,
    testidx: np.ndarray,
) -> np.ndarray:
    """Deterministically reconstruct time-ordered ``full_video[0..2279]`` from ``_train.pt`` and ``_test.pt``."""
    train_path = os.path.join(img_data_dir, f"{video_prefix}_video{video_idx}_80x160_train.pt")
    test_path = os.path.join(img_data_dir, f"{video_prefix}_video{video_idx}_80x160_test.pt")

    video_train = np.asarray(torch.load(train_path, map_location="cpu", weights_only=False))
    video_test = np.asarray(torch.load(test_path, map_location="cpu", weights_only=False))

    if len(video_train) != len(trainidx) or len(video_test) != len(testidx):
        raise AssertionError(
            f"Video {video_idx} split lengths ({len(video_train)}, {len(video_test)}) "
            f"do not match index lengths ({len(trainidx)}, {len(testidx)})."
        )

    full_video = np.empty((TOTAL_TIMESTEPS, *video_train.shape[1:]), dtype=video_train.dtype)
    full_video[trainidx] = video_train
    full_video[testidx] = video_test
    return full_video


def get_protocol_b_splits() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return Protocol B (``contiguous_guard``) train/val/test indices and enforce >= 76s gap."""
    tr_idx = blocks_to_indices(PROTOCOL_B_TRAIN_BLOCKS, BLOCK_SIZE)
    va_idx = blocks_to_indices(PROTOCOL_B_VAL_BLOCKS, BLOCK_SIZE)
    te_idx = blocks_to_indices(PROTOCOL_B_TEST_BLOCKS, BLOCK_SIZE)

    assert_min_temporal_gap(tr_idx, va_idx, min_gap=BLOCK_SIZE, pair_name="train vs val")
    assert_min_temporal_gap(tr_idx, te_idx, min_gap=BLOCK_SIZE, pair_name="train vs test")
    assert_min_temporal_gap(va_idx, te_idx, min_gap=BLOCK_SIZE, pair_name="val vs test")
    return tr_idx, va_idx, te_idx


class FusionArrayDataset(Dataset):
    """In-memory multi-modal dataset yielding ``((wifi, video), labels_5zone)``."""

    def __init__(
        self,
        wifi_data: np.ndarray,
        video_data: Optional[np.ndarray],
        labels: np.ndarray,
        indices: Optional[np.ndarray] = None,
    ) -> None:
        if indices is not None:
            idx = np.asarray(indices, dtype=np.int64)
            self.wifi_data = wifi_data[idx]
            self.video_data = video_data[idx] if video_data is not None else None
            self.labels = labels[idx]
            self.indices = idx
        else:
            self.wifi_data = wifi_data
            self.video_data = video_data
            self.labels = labels
            self.indices = None
        self.labels = np.asarray(self.labels, dtype=np.float32)

    def __len__(self) -> int:
        return len(self.wifi_data)

    def __getitem__(self, idx: int) -> Tuple[Tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
        wdm = torch.from_numpy(np.ascontiguousarray(self.wifi_data[idx])).to(torch.float32)
        if self.video_data is not None:
            img = torch.from_numpy(np.ascontiguousarray(self.video_data[idx])).to(torch.float32)
        else:
            img = torch.empty((0, 80, 160), dtype=torch.float32)
        target = torch.from_numpy(np.ascontiguousarray(self.labels[idx])).to(torch.float32)
        return (wdm, img), target


class FusionDataset(Dataset):
    """多模态融合数据集，用于WiFi和视频融合人数估计任务（始终返回五区全量真值）。"""

    def __init__(
        self,
        data_dir: str,
        index_file: str,
        wifi_file: str,
        label_file: str,
        img_dir: str,
        fusion_video_scheme: int,
        video_list: List[int],
        video_type_no: int,
        video_save_names: List[str],
        is_training: bool = True,
        split_protocol: str = "legacy_swap",
        split_name: Optional[str] = None,
    ) -> None:
        if split_protocol not in VALID_SPLIT_PROTOCOLS:
            raise ValueError(
                f"Invalid split_protocol '{split_protocol}'. Expected one of {VALID_SPLIT_PROTOCOLS}."
            )
        self.data_dir = data_dir
        self.index_file = index_file
        self.wifi_file = wifi_file
        self.label_file = label_file
        self.img_dir = img_dir
        self.fusion_video_scheme = int(fusion_video_scheme)
        self.video_list = list(video_list)
        self.video_type_no = int(video_type_no)
        self.video_save_names = list(video_save_names)
        self.is_training = is_training
        self.split_protocol = split_protocol
        self.split_name = split_name or ("train" if is_training else "test")
        self._load_data()

    def _load_data(self) -> None:
        index_path = os.path.join(self.data_dir, self.index_file)
        wifi_path = os.path.join(self.data_dir, self.wifi_file)
        label_path = os.path.join(self.data_dir, self.label_file)
        img_data_dir = os.path.join(self.data_dir, self.img_dir)
        video_prefix = self.video_save_names[self.video_type_no - 1]

        trainidx, testidx = load_split_indices(index_path)
        wifi_all = load_wifi_array(wifi_path)
        labels_all = load_labels_array(label_path)

        if self.split_protocol == "legacy_swap":
            if self.split_name == "train":
                idx = trainidx
                suffix = "_train.pt"
            elif self.split_name in ("val", "test"):
                idx = testidx
                suffix = "_test.pt"
            else:
                raise ValueError(f"Unsupported split_name '{self.split_name}' for legacy_swap.")

            self.indices = idx
            self.wifi_data = wifi_all[idx]
            self.labels = labels_all[idx]
            self.video_data = self._load_legacy_videos(img_data_dir, video_prefix, suffix)
        else:
            tr_idx, va_idx, te_idx = get_protocol_b_splits()
            split_map = {"train": tr_idx, "val": va_idx, "test": te_idx}
            if self.split_name not in split_map:
                raise ValueError(f"Unsupported split_name '{self.split_name}' for contiguous_guard.")
            idx = split_map[self.split_name]
            self.indices = idx
            self.wifi_data = wifi_all[idx]
            self.labels = labels_all[idx]
            if self.fusion_video_scheme > 0:
                cam_arrays = [
                    reconstruct_full_video(
                        img_data_dir, video_prefix, int(self.video_list[i]), trainidx, testidx
                    )[idx]
                    for i in range(self.fusion_video_scheme)
                ]
                self.video_data = np.concatenate(cam_arrays, axis=1)
            else:
                self.video_data = None

    def _load_legacy_videos(
        self, img_data_dir: str, video_prefix: str, suffix: str
    ) -> Optional[np.ndarray]:
        if self.fusion_video_scheme <= 0:
            return None
        cam_arrays = []
        for i in range(self.fusion_video_scheme):
            video_idx = int(self.video_list[i])
            video_path = os.path.join(
                img_data_dir,
                f"{video_prefix}_video{video_idx}_80x160{suffix}",
            )
            cam_arrays.append(
                np.asarray(torch.load(video_path, map_location="cpu", weights_only=False))
            )
        return np.concatenate(cam_arrays, axis=1)

    def __len__(self) -> int:
        return len(self.wifi_data)

    def __getitem__(
        self, idx: int
    ) -> Tuple[Tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
        wdm = torch.from_numpy(np.ascontiguousarray(self.wifi_data[idx])).to(torch.float32)
        if self.video_data is not None:
            img = torch.from_numpy(np.ascontiguousarray(self.video_data[idx])).to(torch.float32)
        else:
            img = torch.empty((0, 80, 160), dtype=torch.float32)
        target = torch.from_numpy(np.ascontiguousarray(self.labels[idx])).to(torch.float32)
        return (wdm, img), target


class FusionDataModule(LightningDataModule):
    """`LightningDataModule` for the ADCA WiFi-Video Fusion dataset."""

    def __init__(
        self,
        data_dir: str = "data/adca",
        index_file: str = "trainidx15rand.mat",
        wifi_file: str = "des_maps_wifi_fz15_sigma2_bs1_sw60.mat",
        label_file: str = "gt_counts.mat",
        img_dir: str = "imgdata",
        fusion_video_scheme: int = 3,
        video_list: Sequence[int] = (3, 5, 4, 2, 1),
        video_type_no: int = 3,
        video_save_names: Sequence[str] = ("orig", "roi", "crop", "fg", "fgm"),
        split_protocol: str = "legacy_swap",
        legacy_val_is_none: bool = True,
        train_val_split: Tuple[float, float] = (0.8, 0.2),
        batch_size: int = 64,
        num_workers: int = 0,
        pin_memory: bool = False,
        shuffle_train: bool = False,
        causal_window_k: int = 1,
        drop_incomplete_train_prefix: Optional[bool] = None,
        max_k_ref: int = 30,
        inherent_wifi_window_s: Optional[int] = None,
    ) -> None:
        super().__init__()
        if split_protocol not in VALID_SPLIT_PROTOCOLS:
            raise ValueError(
                f"Invalid split_protocol '{split_protocol}'. Expected one of {VALID_SPLIT_PROTOCOLS}."
            )
        from src.data.causal_wifi_datamodule import (
            resolve_inherent_wifi_window_s,
            validate_causal_window_k,
            validate_positive_int,
        )

        validate_causal_window_k(causal_window_k)
        validate_positive_int(max_k_ref, "max_k_ref")
        resolved_inherent_w = resolve_inherent_wifi_window_s(wifi_file, inherent_wifi_window_s)
        self.save_hyperparameters(logger=False)
        self.resolved_inherent_wifi_window_s = resolved_inherent_w

        self.data_train: Optional[Dataset] = None
        self.data_val: Optional[Dataset] = None
        self.data_test: Optional[Dataset] = None
        self.split_indices: Dict[str, Optional[np.ndarray]] = {}
        self.causal_overlap_report: Dict[str, Any] = {}
        self.batch_size_per_device = batch_size

    def prepare_data(self) -> None:
        if not os.path.isdir(self.hparams.data_dir):
            raise FileNotFoundError(f"Data directory not found: {self.hparams.data_dir}")

    def setup(self, stage: Optional[str] = None) -> None:
        """Load data once and construct protocol-specific train/val/test datasets."""
        if self.data_train is not None:
            return

        if self.trainer is not None:
            if self.hparams.batch_size % self.trainer.world_size != 0:
                raise RuntimeError(
                    f"Batch size ({self.hparams.batch_size}) is not divisible by the number of devices ({self.trainer.world_size})."
                )
            self.batch_size_per_device = self.hparams.batch_size // self.trainer.world_size

        data_dir = self.hparams.data_dir
        index_path = os.path.join(data_dir, self.hparams.index_file)
        wifi_path = os.path.join(data_dir, self.hparams.wifi_file)
        label_path = os.path.join(data_dir, self.hparams.label_file)
        img_data_dir = os.path.join(data_dir, self.hparams.img_dir)

        scheme = int(self.hparams.fusion_video_scheme)
        video_list = list(self.hparams.video_list)
        video_prefix = self.hparams.video_save_names[int(self.hparams.video_type_no) - 1]

        trainidx, testidx = load_split_indices(index_path)
        wifi_all = load_wifi_array(wifi_path)
        labels_all = load_labels_array(label_path)

        from src.data.causal_wifi_datamodule import resolve_inherent_wifi_window_s

        causal_k = int(self.hparams.causal_window_k)
        drop_prefix_opt = self.hparams.drop_incomplete_train_prefix
        effective_drop_prefix = (causal_k > 1) if drop_prefix_opt is None else bool(drop_prefix_opt)
        max_k_ref = int(self.hparams.max_k_ref)
        inherent_wifi_window_s = resolve_inherent_wifi_window_s(
            self.hparams.wifi_file, self.hparams.inherent_wifi_window_s
        )
        self.resolved_inherent_wifi_window_s = inherent_wifi_window_s

        if self.hparams.split_protocol == "legacy_swap":
            video_train = None
            video_test = None
            if scheme > 0:
                tr_cams = []
                te_cams = []
                for i in range(scheme):
                    cam_id = int(video_list[i])
                    tr_p = os.path.join(img_data_dir, f"{video_prefix}_video{cam_id}_80x160_train.pt")
                    te_p = os.path.join(img_data_dir, f"{video_prefix}_video{cam_id}_80x160_test.pt")
                    tr_cams.append(np.asarray(torch.load(tr_p, map_location="cpu", weights_only=False)))
                    te_cams.append(np.asarray(torch.load(te_p, map_location="cpu", weights_only=False)))
                video_train = np.concatenate(tr_cams, axis=1)
                video_test = np.concatenate(te_cams, axis=1)

            if causal_k == 1 and not effective_drop_prefix:
                self.data_train = FusionArrayDataset(wifi_all[trainidx], video_train, labels_all[trainidx])
                self.data_train.indices = trainidx
                self.data_test = FusionArrayDataset(wifi_all[testidx], video_test, labels_all[testidx])
                self.data_test.indices = testidx
                self.data_val = None if self.hparams.legacy_val_is_none else self.data_test
                self.split_indices = {
                    "train": trainidx,
                    "val": None if self.hparams.legacy_val_is_none else testidx,
                    "test": testidx,
                }
            else:
                from src.data.causal_wifi_datamodule import (
                    CausalFusionArrayDataset,
                    filter_causal_train_indices,
                )

                full_video_legacy = None
                if scheme > 0 and video_train is not None and video_test is not None:
                    full_video_legacy = np.empty(
                        (TOTAL_TIMESTEPS, *video_train.shape[1:]), dtype=video_train.dtype
                    )
                    full_video_legacy[trainidx] = video_train
                    full_video_legacy[testidx] = video_test
                tr_filtered = filter_causal_train_indices(
                    trainidx,
                    causal_window_k=causal_k,
                    drop_incomplete_train_prefix=effective_drop_prefix,
                    max_k_ref=max_k_ref,
                )
                self.data_train = CausalFusionArrayDataset(
                    wifi_all, full_video_legacy, labels_all, indices=tr_filtered, causal_window_k=causal_k
                )
                self.data_test = CausalFusionArrayDataset(
                    wifi_all, full_video_legacy, labels_all, indices=testidx, causal_window_k=causal_k
                )
                self.data_val = None if self.hparams.legacy_val_is_none else self.data_test
                self.split_indices = {
                    "train": tr_filtered,
                    "val": None if self.hparams.legacy_val_is_none else testidx,
                    "test": testidx,
                }
        else:
            from src.data.causal_wifi_datamodule import (
                CausalFusionArrayDataset,
                assert_causal_splits_disjoint,
                filter_causal_train_indices,
            )

            tr_idx_raw, va_idx, te_idx = get_protocol_b_splits()
            tr_idx = filter_causal_train_indices(
                tr_idx_raw,
                causal_window_k=causal_k,
                drop_incomplete_train_prefix=effective_drop_prefix,
                max_k_ref=max_k_ref,
            )
            self.causal_overlap_report = assert_causal_splits_disjoint(
                tr_idx,
                va_idx,
                te_idx,
                causal_window_k=causal_k,
                inherent_wifi_window_s=inherent_wifi_window_s,
                split_protocol="contiguous_guard",
            )

            full_video = None
            if scheme > 0:
                cam_full = [
                    reconstruct_full_video(
                        img_data_dir, video_prefix, int(video_list[i]), trainidx, testidx
                    )
                    for i in range(scheme)
                ]
                full_video = np.concatenate(cam_full, axis=1)

            if causal_k == 1 and not effective_drop_prefix:
                self.data_train = FusionArrayDataset(wifi_all, full_video, labels_all, indices=tr_idx)
                self.data_val = FusionArrayDataset(wifi_all, full_video, labels_all, indices=va_idx)
                self.data_test = FusionArrayDataset(wifi_all, full_video, labels_all, indices=te_idx)
            else:
                self.data_train = CausalFusionArrayDataset(
                    wifi_all, full_video, labels_all, indices=tr_idx, causal_window_k=causal_k
                )
                self.data_val = CausalFusionArrayDataset(
                    wifi_all, full_video, labels_all, indices=va_idx, causal_window_k=causal_k
                )
                self.data_test = CausalFusionArrayDataset(
                    wifi_all, full_video, labels_all, indices=te_idx, causal_window_k=causal_k
                )
            self.split_indices = {"train": tr_idx, "val": va_idx, "test": te_idx}

    def train_dataloader(self) -> DataLoader[Any]:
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
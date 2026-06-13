"""
Video-ChatGPT Style Dataset for Stage 2 Training.

参考 Video-ChatGPT 的视频处理方式：
- 从任意长度视频均匀采样 100 帧
- Resize 到指定尺寸
- 支持数据增强

使用方法：
    from data.video_chatgpt_dataset import VideoChatGPTDataset, VideoChatGPTDataModule
    
    dataset = VideoChatGPTDataset(
        video_dir="dataset/ActivityNet_Train_Videos_Video-ChatGPT",
        num_frames=100,
        image_size=384,
    )
"""

import os
import glob
import random
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import pytorch_lightning as pl

# 尝试导入 decord，如果失败则使用 cv2
try:
    from decord import VideoReader, cpu
    USE_DECORD = True
except ImportError:
    USE_DECORD = False
    print("Warning: decord not found, using cv2 for video loading (slower)")

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    cv2 = None
    HAS_CV2 = False


def _drop_file_cache(path: str) -> None:
    """Hint kernel to drop page cache for this file (POSIX_FADV_DONTNEED).

    Each video is read at most once per epoch with a different random temporal
    window, so cache locality is near zero — accumulating decoded mp4 bytes in
    page cache provides no benefit and on containerized runtimes (cgroup v2)
    page cache is counted toward the container's memory.max. For ActivityNet
    (~162 GB of mp4) this otherwise saturates the cgroup and starves new
    allocations because the platform forbids ``echo > drop_caches``.

    Best-effort: silently no-op on platforms without ``posix_fadvise`` or when
    the file can't be re-opened. Calling fadvise on a separate read-only fd
    works regardless of whether the decoder still holds its own fd — the hint
    is keyed on the inode's page cache, not the fd.
    """
    if not hasattr(os, "posix_fadvise"):
        return
    try:
        fd = os.open(path, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
    except OSError:
        pass


def get_seq_frames(total_num_frames: int, desired_num_frames: int) -> List[int]:
    """
    计算均匀采样的帧索引（与 Video-ChatGPT 一致）。
    
    将视频分成 desired_num_frames 个等长片段，从每个片段中取中间帧。
    
    Args:
        total_num_frames: 视频总帧数
        desired_num_frames: 期望采样的帧数
        
    Returns:
        帧索引列表
    """
    seg_size = float(total_num_frames - 1) / desired_num_frames
    
    seq = []
    for i in range(desired_num_frames):
        start = int(np.round(seg_size * i))
        end = int(np.round(seg_size * (i + 1)))
        seq.append((start + end) // 2)
    
    return seq


def load_video_decord(
    video_path: str,
    num_frames: int = 100,
    image_size: int = 384,
) -> np.ndarray:
    """
    使用 decord 加载视频并采样帧。
    
    Args:
        video_path: 视频文件路径
        num_frames: 采样帧数
        image_size: 输出图像尺寸
        
    Returns:
        (num_frames, H, W, 3) numpy array
    """
    vr = VideoReader(video_path, ctx=cpu(0))
    total_frames = len(vr)
    
    # 确定采样帧数
    actual_num_frames = min(total_frames, num_frames)
    
    # 获取均匀采样的帧索引
    frame_indices = get_seq_frames(total_frames, actual_num_frames)
    
    # 读取帧
    frames = vr.get_batch(frame_indices).asnumpy()  # (N, H, W, 3)
    
    # Resize
    if frames.shape[1] != image_size or frames.shape[2] != image_size:
        frames_tensor = torch.from_numpy(frames).permute(0, 3, 1, 2).float()
        frames_tensor = torch.nn.functional.interpolate(
            frames_tensor, 
            size=(image_size, image_size),
            mode='bilinear',
            align_corners=False
        )
        frames = frames_tensor.permute(0, 2, 3, 1).to(torch.uint8).numpy()
    
    # Padding if needed
    if actual_num_frames < num_frames:
        # Repeat the final real frame. Black padding creates an artificial hard
        # cut and teaches presence/trajectory modules about decoder artifacts.
        padding = np.repeat(
            frames[-1:],
            num_frames - actual_num_frames,
            axis=0,
        )
        frames = np.concatenate([frames, padding], axis=0)
    
    return frames


def load_video_cv2(
    video_path: str,
    num_frames: int = 100,
    image_size: int = 384,
) -> np.ndarray:
    """
    使用 cv2 加载视频并采样帧（备用方案）。
    """
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    if total_frames <= 0:
        cap.release()
        raise ValueError(f"Cannot read video: {video_path}")
    
    actual_num_frames = min(total_frames, num_frames)
    frame_indices = get_seq_frames(total_frames, actual_num_frames)
    
    frames = []
    for idx in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = cv2.resize(frame, (image_size, image_size))
            frames.append(frame)
        else:
            # Preserve temporal continuity when one seek/decode fails.
            fallback = (
                frames[-1].copy()
                if frames
                else np.zeros((image_size, image_size, 3), dtype=np.uint8)
            )
            frames.append(fallback)
    
    cap.release()
    
    frames = np.stack(frames, axis=0)
    
    # Padding if needed
    if len(frames) < num_frames:
        padding = np.repeat(frames[-1:], num_frames - len(frames), axis=0)
        frames = np.concatenate([frames, padding], axis=0)
    
    return frames


def load_video(
    video_path: str,
    num_frames: int = 100,
    image_size: int = 384,
) -> np.ndarray:
    """加载视频，自动选择 decord 或 cv2。"""
    if USE_DECORD:
        return load_video_decord(video_path, num_frames, image_size)
    else:
        return load_video_cv2(video_path, num_frames, image_size)


# =============================================================================
# Scene-cut detection utilities (Stage 1)
# =============================================================================

def compute_scene_cut_mask(
    frames: np.ndarray,
    enabled: bool = True,
    method: str = "hsv_bhattacharyya",
    threshold: float = 0.35,
    h_bins: int = 50,
    s_bins: int = 60,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute a lightweight scene-cut mask for consecutive sampled frames.

    Args:
        frames: uint8 RGB frames with shape (T, H, W, 3).
        enabled: If False, returns all-False cuts and all-zero scores.
        method: ``hsv_bhattacharyya`` follows the lightweight strategy used by
            SeC-style scene-adaptive tracking: compare H/S histograms between
            consecutive frames. If OpenCV is unavailable, a normalized RGB L1
            fallback is used automatically.
        threshold: Cut threshold. The recommended first value is 0.35 for HSV
            Bhattacharyya distance.
        h_bins, s_bins: HSV histogram bins.

    Returns:
        scene_cut_mask: bool array (T-1,), where True means a cut between t and t+1.
        scene_cut_score: float32 array (T-1,), detector distance per pair.
    """
    T = int(frames.shape[0])
    if T < 2:
        return np.zeros((0,), dtype=np.bool_), np.zeros((0,), dtype=np.float32)
    if not enabled:
        return np.zeros((T - 1,), dtype=np.bool_), np.zeros((T - 1,), dtype=np.float32)

    scores = []
    use_hsv = method.lower() == "hsv_bhattacharyya" and HAS_CV2
    for t in range(T - 1):
        prev = frames[t]
        curr = frames[t + 1]
        if use_hsv:
            prev_hsv = cv2.cvtColor(prev, cv2.COLOR_RGB2HSV)
            curr_hsv = cv2.cvtColor(curr, cv2.COLOR_RGB2HSV)
            hist_prev = cv2.calcHist([prev_hsv], [0, 1], None, [h_bins, s_bins], [0, 180, 0, 256])
            hist_curr = cv2.calcHist([curr_hsv], [0, 1], None, [h_bins, s_bins], [0, 180, 0, 256])
            cv2.normalize(hist_prev, hist_prev, 0, 1, cv2.NORM_MINMAX)
            cv2.normalize(hist_curr, hist_curr, 0, 1, cv2.NORM_MINMAX)
            score = float(cv2.compareHist(hist_prev, hist_curr, cv2.HISTCMP_BHATTACHARYYA))
        else:
            # Fallback: cheap global RGB distance in [0, 1]. This is less
            # robust than HSV histograms but keeps the dataloader functional.
            score = float(np.mean(np.abs(prev.astype(np.float32) - curr.astype(np.float32))) / 255.0)
        scores.append(score)

    scores = np.asarray(scores, dtype=np.float32)
    cuts = scores > float(threshold)
    return cuts.astype(np.bool_), scores


# =============================================================================
# Chunk-aware loading (Stage 1 fast path)
# =============================================================================
#
# Standard sampling logic computes ``video_size`` (e.g. 100) uniform frame
# indices from the full video; then a contiguous ``chunk_size`` (e.g. 4)
# slice is randomly chosen from those 100 to form one training sample.
#
# Naively this would decode 100 frames just to keep 4. The functions below
# read ONLY the chunk_size frames actually needed, so I/O scales with
# chunk_size rather than video_size — ~25x faster for chunk_size=4 / video_size=100.
# Each epoch picks a different random offset, so multi-epoch training still
# sees a different temporal window of every video.
#
# Returned shape: (chunk_size, H, W, 3), uint8.
# =============================================================================

def _compute_chunk_indices(
    total_frames: int,
    video_size: int,
    chunk_size: int,
    random_offset: bool = True,
) -> List[int]:
    """Return the absolute frame indices for one randomly-placed contiguous chunk.

    Algorithm:
      1. Build the full list of ``video_size`` uniform indices via ``get_seq_frames``
         (same as the non-chunked path — ensures reproducibility / parity with
         Stage 2 sampling).
      2. Pick a random offset ``o`` in ``[0, video_size - chunk_size]``.
      3. Return ``indices[o : o + chunk_size]``.
    """
    if total_frames < 2:
        raise ValueError(f"video has fewer than 2 frames (total={total_frames})")

    # Effective sample length: cap by total frames if the video is shorter
    # than ``video_size`` (rare but happens). chunk_size also auto-degrades.
    effective_video_size = min(total_frames, video_size)
    effective_chunk_size = min(chunk_size, effective_video_size)

    full_indices = get_seq_frames(total_frames, effective_video_size)

    max_offset = effective_video_size - effective_chunk_size
    if max_offset <= 0:
        offset = 0
    elif random_offset:
        offset = random.randint(0, max_offset)
    else:
        # Validation must be repeatable so val/loss selects checkpoints from
        # the same temporal evidence on every validation run.
        offset = max_offset // 2

    chosen = full_indices[offset : offset + effective_chunk_size]
    # Pad to requested chunk_size with the last frame (rare short-video case)
    while len(chosen) < chunk_size:
        chosen.append(chosen[-1])
    return chosen


def load_video_chunk_decord(
    video_path: str,
    video_size: int = 100,
    chunk_size: int = 4,
    image_size: int = 384,
    random_offset: bool = True,
) -> np.ndarray:
    """Load only a random contiguous chunk_size sub-sample via decord.

    Returns: (chunk_size, H, W, 3) uint8.
    """
    vr = VideoReader(video_path, ctx=cpu(0))
    total_frames = len(vr)
    indices = _compute_chunk_indices(
        total_frames, video_size, chunk_size, random_offset=random_offset,
    )

    frames = vr.get_batch(indices).asnumpy()  # (chunk_size, H, W, 3)

    if frames.shape[1] != image_size or frames.shape[2] != image_size:
        frames_tensor = torch.from_numpy(frames).permute(0, 3, 1, 2).float()
        frames_tensor = torch.nn.functional.interpolate(
            frames_tensor,
            size=(image_size, image_size),
            mode='bilinear',
            align_corners=False,
        )
        frames = frames_tensor.permute(0, 2, 3, 1).numpy().astype(np.uint8)

    return frames


def load_video_chunk_cv2(
    video_path: str,
    video_size: int = 100,
    chunk_size: int = 4,
    image_size: int = 384,
    random_offset: bool = True,
) -> np.ndarray:
    """cv2 fallback for chunked loading."""
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        cap.release()
        raise ValueError(f"Cannot read video: {video_path}")

    indices = _compute_chunk_indices(
        total_frames, video_size, chunk_size, random_offset=random_offset,
    )

    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = cv2.resize(frame, (image_size, image_size))
            frames.append(frame)
        else:
            frames.append(np.zeros((image_size, image_size, 3), dtype=np.uint8))
    cap.release()
    return np.stack(frames, axis=0)


def load_video_chunk(
    video_path: str,
    video_size: int = 100,
    chunk_size: int = 4,
    image_size: int = 384,
    random_offset: bool = True,
) -> np.ndarray:
    """Load a random contiguous chunk; auto-pick decord/cv2 backend."""
    if USE_DECORD:
        return load_video_chunk_decord(
            video_path, video_size, chunk_size, image_size,
            random_offset=random_offset,
        )
    else:
        return load_video_chunk_cv2(
            video_path, video_size, chunk_size, image_size,
            random_offset=random_offset,
        )


class VideoChatGPTDataset(Dataset):
    """
    Video-ChatGPT 风格的视频数据集。

    Args:
        video_dir: 视频文件目录
        num_frames: 每个视频均匀采样的帧数（基础 video_size，例如 100）
        image_size: 输出图像尺寸
        video_extensions: 支持的视频文件扩展名
        transform: 可选的数据增强 transform
        normalize_type: 归一化类型 ('siglip', 'imagenet', 'none')
        horizontal_flip: 水平翻转概率 0.5
        chunk_size: 若为 ``None``（默认）→ 输出完整 ``num_frames`` 帧（Stage 2 / 验证用）。
            若为整数 → 在 ``num_frames`` 个等距索引上随机选一个连续 ``chunk_size``
            子区间（Stage 1 训练用），并且只解码这 ``chunk_size`` 帧（fast path，
            I/O 节省 ~num_frames/chunk_size 倍）。每次 ``__getitem__`` 调用使用
            一个新的随机偏移，多 epoch 自然覆盖该视频的不同时间窗口。
    """

    # SigLIP normalization
    SIGLIP_MEAN = [0.5, 0.5, 0.5]
    SIGLIP_STD = [0.5, 0.5, 0.5]

    # ImageNet normalization
    IMAGENET_MEAN = [0.485, 0.456, 0.406]
    IMAGENET_STD = [0.229, 0.224, 0.225]

    def __init__(
        self,
        video_dir: str,
        num_frames: int = 100,
        image_size: int = 384,
        video_extensions: Tuple[str, ...] = ('.mp4', '.avi', '.mkv', '.mov', '.webm'),
        transform: Optional[Any] = None,
        normalize_type: str = 'siglip',
        horizontal_flip: bool = False,
        chunk_size: Optional[int] = None,
        random_chunk: bool = True,
        scene_cut_enabled: bool = False,
        scene_cut_method: str = "hsv_bhattacharyya",
        scene_cut_threshold: float = 0.35,
        scene_cut_h_bins: int = 50,
        scene_cut_s_bins: int = 60,
        scene_cut_prefer_same_shot_chunks: bool = False,
        scene_cut_max_retries: int = 3,
        spatial_aug_enable: bool = False,
        crop_scale_range: Tuple[float, float] = (0.7, 1.0),
        crop_ratio_range: Tuple[float, float] = (0.9, 1.1),
    ):
        super().__init__()

        self.video_dir = Path(video_dir)
        self.num_frames = num_frames
        self.image_size = image_size
        self.transform = transform
        self.normalize_type = normalize_type
        self.horizontal_flip = horizontal_flip
        self.chunk_size = chunk_size
        self.random_chunk = bool(random_chunk)
        self.scene_cut_enabled = scene_cut_enabled
        self.scene_cut_method = scene_cut_method
        self.scene_cut_threshold = float(scene_cut_threshold)
        self.scene_cut_h_bins = int(scene_cut_h_bins)
        self.scene_cut_s_bins = int(scene_cut_s_bins)
        self.scene_cut_prefer_same_shot_chunks = bool(scene_cut_prefer_same_shot_chunks)
        self.scene_cut_max_retries = int(scene_cut_max_retries)
        # Video-consistent spatial augmentation (one crop applied to all frames
        # in a chunk). Used to break the "slot k = fixed image patch" shortcut
        # that produces positional collapse on real video.
        self.spatial_aug_enable = bool(spatial_aug_enable)
        self.crop_scale_range = tuple(crop_scale_range)
        self.crop_ratio_range = tuple(crop_ratio_range)

        if chunk_size is not None:
            if chunk_size <= 0 or chunk_size > num_frames:
                raise ValueError(
                    f"chunk_size must be in (0, num_frames]; "
                    f"got chunk_size={chunk_size}, num_frames={num_frames}"
                )
        
        # 收集所有视频文件
        self.video_paths = []
        for ext in video_extensions:
            self.video_paths.extend(glob.glob(str(self.video_dir / f"*{ext}")))
            self.video_paths.extend(glob.glob(str(self.video_dir / f"**/*{ext}"), recursive=True))
        
        self.video_paths = sorted(list(set(self.video_paths)))
        
        if len(self.video_paths) == 0:
            raise ValueError(f"No video files found in {video_dir}")
        
        print(f"Found {len(self.video_paths)} videos in {video_dir}")
        
        # 设置归一化参数
        if normalize_type == 'siglip':
            self.mean = torch.tensor(self.SIGLIP_MEAN).view(3, 1, 1)
            self.std = torch.tensor(self.SIGLIP_STD).view(3, 1, 1)
        elif normalize_type == 'imagenet':
            self.mean = torch.tensor(self.IMAGENET_MEAN).view(3, 1, 1)
            self.std = torch.tensor(self.IMAGENET_STD).view(3, 1, 1)
        else:
            self.mean = torch.tensor([0.0, 0.0, 0.0]).view(3, 1, 1)
            self.std = torch.tensor([1.0, 1.0, 1.0]).view(3, 1, 1)
    
    def __len__(self) -> int:
        return len(self.video_paths)

    def _apply_video_consistent_crop(self, frames: np.ndarray) -> np.ndarray:
        """Sample a single (y0, x0, h, w) crop and resize all frames to image_size.

        frames: (T, H, W, 3) uint8. Returns (T, image_size, image_size, 3) uint8.
        """
        T, H, W, _ = frames.shape
        target_area = float(H * W)

        # Try up to 10 valid crops, fall back to centre crop if all fail.
        for _ in range(10):
            scale = random.uniform(*self.crop_scale_range)
            ratio = random.uniform(*self.crop_ratio_range)
            crop_area = target_area * scale
            crop_w = int(round((crop_area * ratio) ** 0.5))
            crop_h = int(round((crop_area / ratio) ** 0.5))
            if 0 < crop_w <= W and 0 < crop_h <= H:
                y0 = random.randint(0, H - crop_h)
                x0 = random.randint(0, W - crop_w)
                cropped = frames[:, y0:y0 + crop_h, x0:x0 + crop_w, :]
                break
        else:
            crop_h = int(round(H * min(self.crop_scale_range)))
            crop_w = int(round(W * min(self.crop_scale_range)))
            y0 = (H - crop_h) // 2
            x0 = (W - crop_w) // 2
            cropped = frames[:, y0:y0 + crop_h, x0:x0 + crop_w, :]

        if cropped.shape[1] == self.image_size and cropped.shape[2] == self.image_size:
            return cropped

        if HAS_CV2:
            out = np.empty(
                (T, self.image_size, self.image_size, 3), dtype=cropped.dtype,
            )
            for t in range(T):
                out[t] = cv2.resize(
                    cropped[t], (self.image_size, self.image_size),
                    interpolation=cv2.INTER_LINEAR,
                )
            return out

        # Torch fallback (slower) — keeps things functional without cv2.
        tens = torch.from_numpy(cropped).permute(0, 3, 1, 2).float()
        tens = torch.nn.functional.interpolate(
            tens, size=(self.image_size, self.image_size),
            mode='bilinear', align_corners=False,
        )
        return tens.permute(0, 2, 3, 1).numpy().astype(cropped.dtype)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        # 尝试加载，失败则 retry 其他视频（最多 3 次）
        max_retries = 3

        for attempt in range(max_retries + 1):
            try_idx = idx if attempt == 0 else random.randint(0, len(self.video_paths) - 1)
            video_path = self.video_paths[try_idx]

            try:
                # 加载视频，并在归一化前做 scene-cut 检测。
                # scene_cut_mask[t] = True 表示 sampled frame t 和 t+1 之间发生切换。
                if self.chunk_size is not None:
                    scene_retries = (
                        self.scene_cut_max_retries
                        if (self.scene_cut_enabled and self.scene_cut_prefer_same_shot_chunks)
                        else 0
                    )
                    frames = None
                    scene_cut_mask = None
                    scene_cut_score = None
                    for scene_attempt in range(scene_retries + 1):
                        # Stage-1 fast path: only decode chunk_size frames
                        cand_frames = load_video_chunk(
                            video_path,
                            video_size=self.num_frames,
                            chunk_size=self.chunk_size,
                            image_size=self.image_size,
                            random_offset=self.random_chunk,
                        )
                        cand_mask, cand_score = compute_scene_cut_mask(
                            cand_frames,
                            enabled=self.scene_cut_enabled,
                            method=self.scene_cut_method,
                            threshold=self.scene_cut_threshold,
                            h_bins=self.scene_cut_h_bins,
                            s_bins=self.scene_cut_s_bins,
                        )
                        frames = cand_frames
                        scene_cut_mask = cand_mask
                        scene_cut_score = cand_score
                        if not (self.scene_cut_enabled and self.scene_cut_prefer_same_shot_chunks):
                            break
                        if not bool(cand_mask.any()):
                            break
                else:
                    # Default path: decode full num_frames (Stage 2 / val)
                    frames = load_video(video_path, self.num_frames, self.image_size)
                    scene_cut_mask, scene_cut_score = compute_scene_cut_mask(
                        frames,
                        enabled=self.scene_cut_enabled,
                        method=self.scene_cut_method,
                        threshold=self.scene_cut_threshold,
                        h_bins=self.scene_cut_h_bins,
                        s_bins=self.scene_cut_s_bins,
                    )
                # frames: (T_out, H, W, 3) uint8

                # 数据增强：水平翻转 (同一 chunk 内所有帧共享同一参数)
                if self.horizontal_flip and random.random() > 0.5:
                    frames = frames[:, :, ::-1, :].copy()

                # Video-consistent random resized crop: sample crop ONCE per
                # __getitem__ and apply to every frame in the chunk. Keeps the
                # temporal correspondence intact while breaking the absolute
                # image-coordinate shortcut.
                if self.spatial_aug_enable:
                    frames = self._apply_video_consistent_crop(frames)

                # 转换为 tensor: (T, H, W, 3) -> (T, 3, H, W)
                frames = torch.from_numpy(frames).permute(0, 3, 1, 2).float()

                # 归一化到 [0, 1]
                frames = frames / 255.0

                # 应用归一化
                frames = (frames - self.mean) / self.std

                # 应用额外的 transform
                if self.transform is not None:
                    frames = self.transform(frames)

                _drop_file_cache(video_path)

                return {
                    'video': frames,  # (T_out, C, H, W)
                    'video_path': video_path,
                    'video_id': Path(video_path).stem,
                    'scene_cut_mask': torch.from_numpy(scene_cut_mask).bool(),  # (T_out-1,)
                    'scene_cut_score': torch.from_numpy(scene_cut_score).float(),  # (T_out-1,)
                }

            except Exception as e:
                if attempt < max_retries:
                    logging.warning(
                        f"Error loading video {video_path} (attempt {attempt + 1}/{max_retries}): {e}. "
                        f"Retrying with a different video."
                    )
                else:
                    logging.error(
                        f"Failed to load video after {max_retries} retries. "
                        f"Last error: {e}."
                    )
                    raise RuntimeError(
                        f"Unable to decode a valid training video after "
                        f"{max_retries + 1} attempts"
                    ) from e


class VideoChatGPTDataModule(pl.LightningDataModule):
    """
    PyTorch Lightning DataModule for Video-ChatGPT dataset.

    Args:
        chunk_size: If set (e.g. 4 for Stage 1), every dataset sample is one
            random contiguous ``chunk_size``-frame window drawn from the
            ``num_frames`` uniform frame indices (Stage 2 keeps this at None
            and gets the full ``num_frames`` per sample).
    """

    def __init__(
        self,
        video_dir: str,
        num_frames: int = 100,
        image_size: int = 384,
        batch_size: int = 1,
        num_workers: int = 4,
        val_ratio: float = 0.02,
        normalize_type: str = 'siglip',
        horizontal_flip: bool = True,
        prefetch_factor: int = 4,
        chunk_size: Optional[int] = None,
        scene_cut_enabled: bool = False,
        scene_cut_method: str = "hsv_bhattacharyya",
        scene_cut_threshold: float = 0.35,
        scene_cut_h_bins: int = 50,
        scene_cut_s_bins: int = 60,
        scene_cut_prefer_same_shot_chunks: bool = False,
        scene_cut_max_retries: int = 3,
        spatial_aug_enable: bool = False,
        crop_scale_range: Tuple[float, float] = (0.7, 1.0),
        crop_ratio_range: Tuple[float, float] = (0.9, 1.1),
    ):
        super().__init__()

        self.video_dir = video_dir
        self.num_frames = num_frames
        self.image_size = image_size
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.val_ratio = val_ratio
        self.normalize_type = normalize_type
        self.horizontal_flip = horizontal_flip
        self.prefetch_factor = prefetch_factor
        self.chunk_size = chunk_size
        self.scene_cut_enabled = scene_cut_enabled
        self.scene_cut_method = scene_cut_method
        self.scene_cut_threshold = float(scene_cut_threshold)
        self.scene_cut_h_bins = int(scene_cut_h_bins)
        self.scene_cut_s_bins = int(scene_cut_s_bins)
        self.scene_cut_prefer_same_shot_chunks = bool(scene_cut_prefer_same_shot_chunks)
        self.scene_cut_max_retries = int(scene_cut_max_retries)
        self.spatial_aug_enable = bool(spatial_aug_enable)
        self.crop_scale_range = tuple(crop_scale_range)
        self.crop_ratio_range = tuple(crop_ratio_range)

        self.train_dataset = None
        self.val_dataset = None

    def setup(self, stage: Optional[str] = None):
        # 只创建一个 dataset 实例来收集所有视频路径（避免重复 glob 扫描）
        full_dataset = VideoChatGPTDataset(
            video_dir=self.video_dir,
            num_frames=self.num_frames,
            image_size=self.image_size,
            normalize_type=self.normalize_type,
            horizontal_flip=False,
            chunk_size=self.chunk_size,
            scene_cut_enabled=self.scene_cut_enabled,
            scene_cut_method=self.scene_cut_method,
            scene_cut_threshold=self.scene_cut_threshold,
            scene_cut_h_bins=self.scene_cut_h_bins,
            scene_cut_s_bins=self.scene_cut_s_bins,
            scene_cut_prefer_same_shot_chunks=self.scene_cut_prefer_same_shot_chunks,
            scene_cut_max_retries=self.scene_cut_max_retries,
            spatial_aug_enable=False,  # Train dataset re-enables below.
            crop_scale_range=self.crop_scale_range,
            crop_ratio_range=self.crop_ratio_range,
        )
        all_paths = full_dataset.video_paths

        # 划分训练集和验证集
        total_size = len(all_paths)
        val_size = int(total_size * self.val_ratio)
        train_size = total_size - val_size

        # 使用固定种子划分
        generator = torch.Generator().manual_seed(42)
        train_indices, val_indices = torch.utils.data.random_split(
            range(total_size),
            [train_size, val_size],
            generator=generator,
        )

        # 复用同一个 dataset 对象作为训练集，直接修改属性
        self.train_dataset = full_dataset
        self.train_dataset.video_paths = [all_paths[i] for i in train_indices.indices]
        self.train_dataset.horizontal_flip = self.horizontal_flip
        self.train_dataset.spatial_aug_enable = self.spatial_aug_enable

        # 验证集：浅拷贝 + 修改路径和增强（chunk_size 共享同一值）
        import copy
        self.val_dataset = copy.copy(full_dataset)
        self.val_dataset.video_paths = [all_paths[i] for i in val_indices.indices]
        self.val_dataset.horizontal_flip = False
        self.val_dataset.spatial_aug_enable = False  # 验证集不做空间增强
        self.val_dataset.random_chunk = False
        # Retrying the same deterministic center chunk cannot find a different
        # shot, so disable same-shot resampling for validation.
        self.val_dataset.scene_cut_prefer_same_shot_chunks = False

        logging.info(
            f"Train size: {len(self.train_dataset)}, Val size: {len(self.val_dataset)}, "
            f"chunk_size={self.chunk_size}, num_frames={self.num_frames}, "
            f"scene_cut_enabled={self.scene_cut_enabled}, scene_cut_threshold={self.scene_cut_threshold}"
        )
    
    def train_dataloader(self):
        kwargs = dict(
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True,
            drop_last=True,
            persistent_workers=self.num_workers > 0,
        )
        if self.num_workers > 0:
            kwargs["prefetch_factor"] = self.prefetch_factor
        return DataLoader(self.train_dataset, **kwargs)
    
    def val_dataloader(self):
        kwargs = dict(
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
            drop_last=False,
            persistent_workers=self.num_workers > 0,
        )
        if self.num_workers > 0:
            kwargs["prefetch_factor"] = self.prefetch_factor
        return DataLoader(self.val_dataset, **kwargs)


def test_dataset():
    """测试数据集加载。"""
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--video_dir', type=str, required=True)
    parser.add_argument('--num_frames', type=int, default=100)
    parser.add_argument('--image_size', type=int, default=384)
    args = parser.parse_args()
    
    dataset = VideoChatGPTDataset(
        video_dir=args.video_dir,
        num_frames=args.num_frames,
        image_size=args.image_size,
    )
    
    print(f"Dataset size: {len(dataset)}")
    
    # 加载一个样本
    sample = dataset[0]
    print(f"Video shape: {sample['video'].shape}")
    print(f"Video path: {sample['video_path']}")
    print(f"Video range: [{sample['video'].min():.3f}, {sample['video'].max():.3f}]")


if __name__ == "__main__":
    test_dataset()

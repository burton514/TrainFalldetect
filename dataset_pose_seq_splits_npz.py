import glob
import os
from typing import Optional

import numpy as np
import torch
from torch.utils.data import Dataset

from model_pose_seq import CNN_BiLSTM_Attn


def _safe_diff(arr: np.ndarray, axis: int = 0):
    d = np.diff(arr, axis=axis)
    pad_shape = list(d.shape)
    pad_shape[axis] = 1
    pad = np.zeros(pad_shape, dtype=arr.dtype)
    return np.concatenate([pad, d], axis=axis)


def _torso_angle_deg_seq(xy01: np.ndarray, conf: np.ndarray, conf_thr: float = 0.05):
    """Compute torso angle (deg) per frame from normalized xy.

    Angle is 0 when upright (vertical), increases when lying.
    Uses shoulders (5,6) and hips (11,12) when available; otherwise falls back.
    """
    T = xy01.shape[0]
    ang = np.zeros((T,), dtype=np.float32)
    for t in range(T):
        ct = conf[t]
        # shoulder midpoint
        sh = None
        if ct[5] >= conf_thr and ct[6] >= conf_thr:
            sh = 0.5 * (xy01[t, 5] + xy01[t, 6])
        elif ct[5] >= conf_thr:
            sh = xy01[t, 5]
        elif ct[6] >= conf_thr:
            sh = xy01[t, 6]

        hp = None
        if ct[11] >= conf_thr and ct[12] >= conf_thr:
            hp = 0.5 * (xy01[t, 11] + xy01[t, 12])
        elif ct[11] >= conf_thr:
            hp = xy01[t, 11]
        elif ct[12] >= conf_thr:
            hp = xy01[t, 12]

        if sh is None or hp is None:
            # fallback: use head (0) and hip if possible
            if ct[0] >= conf_thr and hp is not None:
                sh = xy01[t, 0]
            else:
                ang[t] = 0.0
                continue

        v = sh - hp
        dx = abs(float(v[0]))
        dy = abs(float(v[1])) + 1e-9
        ang[t] = float(np.degrees(np.arctan2(dx, dy)))
    return ang


def _body_height_seq(xy01: np.ndarray, conf: np.ndarray, conf_thr: float = 0.05):
    """Approx body height per frame: y-span of visible keypoints in normalized coords."""
    T = xy01.shape[0]
    out = np.zeros((T,), dtype=np.float32)
    for t in range(T):
        m = conf[t] >= conf_thr
        if int(m.sum()) < 4:
            out[t] = 0.0
            continue
        ys = xy01[t, m, 1]
        out[t] = float(max(ys.max() - ys.min(), 0.0))
    return out


def featurize_pose_seq(x_norm_t173: np.ndarray, cfg) -> np.ndarray:
    """Build IMU-like kinematic features from normalized pose.

    Input:
      x_norm_t173: (T,17,3) = (x,y,conf) AFTER normalize (mode=cfg.norm_mode)
    Output:
      (T,17,C) where C = cfg.in_ch (default 9)
        0: x
        1: y
        2: conf
        3: dx
        4: dy
        5: ddx
        6: ddy
        7: torso_angle_deg (broadcast)
        8: body_height (broadcast)
    """
    x = np.asarray(x_norm_t173, dtype=np.float32)
    xy = x[..., :2]
    conf = np.clip(x[..., 2:3], 0.0, 1.0)

    dxy = _safe_diff(xy, axis=0)
    ddxy = _safe_diff(dxy, axis=0)

    ang = _torso_angle_deg_seq(xy, conf[..., 0], conf_thr=float(getattr(cfg, 'norm_conf_thr', 0.05)))
    bh = _body_height_seq(xy, conf[..., 0], conf_thr=float(getattr(cfg, 'norm_conf_thr', 0.05)))

    # broadcast globals (T,1,1) -> (T,17,1)
    ang = np.repeat(ang[:, None, None], xy.shape[1], axis=1)
    bh = np.repeat(bh[:, None, None], xy.shape[1], axis=1)

    feat = np.concatenate([xy, conf, dxy, ddxy, ang, bh], axis=-1).astype(np.float32)

    # If cfg.in_ch differs, truncate/pad deterministically
    C = int(getattr(cfg, 'in_ch', feat.shape[-1]))
    if feat.shape[-1] > C:
        feat = feat[..., :C]
    elif feat.shape[-1] < C:
        pad = np.zeros((feat.shape[0], feat.shape[1], C - feat.shape[-1]), dtype=np.float32)
        feat = np.concatenate([feat, pad], axis=-1)

    return feat

try:
    from config_pose_seq import CFG
except Exception:
    CFG = None


# COCO-17 flip pairs
COCO17_FLIP_PAIRS = [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16)]
LIMB_GROUPS = [
    [0, 1, 2, 3, 4],          # head + eyes + ears
    [5, 7, 9],                # left arm
    [6, 8, 10],               # right arm
    [11, 13, 15],             # left leg
    [12, 14, 16],             # right leg
    [5, 6, 11, 12],           # torso anchors
]


def list_npz_files(poses_root, split, cls):
    return sorted(glob.glob(os.path.join(poses_root, split, cls, "*.npz")))


def load_npz_pose(path, num_kp=17):
    """
    Support BOTH:
      - New format: keys ['xy','conf',...]
      - Old format: keys ['kpts','conf','bbox',...]
    Return pose: (F,17,3) = (x,y,conf)
    """
    d = np.load(path, allow_pickle=True)
    keys = set(d.keys())

    if "xy" in keys and "conf" in keys:
        xy = d["xy"].astype(np.float32)
        cf = d["conf"].astype(np.float32)
    elif "kpts_xy" in keys and "conf" in keys:
        xy = d["kpts_xy"].astype(np.float32)
        cf = d["conf"].astype(np.float32)
    elif "kpts" in keys:
        kpts = d["kpts"].astype(np.float32)
        if kpts.ndim == 3 and kpts.shape[1] == num_kp:
            if kpts.shape[2] == 2:
                xy = kpts
                cf = d["conf"].astype(np.float32) if "conf" in keys else (np.linalg.norm(xy, axis=-1) > 0).astype(np.float32)
            elif kpts.shape[2] == 3:
                xy = kpts[..., :2]
                cf = kpts[..., 2]
            else:
                raise ValueError(f"Unsupported kpts last dim {kpts.shape} in {path}")
        elif kpts.ndim == 4 and kpts.shape[2] == num_kp:
            if kpts.shape[3] == 2:
                xy = kpts[:, 0, :, :]
                cf = d["conf"].astype(np.float32) if "conf" in keys else (np.linalg.norm(xy, axis=-1) > 0).astype(np.float32)
            elif kpts.shape[3] == 3:
                xy = kpts[:, 0, :, :2]
                cf = kpts[:, 0, :, 2]
            else:
                raise ValueError(f"Unsupported kpts shape {kpts.shape} in {path}")
        else:
            raise ValueError(f"Bad kpts shape {kpts.shape} in {path}")
    else:
        raise ValueError(f"Unknown npz keys {list(d.keys())} in {path}")

    if cf.ndim == 3 and cf.shape[-1] == 1:
        cf = cf[..., 0]
    if cf.ndim == 1:
        cf = np.repeat(cf[:, None], num_kp, axis=1)

    if xy.ndim != 3 or xy.shape[1:] != (num_kp, 2):
        raise ValueError(f"Bad xy shape {xy.shape} in {path}")
    if cf.ndim != 2 or cf.shape != (xy.shape[0], num_kp):
        raise ValueError(f"Bad conf shape {cf.shape} in {path}")

    pose = np.concatenate([xy, cf[..., None]], axis=-1).astype(np.float32)
    return pose


def _midpoint(a, b):
    return 0.5 * (a + b)


def _frame_center_scale(xy_t: np.ndarray, conf_t: np.ndarray, conf_thr: float = 0.05, eps: float = 1e-6):
    """
    Robust center/scale for one frame.
    center ưu tiên mid-hip, fallback sang visible median.
    scale ưu tiên shoulder-hip torso, fallback sang bbox size của keypoint visible.
    """
    valid = conf_t >= conf_thr

    lh, rh = 11, 12
    ls, rs = 5, 6

    if valid[lh] and valid[rh]:
        center = _midpoint(xy_t[lh], xy_t[rh])
    elif valid[lh]:
        center = xy_t[lh]
    elif valid[rh]:
        center = xy_t[rh]
    elif valid.any():
        center = np.median(xy_t[valid], axis=0)
    else:
        center = np.zeros((2,), dtype=np.float32)

    sh = None
    hp = None
    if valid[ls] and valid[rs]:
        sh = _midpoint(xy_t[ls], xy_t[rs])
    elif valid[ls]:
        sh = xy_t[ls]
    elif valid[rs]:
        sh = xy_t[rs]

    if valid[lh] and valid[rh]:
        hp = _midpoint(xy_t[lh], xy_t[rh])
    elif valid[lh]:
        hp = xy_t[lh]
    elif valid[rh]:
        hp = xy_t[rh]

    if sh is not None and hp is not None:
        torso = float(np.linalg.norm(sh - hp))
        scale = max(torso, eps)
    elif valid.sum() >= 2:
        vis = xy_t[valid]
        span_x = float(vis[:, 0].max() - vis[:, 0].min())
        span_y = float(vis[:, 1].max() - vis[:, 1].min())
        scale = max(max(span_x, span_y), eps)
    else:
        scale = 1.0

    return center.astype(np.float32), float(scale)


def normalize_pose_seq(x, eps=1e-6, conf_thr: float = 0.05, clip_xy: Optional[float] = 3.0, mode: str = "frame"):
    """Normalize pose sequence.

    Args:
      x: (T,17,3) with (x,y,conf)
      mode:
        - "frame": center/scale per-frame (cũ)
        - "seq": center/scale theo whole window (mới) để giữ tín hiệu động học (fall: height shrink, head drop...)
    """
    mode = (mode or "frame").lower().strip()
    x = np.asarray(x, dtype=np.float32)
    xy = x[..., :2].copy()
    conf = np.clip(x[..., 2:3].copy(), 0.0, 1.0)

    if mode not in ("frame", "seq"):
        mode = "frame"

    if mode == "frame":
        out_xy = np.zeros_like(xy, dtype=np.float32)
        prev_center = np.zeros((2,), dtype=np.float32)
        prev_scale = 1.0

        for t in range(x.shape[0]):
            center, scale = _frame_center_scale(xy[t], conf[t, :, 0], conf_thr=conf_thr, eps=eps)
            if not np.isfinite(scale) or scale <= eps:
                scale = prev_scale
            if not np.all(np.isfinite(center)):
                center = prev_center
            prev_center = center
            prev_scale = scale
            out_xy[t] = (xy[t] - center[None, :]) / max(scale, eps)

        if clip_xy is not None and clip_xy > 0:
            out_xy = np.clip(out_xy, -float(clip_xy), float(clip_xy))

        return np.concatenate([out_xy, conf], axis=-1).astype(np.float32)

    # mode == "seq": compute a single center/scale for the whole window
    centers = []
    scales = []
    for t in range(x.shape[0]):
        c, s = _frame_center_scale(xy[t], conf[t, :, 0], conf_thr=conf_thr, eps=eps)
        if np.all(np.isfinite(c)) and np.isfinite(s) and s > eps:
            centers.append(c)
            scales.append(float(s))

    if len(centers) == 0:
        center = np.zeros((2,), dtype=np.float32)
        scale = 1.0
    else:
        center = np.median(np.stack(centers, axis=0), axis=0).astype(np.float32)
        scale = float(np.median(np.array(scales, dtype=np.float32)))
        scale = max(scale, eps)

    out_xy = (xy - center[None, None, :]) / scale
    if clip_xy is not None and clip_xy > 0:
        out_xy = np.clip(out_xy, -float(clip_xy), float(clip_xy))

    return np.concatenate([out_xy.astype(np.float32), conf], axis=-1).astype(np.float32)


def hflip_pose_seq(x, num_kp=17):
    y = x.copy()
    y[..., 0] = -y[..., 0]
    for a, b in COCO17_FLIP_PAIRS:
        if a < num_kp and b < num_kp:
            y[:, [a, b], :] = y[:, [b, a], :]
    return y


def _rotate_xy(xy: np.ndarray, deg: float):
    rad = np.deg2rad(deg)
    c, s = np.cos(rad), np.sin(rad)
    R = np.array([[c, -s], [s, c]], dtype=np.float32)
    return xy @ R.T


def _resample_time(y: np.ndarray, new_idx: np.ndarray):
    T, K, C = y.shape
    out = np.zeros_like(y)
    base = np.arange(T, dtype=np.float32)
    for k in range(K):
        for c in range(C):
            out[:, k, c] = np.interp(new_idx, base, y[:, k, c])
    return out


def augment_pose_seq(x, cfg):
    y = x.copy().astype(np.float32)
    T = y.shape[0]

    # 1) time warp bằng resample mềm thay vì xóa frame cứng
    if float(getattr(cfg, "aug_time_warp_p", 0.0)) > 0 and T >= 8 and np.random.rand() < float(getattr(cfg, "aug_time_warp_p", 0.0)):
        speed = np.random.uniform(0.90, 1.12)
        center = np.linspace(0, T - 1, T, dtype=np.float32)
        src = (center - center.mean()) / max(speed, 1e-6) + center.mean()
        src = np.clip(src, 0, T - 1)
        y = _resample_time(y, src.astype(np.float32))

    # 2) affine nhẹ trên skeleton đã normalize
    rot_deg = float(getattr(cfg, "aug_rot_deg", 0.0))
    if rot_deg > 0:
        deg = np.random.uniform(-rot_deg, rot_deg)
        y[..., :2] = _rotate_xy(y[..., :2].reshape(-1, 2), deg).reshape(T, y.shape[1], 2)

    scale_min = float(getattr(cfg, "aug_scale_min", 1.0))
    scale_max = float(getattr(cfg, "aug_scale_max", 1.0))
    if scale_max > 0 and (abs(scale_min - 1.0) > 1e-6 or abs(scale_max - 1.0) > 1e-6):
        sc = np.random.uniform(scale_min, scale_max)
        y[..., :2] *= sc

    shift_std = float(getattr(cfg, "aug_shift_std", 0.0))
    if shift_std > 0:
        shift = np.random.randn(1, 1, 2).astype(np.float32) * shift_std
        y[..., :2] += shift

    jitter_std = float(getattr(cfg, "aug_jitter_std", 0.0))
    if jitter_std > 0:
        noise = np.random.randn(*y[..., :2].shape).astype(np.float32) * jitter_std
        y[..., :2] += noise

    conf_noise_std = float(getattr(cfg, "aug_conf_noise_std", 0.0))
    if conf_noise_std > 0:
        y[..., 2] = np.clip(y[..., 2] + np.random.randn(*y[..., 2].shape).astype(np.float32) * conf_noise_std, 0.0, 1.0)

    # 3) keypoint dropout: tắt cả conf, xy giữ nguyên để tránh làm vỡ cấu trúc quá mạnh
    kp_drop_p = float(getattr(cfg, "aug_kp_drop_p", 0.0))
    if kp_drop_p > 0:
        drop = (np.random.rand(*y[..., 2].shape) < kp_drop_p).astype(np.float32)
        y[..., 2] *= (1.0 - drop)

    # 4) temporal mask: giả lập mất tracking 1 đoạn ngắn
    time_mask_p = float(getattr(cfg, "aug_time_mask_p", 0.0))
    time_mask_max = int(getattr(cfg, "aug_time_mask_max", 0))
    if time_mask_p > 0 and time_mask_max > 0 and T >= 4 and np.random.rand() < time_mask_p:
        mlen = np.random.randint(1, min(time_mask_max, T // 3) + 1)
        s = np.random.randint(0, T - mlen + 1)
        y[s:s + mlen, :, 2] *= np.random.uniform(0.0, 0.2)

    # 5) structured occlusion: drop cả limb/head/torso trong một đoạn ngắn
    limb_drop_p = float(getattr(cfg, "aug_limb_drop_p", 0.0))
    limb_drop_max_frames = int(getattr(cfg, "aug_limb_drop_max_frames", 0))
    if limb_drop_p > 0 and limb_drop_max_frames > 0 and T >= 4 and np.random.rand() < limb_drop_p:
        group = LIMB_GROUPS[np.random.randint(0, len(LIMB_GROUPS))]
        mlen = np.random.randint(1, min(limb_drop_max_frames, max(1, T // 2)) + 1)
        s = np.random.randint(0, T - mlen + 1)
        y[s:s + mlen, group, 2] *= np.random.uniform(0.0, 0.1)

    # 6) freeze a short segment to mimic tracker sticking / paused motion
    freeze_p = float(getattr(cfg, "aug_freeze_p", 0.0))
    freeze_max_frames = int(getattr(cfg, "aug_freeze_max_frames", 0))
    if freeze_p > 0 and freeze_max_frames > 0 and T >= 4 and np.random.rand() < freeze_p:
        flen = np.random.randint(1, min(freeze_max_frames, max(1, T // 4)) + 1)
        s = np.random.randint(1, T - flen + 1)
        y[s:s + flen, :, :2] = y[s - 1:s, :, :2]

    if np.random.rand() < float(getattr(cfg, "aug_hflip_p", 0.0)):
        y = hflip_pose_seq(y, int(getattr(cfg, "num_kp", 17)))

    clip_xy = float(getattr(cfg, "norm_clip_xy", 3.0))
    if clip_xy > 0:
        y[..., :2] = np.clip(y[..., :2], -clip_xy, clip_xy)
    y[..., 2] = np.clip(y[..., 2], 0.0, 1.0)
    return y.astype(np.float32)


class PoseSeqDatasetNPZ(Dataset):
    """
    Reads:
      pose_npz/<split>/normal/*.npz
      pose_npz/<split>/fall/*.npz
    Build windows -> (seq_len,17,3)

    Tương thích cả 2 cách gọi:
      PoseSeqDatasetNPZ(cfg, split="train", training=True)
      PoseSeqDatasetNPZ(split="train")
    """

    def __init__(self, cfg=None, split: str = "train", training: Optional[bool] = None):
        if isinstance(cfg, str) and split == "train":
            # backward-safe: PoseSeqDatasetNPZ("val")
            split = cfg
            cfg = None
        if cfg is None:
            if CFG is None:
                raise ValueError("cfg is required when config_pose_seq.CFG cannot be imported.")
            cfg = CFG()

        self.cfg = cfg
        self.split = str(split)
        self.training = (self.split.lower() == "train") if training is None else bool(training)

        normal_files = list_npz_files(self.cfg.poses_root, self.split, "normal")
        fall_files = list_npz_files(self.cfg.poses_root, self.split, "fall")

        self.files = [(p, 0) for p in normal_files] + [(p, 1) for p in fall_files]
        self.cache = {}
        self.index = []  # (path, start, label)

        for path, label in self.files:
            pose = load_npz_pose(path, num_kp=int(self.cfg.num_kp))
            self.cache[path] = pose
            F = int(pose.shape[0])
            if F < int(self.cfg.seq_len):
                continue
            for s in range(0, F - int(self.cfg.seq_len) + 1, int(self.cfg.stride)):
                self.index.append((path, s, int(label)))

        if self.training:
            self._subsample_redundant_windows()
            if bool(getattr(self.cfg, "pos_window_mining", False)):
                self._mine_positive_windows()
            if bool(getattr(self.cfg, "hard_negative_mining", False)):
                self._mine_hard_negative_windows()

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        path, s, label = self.index[idx]
        if self.training:
            max_jit = int(getattr(self.cfg, "train_start_jitter", 0))
            if max_jit > 0:
                pose = self.cache[path]
                max_start = max(int(pose.shape[0]) - int(self.cfg.seq_len), 0)
                s = int(np.clip(s + np.random.randint(-max_jit, max_jit + 1), 0, max_start))
        x = self.cache[path][s:s + int(self.cfg.seq_len)].copy()

        x[..., 2] = np.clip(x[..., 2], 0.0, 1.0)
        x = normalize_pose_seq(
            x,
            conf_thr=float(getattr(self.cfg, "norm_conf_thr", 0.05)),
            clip_xy=float(getattr(self.cfg, "norm_clip_xy", 3.0)),
            mode=str(getattr(self.cfg, "norm_mode", "frame")),
        )

        # Augment in (x,y,conf) space only, then featurize to match cfg.in_ch
        if self.training and bool(getattr(self.cfg, "aug_enable", False)):
            x = augment_pose_seq(x, self.cfg)

        x = featurize_pose_seq(x, self.cfg)
        x = torch.tensor(x, dtype=torch.float32)
        y = torch.tensor(float(label), dtype=torch.float32)
        return x, y

    def _subsample_redundant_windows(self):
        keep_every = max(int(getattr(self.cfg, "normal_keep_every", 1)), 1)
        if keep_every <= 1:
            return

        normal_by_path = {}
        fall_windows = []
        for path, s, label in self.index:
            if int(label) == 0:
                normal_by_path.setdefault(path, []).append((path, s, 0))
            else:
                fall_windows.append((path, s, 1))

        new_index = list(fall_windows)
        for path, items in normal_by_path.items():
            items = sorted(items, key=lambda z: z[1])
            kept = items[::keep_every]
            if items and items[-1] not in kept:
                kept.append(items[-1])
            new_index.extend(kept)

        self.index = sorted(new_index, key=lambda z: (z[0], z[1], z[2]))

    def _score_window(self, pose_F173: np.ndarray, s: int) -> float:
        x = pose_F173[s:s + int(self.cfg.seq_len)].copy()
        x = normalize_pose_seq(
            x,
            conf_thr=float(getattr(self.cfg, "norm_conf_thr", 0.05)),
            clip_xy=float(getattr(self.cfg, "norm_clip_xy", 3.0)),
            mode=str(getattr(self.cfg, "norm_mode", "frame")),
        )
        head_y = x[:, 0, 1]
        hip_y = 0.5 * (x[:, 11, 1] + x[:, 12, 1])
        head_drop = float(head_y[-1] - head_y[0])
        hip_drop = float(hip_y[-1] - hip_y[0])
        head_vel = float(np.abs(np.diff(head_y)).max()) if len(head_y) > 1 else 0.0
        conf_mean = float(x[..., 2].mean())
        return head_drop + 0.5 * head_vel + 0.3 * hip_drop + 0.1 * conf_mean

    def _mine_hard_negative_windows(self):
        """Hard Negative Mining cho NORMAL windows.

        Chạy 1 lượt inference bằng model đã train để chọn các window NORMAL khó (p cao) theo từng video.
        Giữ lại: top max(hn_keep_min, hn_keep_ratio * num_windows_per_video).

        Lưu ý: scoring dùng input đã normalize (mode=cfg.norm_mode) nhưng KHÔNG augment.
        """
        ckpt_path = str(getattr(self.cfg, "hn_ckpt_path", "") or "").strip()
        if ckpt_path and (not os.path.isabs(ckpt_path)):
            ckpt_path = os.path.join(str(getattr(self.cfg, "root_dir", "")), ckpt_path)
        if not ckpt_path:
            ckpt_path = str(getattr(self.cfg, "save_path", ""))
        if not ckpt_path or (not os.path.exists(ckpt_path)):
            return

        hn_keep_ratio = float(getattr(self.cfg, "hn_keep_ratio", 0.35))
        hn_keep_min = int(getattr(self.cfg, "hn_keep_min", 8))

        device = "cuda" if torch.cuda.is_available() else "cpu"
        try:
            ckpt = torch.load(ckpt_path, map_location=device)
        except Exception:
            # fallback CPU load
            ckpt = torch.load(ckpt_path, map_location="cpu")
            device = "cpu"

        state_dict = ckpt.get("model", ckpt.get("state_dict", ckpt)) if isinstance(ckpt, dict) else ckpt
        model = CNN_BiLSTM_Attn(self.cfg).to(device)
        model.load_state_dict(state_dict)
        model.eval()

        # group normal windows by path
        normal_by_path = {}
        fall_windows = []
        for path, s, label in self.index:
            if int(label) == 0:
                normal_by_path.setdefault(path, []).append(int(s))
            else:
                fall_windows.append((path, int(s), 1))

        new_index = list(fall_windows)
        seq_len = int(getattr(self.cfg, "seq_len", 30))

        with torch.no_grad():
            for path, starts in normal_by_path.items():
                pose = self.cache.get(path)
                if pose is None:
                    continue
                if len(starts) == 0:
                    continue

                # build windows tensor in mini-batches
                probs = []
                batch = []
                batch_starts = []

                def flush():
                    nonlocal batch, batch_starts, probs
                    if not batch:
                        return
                    xt = torch.tensor(np.stack(batch, axis=0), dtype=torch.float32, device=device)
                    logits, _ = model(xt)
                    p = torch.sigmoid(logits).detach().cpu().numpy().reshape(-1).astype(np.float32)
                    probs.extend(p.tolist())
                    batch = []
                    batch_starts = []

                for s in starts:
                    win = pose[s:s + seq_len].copy()
                    if win.shape[0] != seq_len:
                        continue
                    win[..., 2] = np.clip(win[..., 2], 0.0, 1.0)
                    win = normalize_pose_seq(
                        win,
                        conf_thr=float(getattr(self.cfg, "norm_conf_thr", 0.05)),
                        clip_xy=float(getattr(self.cfg, "norm_clip_xy", 3.0)),
                        mode=str(getattr(self.cfg, "norm_mode", "frame")),
                    )
                    win = featurize_pose_seq(win, self.cfg)
                    batch.append(win.astype(np.float32))
                    batch_starts.append(int(s))
                    if len(batch) >= int(getattr(self.cfg, "batch_size", 24)):
                        flush()

                flush()

                # align probs with starts length (some starts may be skipped if too short)
                # rebuild list of valid starts by same loop
                valid_starts = []
                for s in starts:
                    if pose[s:s + seq_len].shape[0] == seq_len:
                        valid_starts.append(int(s))

                if not probs or len(probs) != len(valid_starts):
                    # safety fallback: keep simple subsample
                    keep_every = max(int(getattr(self.cfg, "normal_keep_every", 2)), 1)
                    kept = sorted(valid_starts)[::keep_every]
                    for s in kept:
                        new_index.append((path, int(s), 0))
                    continue

                scored = list(zip(valid_starts, probs))
                scored.sort(key=lambda t: t[1], reverse=True)
                k = max(hn_keep_min, int(round(len(scored) * hn_keep_ratio)))
                k = min(k, len(scored))
                keep_starts = set(int(s) for s, _ in scored[:k])

                for s in valid_starts:
                    if int(s) in keep_starts:
                        new_index.append((path, int(s), 0))

        self.index = new_index

    def _mine_positive_windows(self):
        keep_ratio = float(getattr(self.cfg, "pos_keep_ratio", 0.35))
        keep_min = int(getattr(self.cfg, "pos_keep_min", 8))
        expand_radius = int(getattr(self.cfg, "pos_expand_radius", 1))

        normal_windows = []
        fall_windows_by_path = {}

        for (path, s, label) in self.index:
            if int(label) == 0:
                normal_windows.append((path, s, 0))
            else:
                fall_windows_by_path.setdefault(path, []).append(int(s))

        new_index = list(normal_windows)
        for path, starts in fall_windows_by_path.items():
            pose = self.cache[path]
            scored = [(s, self._score_window(pose, s)) for s in starts]
            scored.sort(key=lambda t: t[1], reverse=True)
            k = max(keep_min, int(round(len(scored) * keep_ratio)))
            k = min(k, len(scored))

            selected = set()
            starts_sorted = sorted(starts)
            stride = max(int(getattr(self.cfg, "stride", 1)), 1)
            for s, _ in scored[:k]:
                selected.add(int(s))
                for r in range(1, expand_radius + 1):
                    selected.add(int(s - r * stride))
                    selected.add(int(s + r * stride))

            for s in starts_sorted:
                if s in selected:
                    new_index.append((path, s, 1))

        self.index = new_index

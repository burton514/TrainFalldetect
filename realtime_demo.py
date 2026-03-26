import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
import os
import time
import argparse
from collections import deque

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from config_pose_seq import CFG
from model_pose_seq import CNN_BiLSTM_Attn
from dataset_pose_seq_splits_npz import normalize_pose_seq, featurize_pose_seq


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CKPT_MAIN = os.path.join(SCRIPT_DIR, "best_pose_seq_model.pt")
DEFAULT_CKPT_ALARM = os.path.join(SCRIPT_DIR, "best_pose_seq_model_best_alarm_f2.pt")


# ===================== FALL THRESHOLDS =====================
THR_HIGH = 0.30
THR_LOW = 0.20
MEAN_GATE = 0.22
VERY_HIGH_P = 0.85

K = 3
N = 5
STREAK = 3

RECENT_WIN = 30
MIN_WINDOWS_BEFORE_DECISION = 2
PROB_EMA_ALPHA = 0.55
ENSEMBLE_MAIN_W = 0.55
ENSEMBLE_ALARM_W = 0.45
# ===========================================================


# ===================== PERSON DETECT =======================
BOX_CONF_THR = 0.25
KP_DRAW_THR = 0.15
KP_VALID_THR = 0.15
MIN_KP_COUNT = 4
MIN_BBOX_AREA_RATIO = 0.005

START_FRAMES = 3
STOP_FRAMES = 8
# ===========================================================


# ===================== ARM + TRANSITION ====================
UPRIGHT_ANG_THR = 30.0
LYING_ANG_THR = 65.0
ARM_UPRIGHT_FRAMES = 20
TRANSITION_LOOKBACK = 10
TRANSITION_ANG_DELTA_THR = 25.0
# ===========================================================


# ===================== IMPACT / FAST TILT ==================
IMPACT_LOOKBACK = 10
ANGLE_CHANGE_THR = 25.0
HEAD_DROP_REL_THR = 0.25
HEAD_VEL_REL_THR = 0.06

FAST_TILT_LOOKBACK = 10
FAST_TILT_ANGLE_DELTA_THR = 30.0
FAST_TILT_SPEED_THR = 4.0
FAST_TILT_HEAD_DROP_THR = 0.18

COLLAPSE_LOOKBACK = 12
COLLAPSE_ANGLE_DELTA_THR = 24.0
COLLAPSE_SPEED_THR = 3.0
COLLAPSE_HH_VERT_DROP_THR = 0.35
COLLAPSE_BODY_HEIGHT_SHRINK_THR = 0.28

LYING_STILL_LOOKBACK = 10
LYING_STILL_TAIL_FRAMES = 6
LYING_STILL_ANG_THR = 58.0
LYING_STILL_BODY_HEIGHT_RATIO_THR = 0.62
LYING_STILL_MOTION_THR = 0.030
# ===========================================================


# ===================== FALL LATCH + RECOVERY ===============
RECOVERY_MIN_SECONDS = 10.0
RECOVERY_UPRIGHT_ANG_THR = 35.0
RECOVERY_UPRIGHT_FRAMES = 18
RECOVERY_P_THR = 0.18
RECOVERY_LOWPROB_WINDOWS = 6
RECOVERY_MOVE_LOOKBACK = 12
RECOVERY_MOVE_THR = 0.012
RECOVERY_MOVE_FRAMES = 12
# ===========================================================


COCO_EDGES = [
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
    (0, 5), (0, 6),
]


def _fmt_p(x):
    return "--" if x is None else f"{float(x):.3f}"


def open_capture(video_path=None, cam_idx=0):
    if video_path:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {video_path}")
        return cap, f"video={video_path}"
    cap = cv2.VideoCapture(cam_idx)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open webcam index: {cam_idx}")
    return cap, f"cam={cam_idx}"


def load_runtime_thresholds(cfg, ckpt, override_thr_high=-1.0):
    thr_high = None
    if isinstance(ckpt, dict):
        for k in ("best_thr", "thr", "threshold"):
            if k in ckpt:
                try:
                    thr_high = float(ckpt[k])
                    break
                except Exception:
                    pass
        report = ckpt.get("report") if isinstance(ckpt.get("report"), dict) else None
        if thr_high is None and report is not None:
            for k in ("best_thr", "thr"):
                if k in report:
                    try:
                        thr_high = float(report[k])
                        break
                    except Exception:
                        pass

    if override_thr_high is not None and override_thr_high > 0:
        thr_high = float(override_thr_high)
    if thr_high is None:
        thr_high = 0.30

    thr_low = max(0.14, thr_high - 0.12)
    mean_gate = max(0.18, thr_high - 0.08)
    very_high_p = max(0.85, thr_high + 0.45)
    return float(thr_high), float(thr_low), float(mean_gate), float(very_high_p)


def ema_update(prev, cur, alpha=0.55):
    if prev is None:
        return float(cur)
    return float(alpha * cur + (1.0 - alpha) * prev)


def tail_streak(binary_arr):
    cur = 0
    for v in reversed(binary_arr):
        if v == 1:
            cur += 1
        else:
            break
    return cur


def pick_main_person(result):
    if result.boxes is None or len(result.boxes) == 0 or result.keypoints is None or len(result.keypoints) == 0:
        return None

    xyxy = result.boxes.xyxy.cpu().numpy().astype(np.float32)
    conf_box = result.boxes.conf.cpu().numpy().astype(np.float32) if result.boxes.conf is not None else np.ones((len(xyxy),), dtype=np.float32)
    kp_conf = result.keypoints.conf.cpu().numpy().astype(np.float32)

    areas = np.maximum(0.0, xyxy[:, 2] - xyxy[:, 0]) * np.maximum(0.0, xyxy[:, 3] - xyxy[:, 1])
    kp_ok = (kp_conf >= KP_VALID_THR).sum(axis=1).astype(np.float32)
    score = areas * np.clip(conf_box, 0.0, 1.0) * (1.0 + 0.08 * kp_ok)
    if len(score) == 0:
        return None
    return int(np.argmax(score))


def draw_bbox_and_pose(frame, xy_px, conf, bbox_xyxy, box_conf=None):
    x1, y1, x2, y2 = bbox_xyxy
    cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
    label = "person"
    if box_conf is not None:
        label += f" {box_conf:.2f}"
    cv2.putText(frame, label, (int(x1), max(0, int(y1) - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    for a, b in COCO_EDGES:
        if conf[a] >= KP_DRAW_THR and conf[b] >= KP_DRAW_THR:
            xa, ya = xy_px[a]
            xb, yb = xy_px[b]
            cv2.line(frame, (int(xa), int(ya)), (int(xb), int(yb)), (0, 255, 255), 2)

    for i in range(xy_px.shape[0]):
        if conf[i] >= KP_DRAW_THR:
            x, y = xy_px[i]
            cv2.circle(frame, (int(x), int(y)), 3, (0, 255, 255), -1)


def get_head_point(xy01_t, conf_t, thr=0.15):
    if conf_t[0] >= thr:
        return xy01_t[0]
    if conf_t[5] >= thr and conf_t[6] >= thr:
        return 0.5 * (xy01_t[5] + xy01_t[6])
    if conf_t[5] >= thr:
        return xy01_t[5]
    if conf_t[6] >= thr:
        return xy01_t[6]
    return None


def get_hip_point(xy01_t, conf_t, thr=0.15):
    if conf_t[11] >= thr and conf_t[12] >= thr:
        return 0.5 * (xy01_t[11] + xy01_t[12])
    if conf_t[11] >= thr:
        return xy01_t[11]
    if conf_t[12] >= thr:
        return xy01_t[12]
    return None


def head_hip_angle_deg(xy01_t, conf_t, thr=0.15):
    head = get_head_point(xy01_t, conf_t, thr=thr)
    hip = get_hip_point(xy01_t, conf_t, thr=thr)
    if head is None or hip is None:
        return None
    v = head - hip
    dx = abs(float(v[0]))
    dy = abs(float(v[1])) + 1e-9
    ang = np.degrees(np.arctan2(dx, dy))
    return float(ang)


def torso_angle_deg(xy01_t, conf_t, thr=0.15):
    needed = [5, 6, 11, 12]
    if any(conf_t[i] < thr for i in needed):
        hh = head_hip_angle_deg(xy01_t, conf_t, thr=thr)
        return hh
    sh = 0.5 * (xy01_t[5] + xy01_t[6])
    hp = 0.5 * (xy01_t[11] + xy01_t[12])
    v = sh - hp
    dx = abs(float(v[0]))
    dy = abs(float(v[1])) + 1e-9
    ang = np.degrees(np.arctan2(dx, dy))
    return float(ang)


def compute_body_height_from_kp(xy01, conf, thr=0.15):
    hs = []
    for t in range(xy01.shape[0]):
        m = conf[t] >= thr
        if m.sum() < 4:
            continue
        y = xy01[t, m, 1]
        h = float(y.max() - y.min())
        if h > 1e-6:
            hs.append(h)
    return float(np.median(hs)) if hs else 0.0


def compute_frame_body_height(xy01_t, conf_t, thr=0.15):
    m = conf_t >= thr
    if int(m.sum()) < 4:
        return np.nan
    y = xy01_t[m, 1]
    h = float(y.max() - y.min())
    return np.nan if h <= 1e-6 else h


def _fill_nan_1d(arr):
    arr = np.array(arr, dtype=np.float32)
    if arr.size == 0:
        return arr
    if np.all(np.isnan(arr)):
        return np.zeros_like(arr, dtype=np.float32)
    for i in range(1, len(arr)):
        if np.isnan(arr[i]):
            arr[i] = arr[i - 1]
    for i in range(len(arr) - 2, -1, -1):
        if np.isnan(arr[i]):
            arr[i] = arr[i + 1]
    return arr


def compute_impact(window_t173_xy01conf):
    xy01 = window_t173_xy01conf[..., :2]
    conf = window_t173_xy01conf[..., 2]
    bh = compute_body_height_from_kp(xy01, conf, thr=KP_VALID_THR)
    if bh <= 1e-6:
        return False, {"bh": 0.0, "angle_change": 0.0, "head_drop_rel": 0.0, "head_vel_rel": 0.0}

    head_y = []
    for t in range(xy01.shape[0]):
        head = get_head_point(xy01[t], conf[t], thr=KP_VALID_THR)
        head_y.append(float(head[1]) if head is not None else np.nan)
    head_y = _fill_nan_1d(head_y)

    head_drop_rel = float((head_y[-1] - head_y[0]) / bh)
    head_vel_rel = float((np.max(np.abs(np.diff(head_y))) / bh) if len(head_y) > 1 else 0.0)

    angles = []
    for t in range(xy01.shape[0]):
        a = torso_angle_deg(xy01[t], conf[t], thr=KP_VALID_THR)
        if a is not None:
            angles.append(a)
    angle_change = float(np.max(angles) - np.min(angles)) if len(angles) >= 2 else 0.0

    impact = (angle_change >= ANGLE_CHANGE_THR) or (
        (head_drop_rel >= HEAD_DROP_REL_THR) and (head_vel_rel >= HEAD_VEL_REL_THR)
    )
    return bool(impact), {
        "bh": bh,
        "angle_change": angle_change,
        "head_drop_rel": head_drop_rel,
        "head_vel_rel": head_vel_rel,
    }


def compute_transition_upright_to_lying(window_t173_xy01conf):
    xy01 = window_t173_xy01conf[..., :2]
    conf = window_t173_xy01conf[..., 2]

    angs = []
    for t in range(xy01.shape[0]):
        a = torso_angle_deg(xy01[t], conf[t], thr=KP_VALID_THR)
        if a is not None:
            angs.append(a)

    if len(angs) < 2:
        return False, {"ang_start": None, "ang_end": None, "ang_delta": 0.0}

    head = min(3, len(angs))
    tail = min(3, len(angs))
    ang_start = float(np.median(angs[:head]))
    ang_end = float(np.median(angs[-tail:]))
    ang_delta = float(np.max(angs) - np.min(angs))

    trans = (
        (ang_start <= (UPRIGHT_ANG_THR + 5.0))
        and (ang_end >= LYING_ANG_THR)
        and (ang_delta >= TRANSITION_ANG_DELTA_THR)
    )
    return bool(trans), {"ang_start": ang_start, "ang_end": ang_end, "ang_delta": ang_delta}


def compute_fast_head_hip_tilt(window_t173_xy01conf):
    """Điều kiện chính theo yêu cầu: từ mông/hip đến đầu ngả xuống nhanh."""
    xy01 = window_t173_xy01conf[..., :2]
    conf = window_t173_xy01conf[..., 2]
    bh = compute_body_height_from_kp(xy01, conf, thr=KP_VALID_THR)
    if bh <= 1e-6:
        return False, {"ang_start": None, "ang_end": None, "ang_delta": 0.0, "max_speed": 0.0, "head_drop_rel": 0.0}

    angs = []
    head_y = []
    for t in range(xy01.shape[0]):
        a = head_hip_angle_deg(xy01[t], conf[t], thr=KP_VALID_THR)
        angs.append(np.nan if a is None else a)
        head = get_head_point(xy01[t], conf[t], thr=KP_VALID_THR)
        head_y.append(np.nan if head is None else float(head[1]))

    angs = _fill_nan_1d(angs)
    head_y = _fill_nan_1d(head_y)
    if len(angs) < 3:
        return False, {"ang_start": None, "ang_end": None, "ang_delta": 0.0, "max_speed": 0.0, "head_drop_rel": 0.0}

    head_n = min(3, len(angs))
    tail_n = min(3, len(angs))
    ang_start = float(np.median(angs[:head_n]))
    ang_end = float(np.median(angs[-tail_n:]))
    ang_delta = float(np.max(angs) - np.min(angs))
    max_speed = float(np.max(np.maximum(np.diff(angs), 0.0))) if len(angs) > 1 else 0.0
    head_drop_rel = float((head_y[-1] - head_y[0]) / bh)

    fast_tilt = (
        (ang_start <= (UPRIGHT_ANG_THR + 8.0))
        and (ang_end >= LYING_ANG_THR)
        and (ang_delta >= FAST_TILT_ANGLE_DELTA_THR)
        and (max_speed >= FAST_TILT_SPEED_THR)
        and (head_drop_rel >= FAST_TILT_HEAD_DROP_THR)
    )
    return bool(fast_tilt), {
        "ang_start": ang_start,
        "ang_end": ang_end,
        "ang_delta": ang_delta,
        "max_speed": max_speed,
        "head_drop_rel": head_drop_rel,
    }


def compute_bend_collapse(window_t173_xy01conf):
    """Cho phép trường hợp đang cúi nhanh rồi đổ hẳn xuống. Không bắt buộc bắt đầu hoàn toàn upright."""
    xy01 = window_t173_xy01conf[..., :2]
    conf = window_t173_xy01conf[..., 2]
    bh = compute_body_height_from_kp(xy01, conf, thr=KP_VALID_THR)
    if bh <= 1e-6 or xy01.shape[0] < 3:
        return False, {"ang_start": None, "ang_end": None, "ang_delta": 0.0, "max_speed": 0.0, "hh_vert_drop": 0.0, "body_h_shrink": 0.0}

    angs, hh_vert, body_h = [], [], []
    for t in range(xy01.shape[0]):
        a = head_hip_angle_deg(xy01[t], conf[t], thr=KP_VALID_THR)
        angs.append(np.nan if a is None else a)
        head = get_head_point(xy01[t], conf[t], thr=KP_VALID_THR)
        hip = get_hip_point(xy01[t], conf[t], thr=KP_VALID_THR)
        if head is None or hip is None:
            hh_vert.append(np.nan)
        else:
            hh_vert.append(abs(float(head[1] - hip[1])))
        body_h.append(compute_frame_body_height(xy01[t], conf[t], thr=KP_VALID_THR))

    angs = _fill_nan_1d(angs)
    hh_vert = _fill_nan_1d(hh_vert)
    body_h = _fill_nan_1d(body_h)

    if len(angs) < 3:
        return False, {"ang_start": None, "ang_end": None, "ang_delta": 0.0, "max_speed": 0.0, "hh_vert_drop": 0.0, "body_h_shrink": 0.0}

    head_n = min(3, len(angs))
    tail_n = min(3, len(angs))
    ang_start = float(np.median(angs[:head_n]))
    ang_end = float(np.median(angs[-tail_n:]))
    ang_delta = float(np.max(angs) - np.min(angs))
    max_speed = float(np.max(np.maximum(np.diff(angs), 0.0))) if len(angs) > 1 else 0.0

    hh_start = float(np.median(hh_vert[:head_n]))
    hh_end = float(np.median(hh_vert[-tail_n:]))
    hh_vert_drop = max(0.0, float((hh_start - hh_end) / max(hh_start, 1e-6)))

    bh_start = float(np.median(body_h[:head_n]))
    bh_end = float(np.median(body_h[-tail_n:]))
    body_h_shrink = max(0.0, float((bh_start - bh_end) / max(bh_start, 1e-6)))

    collapse = (
        (ang_delta >= COLLAPSE_ANGLE_DELTA_THR)
        and (max_speed >= COLLAPSE_SPEED_THR)
        and ((hh_vert_drop >= COLLAPSE_HH_VERT_DROP_THR) or (body_h_shrink >= COLLAPSE_BODY_HEIGHT_SHRINK_THR))
    )
    return bool(collapse), {
        "ang_start": ang_start,
        "ang_end": ang_end,
        "ang_delta": ang_delta,
        "max_speed": max_speed,
        "hh_vert_drop": hh_vert_drop,
        "body_h_shrink": body_h_shrink,
    }


def compute_lie_still(window_t173_xy01conf):
    """Sau khi thân người ngả nhanh, phải nằm/đổ thấp và nằm yên mới xác nhận FALL để tránh nhầm cúi người nhanh."""
    xy01 = window_t173_xy01conf[..., :2]
    conf = window_t173_xy01conf[..., 2]
    bh = compute_body_height_from_kp(xy01, conf, thr=KP_VALID_THR)
    if bh <= 1e-6 or xy01.shape[0] < 3:
        return False, {"ang_end": 0.0, "tail_motion": 0.0, "valid_pairs": 0, "body_h_ratio": 1.0}

    angs = []
    body_h = []
    for t in range(xy01.shape[0]):
        a = torso_angle_deg(xy01[t], conf[t], thr=KP_VALID_THR)
        angs.append(np.nan if a is None else a)
        body_h.append(compute_frame_body_height(xy01[t], conf[t], thr=KP_VALID_THR))
    angs = _fill_nan_1d(angs)
    body_h = _fill_nan_1d(body_h)
    tail_n = min(3, len(angs))
    ang_end = float(np.median(angs[-tail_n:]))

    ref_n = min(5, len(body_h))
    ref_h = float(np.max(body_h[:ref_n])) if ref_n > 0 else bh
    end_h = float(np.median(body_h[-tail_n:]))
    body_h_ratio = float(end_h / max(ref_h, 1e-6))

    start_t = max(1, xy01.shape[0] - LYING_STILL_TAIL_FRAMES)
    tail_vals = []
    valid_pairs = 0
    for t in range(start_t, xy01.shape[0]):
        valid = (conf[t] >= KP_VALID_THR) & (conf[t - 1] >= KP_VALID_THR)
        if int(valid.sum()) < 4:
            continue
        d = np.linalg.norm(xy01[t, valid] - xy01[t - 1, valid], axis=-1)
        tail_vals.append(float(np.median(d) / bh))
        valid_pairs += 1

    tail_motion = float(np.mean(tail_vals)) if tail_vals else 0.0
    low_posture = (ang_end >= LYING_STILL_ANG_THR) or (body_h_ratio <= LYING_STILL_BODY_HEIGHT_RATIO_THR)
    lie_still = low_posture and (tail_motion <= LYING_STILL_MOTION_THR) and (valid_pairs >= 2)
    return bool(lie_still), {"ang_end": ang_end, "tail_motion": tail_motion, "valid_pairs": valid_pairs, "body_h_ratio": body_h_ratio}


def compute_motion_energy(recent_pose_frames):
    if len(recent_pose_frames) < 3:
        return 0.0
    arr = np.stack(list(recent_pose_frames), axis=0).astype(np.float32)
    xy01 = arr[..., :2]
    conf = arr[..., 2]
    bh = compute_body_height_from_kp(xy01, conf, thr=KP_VALID_THR)
    if bh <= 1e-6:
        return 0.0

    vals = []
    for t in range(1, arr.shape[0]):
        valid = (conf[t] >= KP_VALID_THR) & (conf[t - 1] >= KP_VALID_THR)
        if int(valid.sum()) < 4:
            continue
        d = np.linalg.norm(xy01[t, valid] - xy01[t - 1, valid], axis=-1)
        vals.append(float(np.median(d) / bh))

    if not vals:
        return 0.0
    return float(np.mean(vals))


def resolve_checkpoint_paths(cfg, args):
    """Ưu tiên dùng trực tiếp 2 file model nằm cùng thư mục với realtime_demo.py."""
    single_ckpt = getattr(args, "ckpt", "").strip()
    if single_ckpt:
        return single_ckpt, ""

    arg_main = getattr(args, "ckpt_main", "").strip()
    arg_alarm = getattr(args, "ckpt_alarm", "").strip()

    # 1) Ưu tiên các file model đặt cạnh realtime_demo.py để chạy trực tiếp không cần truyền tham số.
    ckpt_main = arg_main or (DEFAULT_CKPT_MAIN if os.path.exists(DEFAULT_CKPT_MAIN) else "")
    ckpt_alarm = arg_alarm or (DEFAULT_CKPT_ALARM if os.path.exists(DEFAULT_CKPT_ALARM) else "")

    # 2) Fallback sang đường dẫn trong config nếu chưa có file cạnh script.
    if not ckpt_main:
        ckpt_main = cfg.save_path

    # 3) Nếu chưa có checkpoint alarm thì tự suy ra từ checkpoint chính.
    if not ckpt_alarm:
        root, ext = os.path.splitext(ckpt_main)
        cand = root + "_best_alarm_f2" + ext
        if os.path.exists(cand):
            ckpt_alarm = cand

    if ckpt_alarm and os.path.abspath(ckpt_alarm) == os.path.abspath(ckpt_main):
        ckpt_alarm = ""
    return ckpt_main, ckpt_alarm


def load_single_fall_model(ckpt_path, cfg, device):
    ckpt = torch.load(ckpt_path, map_location=device)
    state_dict = ckpt.get("model", ckpt.get("state_dict", ckpt)) if isinstance(ckpt, dict) else ckpt
    model = CNN_BiLSTM_Attn(cfg).to(device)
    model.load_state_dict(state_dict)
    model.eval()
    thr = None
    if isinstance(ckpt, dict):
        try:
            thr = float(ckpt.get("best_thr")) if ckpt.get("best_thr") is not None else None
        except Exception:
            thr = None
    return model, ckpt, thr


@torch.no_grad()
def infer_window_probs(models_dict, window_t173_xy01conf, device, cfg):
    x3 = normalize_pose_seq(
        window_t173_xy01conf,
        conf_thr=float(getattr(cfg, "norm_conf_thr", 0.05)),
        clip_xy=float(getattr(cfg, "norm_clip_xy", 3.0)),
        mode=str(getattr(cfg, "norm_mode", "frame")),
    )
    x = featurize_pose_seq(x3, cfg)
    xt = torch.tensor(x, dtype=torch.float32).unsqueeze(0).to(device)

    p_main = None
    p_alarm = None
    if models_dict.get("main") is not None:
        logits_main, _ = models_dict["main"](xt)
        p_main = float(torch.sigmoid(logits_main).item())
    if models_dict.get("alarm") is not None:
        logits_alarm, _ = models_dict["alarm"](xt)
        p_alarm = float(torch.sigmoid(logits_alarm).item())

    if (p_main is not None) and (p_alarm is not None):
        p_fused = float(ENSEMBLE_MAIN_W * p_main + ENSEMBLE_ALARM_W * p_alarm)
    elif p_main is not None:
        p_fused = float(p_main)
    elif p_alarm is not None:
        p_fused = float(p_alarm)
    else:
        raise RuntimeError("No fall model is loaded.")

    return {"main": p_main, "alarm": p_alarm, "fused": p_fused}


def apply_fall_rules(prob_buf, impact_buf, trans_buf, fast_tilt_buf, collapse_buf, lying_still_buf, armed):
    if len(prob_buf) == 0:
        return "NORMAL", "no_probs_yet", {
            "max_p": 0.0, "mean_p": 0.0, "pos_low": 0, "st_tail": 0,
            "impact_recent": False, "trans_recent": False, "fast_tilt_recent": False,
            "collapse_recent": False, "lying_still_recent": False,
        }

    probs = np.array(prob_buf, dtype=np.float32)
    max_p = float(probs.max())
    mean_p = float(probs.mean())

    pos_low_arr = (probs >= THR_LOW).astype(np.int32)
    pos_low = int(pos_low_arr.sum())
    st_tail = tail_streak(pos_low_arr.tolist())

    impacts = list(impact_buf)
    trans = list(trans_buf)
    fast_tilts = list(fast_tilt_buf)
    collapses = list(collapse_buf)
    lying_stills = list(lying_still_buf)
    impact_recent = any(impacts[-min(len(impacts), IMPACT_LOOKBACK):]) if impacts else False
    trans_recent = any(trans[-min(len(trans), TRANSITION_LOOKBACK):]) if trans else False
    fast_tilt_recent = any(fast_tilts[-min(len(fast_tilts), FAST_TILT_LOOKBACK):]) if fast_tilts else False
    collapse_recent = any(collapses[-min(len(collapses), COLLAPSE_LOOKBACK):]) if collapses else False
    lying_still_recent = any(lying_stills[-min(len(lying_stills), LYING_STILL_LOOKBACK):]) if lying_stills else False

    stats = {
        "max_p": max_p,
        "mean_p": mean_p,
        "pos_low": pos_low,
        "st_tail": st_tail,
        "impact_recent": impact_recent,
        "trans_recent": trans_recent,
        "fast_tilt_recent": fast_tilt_recent,
        "collapse_recent": collapse_recent,
        "lying_still_recent": lying_still_recent,
    }

    if len(prob_buf) < MIN_WINDOWS_BEFORE_DECISION:
        return "NORMAL", f"warmup<{MIN_WINDOWS_BEFORE_DECISION}", stats

    if not armed:
        return "NORMAL", "not_armed_yet", stats

    strict_gate = fast_tilt_recent and lying_still_recent and (impact_recent or trans_recent)
    # Bend/collapse gate: require lying-still AND a transition/impact signal too.
    # This reduces false FALL when someone intentionally lies down/crawls.
    bend_fall_gate = (
        collapse_recent
        and lying_still_recent
        and (impact_recent or trans_recent)
        and (max_p >= max(0.16, THR_LOW * 0.90))
    )
    gate = strict_gate or bend_fall_gate

    if max_p >= VERY_HIGH_P and gate:
        return "FALL", f"VERY_HIGH_P + pose_gate ({max_p:.3f})", stats

    if max_p >= THR_HIGH:
        if gate:
            return "FALL", f"max_p>=THR_HIGH + pose_gate ({max_p:.3f})", stats
        return "NORMAL", f"high_p_but_no_pose_gate max={max_p:.3f}", stats

    if bend_fall_gate and max_p >= max(0.16, THR_LOW * 0.90):
        return "FALL", f"bend_then_collapse + lying_still ({max_p:.3f})", stats

    if mean_p < MEAN_GATE:
        if strict_gate and max_p >= max(0.16, THR_LOW * 0.95):
            return "FALL", f"mean_low_but_strict_pose_gate ({mean_p:.3f})", stats
        return "NORMAL", f"mean_p<MEAN_GATE ({mean_p:.3f})", stats

    if not gate:
        return "NORMAL", "no_pose_gate", stats

    if st_tail >= STREAK:
        return "FALL", f"tail_streak>=STREAK + pose_gate ({st_tail})", stats

    if len(pos_low_arr) >= N and int(pos_low_arr[-N:].sum()) >= K:
        return "FALL", f"k-of-n + pose_gate (K={K},N={N})", stats

    return "NORMAL", "no_rule_triggered", stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cam", type=int, default=0)
    parser.add_argument("--video", type=str, default="")
    parser.add_argument("--ckpt", type=str, default="", help="Dùng 1 checkpoint duy nhất (backward compatible)")
    parser.add_argument("--ckpt_main", type=str, default=DEFAULT_CKPT_MAIN if os.path.exists(DEFAULT_CKPT_MAIN) else "", help="Checkpoint best theo val_loss / checkpoint chính")
    parser.add_argument("--ckpt_alarm", type=str, default=DEFAULT_CKPT_ALARM if os.path.exists(DEFAULT_CKPT_ALARM) else "", help="Checkpoint best theo alarm_f2")
    parser.add_argument("--target_fps", type=int, default=15)
    parser.add_argument("--print_every", type=int, default=1)
    parser.add_argument("--no_throttle", action="store_true", help="Process video frames as fast as possible (ignore target_fps pacing). Useful for offline demos.")
    parser.add_argument("--headless", action="store_true", help="Do not open any OpenCV windows (useful for batch runs).")
    parser.add_argument("--summary_only", action="store_true", help="Print one-line summary at end: gt/pred/latched/reason.")
    parser.add_argument("--thr_high", type=float, default=-1.0)
    parser.add_argument("--alarm_thr", type=float, default=0.60, help="Threshold cho alarm latch (consecutive windows).")
    parser.add_argument("--alarm_on_count", type=int, default=2, help="Số window liên tiếp p>=alarm_thr để latch FALL.")
    parser.add_argument("--alarm_mean_gate", type=float, default=0.13, help="Gate: mean(prob) >= gate mới cho latch hoạt động.")
    parser.add_argument("--alarm_latch_only", action="store_true", help="Chỉ dùng alarm latch (bỏ heuristic rules).")
    parser.add_argument("--hold_end", action="store_true", help="Giữ cửa sổ hiển thị sau khi video kết thúc (nhấn phím bất kỳ để thoát)")
    args = parser.parse_args()

    cfg = CFG()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ckpt_main_path, ckpt_alarm_path = resolve_checkpoint_paths(cfg, args)
    if not ckpt_main_path or not os.path.exists(ckpt_main_path):
        raise FileNotFoundError(
            f"Main checkpoint not found: {ckpt_main_path}. "
            f"Hãy đặt best_pose_seq_model.pt và best_pose_seq_model_best_alarm_f2.pt cùng thư mục với realtime_demo.py, "
            f"hoặc truyền --ckpt_main / --ckpt_alarm."
        )

    model_main, ckpt_main, thr_main = load_single_fall_model(ckpt_main_path, cfg, device)
    model_alarm = None
    ckpt_alarm = {}
    thr_alarm = None
    if ckpt_alarm_path and os.path.exists(ckpt_alarm_path):
        model_alarm, ckpt_alarm, thr_alarm = load_single_fall_model(ckpt_alarm_path, cfg, device)

    models_fall = {"main": model_main, "alarm": model_alarm}

    thr_ref_ckpt = ckpt_main if isinstance(ckpt_main, dict) else {}
    global THR_HIGH, THR_LOW, MEAN_GATE, VERY_HIGH_P
    THR_HIGH, THR_LOW, MEAN_GATE, VERY_HIGH_P = load_runtime_thresholds(cfg, thr_ref_ckpt, override_thr_high=args.thr_high)
    if (args.thr_high is None or args.thr_high <= 0) and (thr_main is not None) and (thr_alarm is not None):
        THR_HIGH = float(0.5 * (thr_main + thr_alarm))
        THR_LOW = max(0.14, THR_HIGH - 0.12)
        MEAN_GATE = max(0.18, THR_HIGH - 0.08)
        VERY_HIGH_P = max(0.85, THR_HIGH + 0.45)

    if not os.path.exists(cfg.yolo_model_path):
        raise FileNotFoundError(f"YOLO model not found: {cfg.yolo_model_path}")
    yolo = YOLO(cfg.yolo_model_path)
    try:
        yolo.model.fuse()
    except Exception:
        pass

    cap, src_desc = open_capture(args.video.strip() or None, args.cam)
    frame_period = 1.0 / max(args.target_fps, 1)

    print(f"[INFO] device={device} src={src_desc} target_fps={args.target_fps}")
    print(f"[INFO] ckpt_main={ckpt_main_path}")
    print(f"[INFO] ckpt_alarm={ckpt_alarm_path if ckpt_alarm_path else 'None'}")
    print(f"[INFO] ensemble=main+alarm" if model_alarm is not None else "[INFO] ensemble=single(main only)")
    print(f"[INFO] yolo={cfg.yolo_model_path}")
    print(f"[INFO] runtime thresholds: THR_HIGH={THR_HIGH:.2f} THR_LOW={THR_LOW:.2f} MEAN_GATE={MEAN_GATE:.2f} VERY_HIGH_P={VERY_HIGH_P:.2f}")
    print(f"[INFO] recovery: wait>={RECOVERY_MIN_SECONDS:.1f}s, upright_frames>={RECOVERY_UPRIGHT_FRAMES}, move_frames>={RECOVERY_MOVE_FRAMES}, lowprob_windows>={RECOVERY_LOWPROB_WINDOWS}")
    print("[INFO] Press ESC to exit.")

    pose_buf = deque(maxlen=cfg.seq_len + 120)
    pose_recent_for_move = deque(maxlen=max(RECOVERY_MOVE_LOOKBACK, 3))
    prob_raw_buf = deque(maxlen=RECENT_WIN)
    prob_smooth_buf = deque(maxlen=RECENT_WIN)
    impact_buf = deque(maxlen=RECENT_WIN)
    trans_buf = deque(maxlen=RECENT_WIN)
    fast_tilt_buf = deque(maxlen=RECENT_WIN)
    collapse_buf = deque(maxlen=RECENT_WIN)
    lying_still_buf = deque(maxlen=RECENT_WIN)

    last_proc_t = 0.0
    last_win_step = 0
    proc_frames = 0

    present_streak = 0
    absent_streak = 0
    inference_enabled = False
    upright_streak = 0
    armed = False

    fall_latched = False
    fall_latched_reason = "none"
    fall_latched_at = None
    rec_upright_streak = 0
    rec_lowprob_windows = 0
    rec_move_streak = 0
    prob_ema = None

    fps_t0 = time.time()
    fps_counter = 0

    # Debug / logging helpers
    win_count = 0
    last_infer_frame = -999999

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        now = time.time()
        if (not args.no_throttle) and (now - last_proc_t < frame_period):
            if not args.headless:
                cv2.imshow("realtime_demo", frame)
                if (cv2.waitKey(1) & 0xFF) == 27:
                    break
            continue

        last_proc_t = now
        proc_frames += 1
        fps_counter += 1

        h, w = frame.shape[:2]
        result = yolo.predict(frame, verbose=False, imgsz=320, conf=0.25)[0]

        person_present = False
        pose_frame_norm = None
        kp_ok = 0
        box_conf = 0.0
        area_ratio = 0.0
        frame_angle = None

        if result.boxes is not None and len(result.boxes) > 0 and result.keypoints is not None and len(result.keypoints) > 0:
            idx = pick_main_person(result)
            if idx is not None:
                xyxy = result.boxes.xyxy[idx].cpu().numpy().astype(np.float32)
                box_conf = float(result.boxes.conf[idx].cpu().numpy()) if result.boxes.conf is not None else 1.0
                x1, y1, x2, y2 = map(float, xyxy.tolist())
                area_ratio = max(0.0, (x2 - x1)) * max(0.0, (y2 - y1)) / max(float(w * h), 1.0)

                xy_px = result.keypoints.xy[idx].cpu().numpy().astype(np.float32)
                conf = result.keypoints.conf[idx].cpu().numpy().astype(np.float32)
                kp_ok = int((conf >= KP_VALID_THR).sum())

                draw_bbox_and_pose(frame, xy_px, conf, (x1, y1, x2, y2), box_conf=box_conf)

                if (box_conf >= BOX_CONF_THR) and (kp_ok >= MIN_KP_COUNT) and (area_ratio >= MIN_BBOX_AREA_RATIO):
                    person_present = True

                xy01 = xy_px.copy()
                xy01[:, 0] /= max(w, 1)
                xy01[:, 1] /= max(h, 1)
                pose_frame_norm = np.concatenate([xy01, conf[:, None]], axis=1).astype(np.float32)
                frame_angle = torso_angle_deg(xy01, conf, thr=KP_VALID_THR)

        if person_present:
            present_streak += 1
            absent_streak = 0
        else:
            absent_streak += 1
            present_streak = 0

        if not inference_enabled:
            if present_streak >= START_FRAMES:
                inference_enabled = True
                pose_buf.clear()
                pose_recent_for_move.clear()
                prob_raw_buf.clear()
                prob_smooth_buf.clear()
                impact_buf.clear()
                trans_buf.clear()
                fast_tilt_buf.clear()
                collapse_buf.clear()
                lying_still_buf.clear()
                upright_streak = 0
                armed = False
                prob_ema = None
                last_win_step = proc_frames

                # Reset any previous latched fall when a new person-presence segment starts.
                fall_latched = False
                fall_latched_reason = "none"
                fall_latched_at = None
                rec_upright_streak = 0
                rec_lowprob_windows = 0
                rec_move_streak = 0
        else:
            if absent_streak >= STOP_FRAMES:
                inference_enabled = False
                pose_buf.clear()
                pose_recent_for_move.clear()
                prob_raw_buf.clear()
                prob_smooth_buf.clear()
                impact_buf.clear()
                trans_buf.clear()
                fast_tilt_buf.clear()
                collapse_buf.clear()
                lying_still_buf.clear()
                upright_streak = 0
                armed = False
                prob_ema = None

                # Also clear latch when person is absent for long enough.
                fall_latched = False
                fall_latched_reason = "none"
                fall_latched_at = None
                rec_upright_streak = 0
                rec_lowprob_windows = 0
                rec_move_streak = 0

        if inference_enabled and person_present and frame_angle is not None:
            if frame_angle <= UPRIGHT_ANG_THR:
                upright_streak += 1
            else:
                upright_streak = 0
            if upright_streak >= ARM_UPRIGHT_FRAMES:
                armed = True

        p_main_latest = None
        p_alarm_latest = None
        p_latest = None
        p_smooth_latest = None
        impact_latest = False
        trans_latest = False
        fast_tilt_latest = False
        collapse_latest = False
        lying_still_latest = False
        impact_info = {"angle_change": 0.0, "head_drop_rel": 0.0, "head_vel_rel": 0.0}
        trans_info = {"ang_start": None, "ang_end": None, "ang_delta": 0.0}
        fast_tilt_info = {"ang_start": None, "ang_end": None, "ang_delta": 0.0, "max_speed": 0.0, "head_drop_rel": 0.0}
        collapse_info = {"ang_start": None, "ang_end": None, "ang_delta": 0.0, "max_speed": 0.0, "hh_vert_drop": 0.0, "body_h_shrink": 0.0}
        lying_still_info = {"ang_end": 0.0, "tail_motion": 0.0, "valid_pairs": 0, "body_h_ratio": 1.0}
        motion_energy = 0.0

        if inference_enabled and person_present and pose_frame_norm is not None:
            pose_buf.append(pose_frame_norm)
            pose_recent_for_move.append(pose_frame_norm)
            motion_energy = compute_motion_energy(pose_recent_for_move)

            if len(pose_buf) >= cfg.seq_len and (proc_frames - last_win_step) >= cfg.stride:
                last_win_step = proc_frames
                window = np.stack(list(pose_buf)[-cfg.seq_len:], axis=0).astype(np.float32)

                p_dict = infer_window_probs(models_fall, window, device, cfg)
                p_main_latest = p_dict.get("main")
                p_alarm_latest = p_dict.get("alarm")
                p_latest = p_dict.get("fused")
                win_count += 1
                last_infer_frame = proc_frames
                p_smooth_latest = ema_update(prob_ema, p_latest, alpha=PROB_EMA_ALPHA)
                prob_ema = p_smooth_latest

                impact_latest, impact_info = compute_impact(window)
                trans_latest, trans_info = compute_transition_upright_to_lying(window)
                fast_tilt_latest, fast_tilt_info = compute_fast_head_hip_tilt(window)
                collapse_latest, collapse_info = compute_bend_collapse(window)
                lying_still_latest, lying_still_info = compute_lie_still(window)

                prob_raw_buf.append(p_latest)
                prob_smooth_buf.append(p_smooth_latest)
                impact_buf.append(impact_latest)
                trans_buf.append(trans_latest)
                fast_tilt_buf.append(fast_tilt_latest)
                collapse_buf.append(collapse_latest)
                lying_still_buf.append(lying_still_latest)

        state = "NORMAL"
        reason = "default_normal"
        stats = {
            "max_p": 0.0,
            "mean_p": 0.0,
            "impact_recent": False,
            "trans_recent": False,
            "fast_tilt_recent": False,
            "lying_still_recent": False,
        }

        if inference_enabled and len(prob_smooth_buf) > 0:
            # Option 1) Heuristic rules (cũ)
            if not args.alarm_latch_only:
                state, reason, stats = apply_fall_rules(
                    list(prob_smooth_buf),
                    list(impact_buf),
                    list(trans_buf),
                    list(fast_tilt_buf),
                    list(collapse_buf),
                    list(lying_still_buf),
                    armed,
                )

                # Extra safety: if not armed yet, force NORMAL to avoid false FALL when user
                # intentionally lies down / crawls.
                if not armed:
                    state, reason = "NORMAL", "not_armed_yet"

            # Option 2) Alarm latch theo consecutive windows (ổn định hơn, giảm spike FP)
            thr_alarm = float(getattr(args, 'alarm_thr', 0.60))
            on_count = int(getattr(args, 'alarm_on_count', 2))
            mean_gate = float(getattr(args, 'alarm_mean_gate', 0.0))

            # gate by mean over recent buffer to avoid random spikes
            mean_ok = True
            if mean_gate and len(prob_smooth_buf) > 0:
                mean_ok = (float(np.mean(np.array(prob_smooth_buf, dtype=np.float32))) >= mean_gate)

            # If NOT in latch-only mode, require additional pose-gate evidence before allowing latch.
            # Also require `armed` so a person intentionally lying down / crawling from the beginning
            # does not immediately trigger FALL.
            pose_gate_ok = True
            if not args.alarm_latch_only:
                # Require lying-still AND (fast_tilt OR collapse) AND (impact OR transition)
                # to avoid false FALL for intentional sit/lie-down.
                pose_gate_ok = bool(
                    armed
                    and stats.get('lying_still_recent', False)
                    and (stats.get('fast_tilt_recent', False) or stats.get('collapse_recent', False))
                    and (stats.get('impact_recent', False) or stats.get('trans_recent', False))
                )

            if mean_ok and pose_gate_ok and on_count > 0 and len(prob_smooth_buf) >= on_count:
                tail = list(prob_smooth_buf)[-on_count:]
                if all(float(p) >= thr_alarm for p in tail):
                    state = "FALL"
                    reason = f"alarm_latch: mean>={mean_gate:.2f} & {on_count} consecutive p>={thr_alarm:.2f} & pose_gate"

        if state == "FALL" and not fall_latched:
            fall_latched = True
            fall_latched_reason = reason
            fall_latched_at = now
            rec_upright_streak = 0
            rec_lowprob_windows = 0
            rec_move_streak = 0

        if fall_latched:
            state = "FALL"
            reason = f"LATCHED: {fall_latched_reason}"
            elapsed = (now - fall_latched_at) if fall_latched_at is not None else 0.0

            if inference_enabled and person_present:
                if frame_angle is not None and frame_angle <= RECOVERY_UPRIGHT_ANG_THR:
                    rec_upright_streak += 1
                else:
                    rec_upright_streak = 0

                if motion_energy >= RECOVERY_MOVE_THR:
                    rec_move_streak += 1
                else:
                    rec_move_streak = 0

                if p_smooth_latest is not None:
                    if p_smooth_latest < RECOVERY_P_THR:
                        rec_lowprob_windows += 1
                    else:
                        rec_lowprob_windows = 0

                if (
                    elapsed >= RECOVERY_MIN_SECONDS
                    and rec_upright_streak >= RECOVERY_UPRIGHT_FRAMES
                    and rec_move_streak >= RECOVERY_MOVE_FRAMES
                    and rec_lowprob_windows >= RECOVERY_LOWPROB_WINDOWS
                ):
                    fall_latched = False
                    fall_latched_reason = "recovered"
                    fall_latched_at = None
                    pose_buf.clear()
                    pose_recent_for_move.clear()
                    prob_raw_buf.clear()
                    prob_smooth_buf.clear()
                    impact_buf.clear()
                    trans_buf.clear()
                    fast_tilt_buf.clear()
                    lying_still_buf.clear()
                    prob_ema = None
                    last_win_step = proc_frames
                    rec_upright_streak = 0
                    rec_lowprob_windows = 0
                    rec_move_streak = 0
                    state = "NORMAL"
                    reason = "RECOVERED_AFTER_10S -> NORMAL"

        display_state = "FALL" if fall_latched else "NORMAL"
        color = (0, 0, 255) if display_state == "FALL" else (0, 255, 0)
        cv2.putText(frame, display_state, (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 2.2, color, 5)

        elapsed = now - fps_t0
        fps_now = fps_counter / max(elapsed, 1e-6)
        if proc_frames % max(args.print_every, 1) == 0:
            buf_len = len(pose_buf)
            need_len = int(cfg.seq_len)
            since_infer = proc_frames - last_infer_frame
            ang_str = "--" if frame_angle is None else f"{float(frame_angle):.1f}"

            print(
                "[RT] "
                f"fps={fps_now:4.1f} "
                f"present={'Y' if person_present else 'N'} armed={int(armed)} disp={display_state:<4} "
                f"buf={buf_len:02d}/{need_len} win={win_count:03d} dt_win={since_infer:02d} "
                f"box={box_conf:.2f} area={area_ratio:.3f} kp={kp_ok:02d} "
                f"| p_main={_fmt_p(p_main_latest)} p_alarm={_fmt_p(p_alarm_latest)} p={_fmt_p(p_latest)} ema={_fmt_p(p_smooth_latest)} "
                f"max={stats.get('max_p', 0.0):.3f} mean={stats.get('mean_p', 0.0):.3f} st={stats.get('st_tail', 0)} "
                f"| gate i={int(stats.get('impact_recent', False))} t={int(stats.get('trans_recent', False))} ft={int(stats.get('fast_tilt_recent', False))} c={int(stats.get('collapse_recent', False))} ls={int(stats.get('lying_still_recent', False))} "
                f"| ang={ang_str} move={motion_energy:.3f} rec(up/mv/low)={rec_upright_streak}/{rec_move_streak}/{rec_lowprob_windows} "
                f"| {reason}"
            )

        if not args.headless:
            cv2.imshow("realtime_demo", frame)
            if (cv2.waitKey(1) & 0xFF) == 27:
                break

    # Summary for batch eval
    if args.summary_only and args.video.strip():
        v = args.video.strip()
        gt = "fall" if ("\\fall\\" in v.lower() or "/fall/" in v.lower()) else "normal"
        pred = "fall" if fall_latched else "normal"
        print(
            f"[SUMMARY] video={v} gt={gt} pred={pred} latched={int(fall_latched)} "
            f"reason={fall_latched_reason if fall_latched else reason} win={win_count}"
        )

    if (not args.headless) and args.hold_end and args.video.strip():
        print("[INFO] Video ended. Press any key in the video window to exit...")
        try:
            cv2.waitKey(0)
        except Exception:
            pass

    cap.release()
    if not args.headless:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

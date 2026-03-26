import os
import json
import numpy as np
import torch

from config_pose_seq import CFG
from model_pose_seq import CNN_BiLSTM_Attn
from dataset_pose_seq_splits_npz import list_npz_files, load_npz_pose, normalize_pose_seq, featurize_pose_seq


class AlarmLatch:
    def __init__(self, on_count=2, off_count=999999):
        self.on_count = int(on_count)
        self.off_count = int(off_count)
        self.pos_streak = 0
        self.neg_streak = 0
        self.latched = False

    def step(self, p: float, thr: float):
        cur = 1 if p >= thr else 0
        if cur == 1:
            self.pos_streak += 1
            self.neg_streak = 0
        else:
            self.neg_streak += 1
            self.pos_streak = 0

        if (not self.latched) and (self.pos_streak >= self.on_count):
            self.latched = True
        if self.latched and (self.neg_streak >= self.off_count):
            self.latched = False
        return self.latched


@torch.no_grad()
def window_probs(model, npz_path, cfg: CFG, device):
    pose = load_npz_pose(npz_path, num_kp=cfg.num_kp)
    F = pose.shape[0]
    if F < cfg.seq_len:
        return np.zeros((0,), dtype=np.float32)

    probs = []
    for s in range(0, F - cfg.seq_len + 1, cfg.stride):
        x = pose[s:s + cfg.seq_len].copy()
        x[..., 2] = np.clip(x[..., 2], 0.0, 1.0)
        x = normalize_pose_seq(x, conf_thr=cfg.norm_conf_thr, clip_xy=cfg.norm_clip_xy, mode=cfg.norm_mode)
        x = featurize_pose_seq(x, cfg)
        xt = torch.tensor(x, dtype=torch.float32).unsqueeze(0).to(device)
        logits, _ = model(xt)
        probs.append(torch.sigmoid(logits).item())

    return np.array(probs, dtype=np.float32)


def predict_video_alarm(probs: np.ndarray, thr: float, on_count: int, mean_gate: float = 0.0):
    """Video-level alarm prediction.

    If mean_gate>0, require mean(probs) >= mean_gate before allowing latch.
    """
    if probs.size == 0:
        return 0
    if mean_gate and float(probs.mean()) < float(mean_gate):
        return 0

    latch = AlarmLatch(on_count=on_count, off_count=999999)
    for p in probs.tolist():
        if latch.step(float(p), float(thr)):
            return 1
    return 0


def eval_split(cfg, model, device, split: str, thr: float, on_count: int, mean_gate: float = 0.0):
    normal = list_npz_files(cfg.poses_root, split, "normal")
    fall = list_npz_files(cfg.poses_root, split, "fall")

    files = normal + fall
    labels = [0] * len(normal) + [1] * len(fall)

    tp = fp = fn = tn = 0
    for p, y in zip(files, labels):
        probs = window_probs(model, p, cfg, device)
        pred = predict_video_alarm(probs, thr=thr, on_count=on_count, mean_gate=mean_gate)
        if y == 1 and pred == 1:
            tp += 1
        elif y == 0 and pred == 1:
            fp += 1
        elif y == 1 and pred == 0:
            fn += 1
        else:
            tn += 1

    total = tp + fp + fn + tn
    acc = (tp + tn) / max(total, 1)
    prec = tp / max(tp + fp, 1e-9)
    rec = tp / max(tp + fn, 1e-9)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    return tp, fp, fn, tn, acc, prec, rec, f1


def main():
    cfg = CFG()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Load thr/on_count from report if present
    report_path = os.getenv("REPORT_PATH", "").strip()
    thr = float(os.getenv("THR", "0.475"))
    on_count = int(os.getenv("ON_COUNT", str(getattr(cfg, "alarm_on_count", 2))))
    mean_gate = float(os.getenv("MEAN_GATE", "0"))

    if report_path and os.path.exists(report_path):
        with open(report_path, "r", encoding="utf-8") as f:
            rep = json.load(f)
        thr = float(rep.get("test", {}).get("thr", rep.get("best_main_thr", thr)))
        on_count = int(rep.get("cfg", {}).get("alarm_on_count", on_count))

    ckpt = torch.load(cfg.save_path, map_location=device)
    model = CNN_BiLSTM_Attn(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    print(f"[INFO] device={device} ckpt={cfg.save_path}")
    print(f"[INFO] ALARM_EVAL thr={thr:.3f} on_count={on_count} mean_gate={mean_gate:.3f}")

    for split in ["train", "val", "test"]:
        tp, fp, fn, tn, acc, prec, rec, f1 = eval_split(cfg, model, device, split, thr=thr, on_count=on_count, mean_gate=mean_gate)
        print(f"\n[{split.upper()} ALARM VIDEO-LEVEL]")
        print(f"TP={tp} FP={fp} FN={fn} TN={tn}")
        print(f"acc={acc:.4f} prec={prec:.4f} rec={rec:.4f} f1={f1:.4f}")


if __name__ == "__main__":
    main()
